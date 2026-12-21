"""Fault injection on the tether runtime (tramm/agents): look up a term, send a
notice (approval required, not idempotent), finish.

Phases (each a separate process):
  start    run until the first wait (approval, or resolution after a crash)
  approve  answer the open approval with yes, then resume
  reject   answer the open approval with no, then resume
  resume   resume the run (after a crash)
  resolve  a person supplies the waiting call's result, then resume;
           RESOLUTION=sent (default), not_run ("it did not run, run it now",
           ToolCallNotRun) or not_run_error (an error result; the model decides)
  summary  print what the run's log holds, change nothing

KILL, POLICY, GO_AT and WORK: see faults_common.py. APPROVAL=off gives
send_notice no approval gate (case 8); it stays non-idempotent.

Run from the harness root with PYTHONPATH=src:tests/support (run_smoke.sh does this).
"""

import json
import os
import sys
from typing import Annotated, Any

from builders import (
    make_agent_config,
    make_done_result,
    make_tool_call,
    make_tool_call_result,
)
from fake_client import FakeResultModel
from faults_common import (
    asks_for_notice,
    effect,
    maybe_kill,
    next_step,
    seen,
    wait_for_go,
    work_dir,
)
from pydantic import Field

from tether import AgentApp
from tether.agent import Agent
from tether.approval_service import ApprovalService, ApproveAction
from tether.errors import RunBusy
from tether.event_repo import FileEventRepository
from tether.events import (
    ApprovalDenied,
    ApprovalGranted,
    ApprovalRequestFinished,
    Event,
    ModelCallFinished,
    ModelCallStarted,
    OutcomeResolved,
    ToolCallStarted,
)
from tether.tool_registry import DefaultToolset, Tool, ToolRegistry, ToolResults
from tether.tool_registry import add_tool as tool
from tether.types import Context, Result, ToolChoice

WORK = work_dir("runs/faults/rt")
EFFECTS = WORK / "effects.log"
SEEN = WORK / "model_seen.log"
RUN = WORK / "run_id.txt"
RUNS = WORK / "runs"
GATED = os.environ.get("APPROVAL") != "off"


@tool
def lookup(q: Annotated[str, Field(description="the term to look up")]):
    """Look up a contract term."""
    effect(EFFECTS, "lookup")
    return "90 days"


@tool
def send_notice(to: Annotated[str, Field(description="who to notify")]):
    """Send a renewal notice. Not idempotent."""
    effect(EFFECTS, "send_notice")
    return "sent"


class PolicyModel(FakeResultModel):
    """The scripted model, deciding from the tool results in the context."""

    def __init__(self) -> None:
        super().__init__([])

    def call(self, context: Context, tools: list[Tool], max_call_tokens: int, tool_choice: ToolChoice | None = None,
             **kwargs: Any) -> Result:
        results = [(r.name, "error" if r.is_error else "success", str(r.text))
                   for item in context.messages if isinstance(item, ToolResults) for r in item.results]
        seen(SEEN, len(context.messages), results)
        step = next_step(results)
        if asks_for_notice(step):
            maybe_kill("after_model")  # the response exists; the runtime has not saved it
        if isinstance(step, str):
            return make_done_result(step)
        name, arguments, call_id = step
        return make_tool_call_result(make_tool_call(id=call_id, name=name, arguments=arguments))


class KillingRepository(FileEventRepository):
    """KILL=before_tool_start: dies just before ToolCallStarted(send_notice) is
    appended, so the approval is on disk and the tool has not started."""

    def _append(self, event: Event, run_id: str, expected_seq: int | None = None) -> Any:
        if isinstance(event, ToolCallStarted) and event.tool_call.name == "send_notice":
            maybe_kill("before_tool_start")
        return super()._append(event, run_id, expected_seq)


def build_app() -> AgentApp:
    toolset = DefaultToolset()
    toolset.add_tool(lookup, is_idempotent=True)
    toolset.add_tool(send_notice, approval_required=GATED, is_idempotent=False)
    registry = ToolRegistry()
    registry.add_toolset(toolset)
    repo = KillingRepository(str(RUNS))
    config = make_agent_config(max_turns=8, input_token_budget=100_000, output_token_budget=100_000)
    agent = Agent(PolicyModel(), registry, config, name="notice", repo=repo)
    return AgentApp(agents=[agent], repo=repo)


def show(phase: str, response: Any) -> None:
    waiting = getattr(response, "waiting", None)
    print(json.dumps({"phase": phase, "outcome": response.outcome.name,
                      "waiting": None if waiting is None else [str(waiting.kind), waiting.tool_name]}))


def restore(run_id: str) -> list[Event]:
    finished = any((RUNS / "done").glob(f"*{run_id}.jsonl"))
    return FileEventRepository(str(RUNS / "done" if finished else RUNS)).restore(run_id)


STATUS = {"AwaitingApproval": "approval", "AwaitingResolution": "resolution"}


def summary(app: AgentApp, run_id: str) -> None:
    events = restore(run_id)
    run = app.run_status(run_id)
    status = "finished" if run.kind == "final" else STATUS.get(run.state or "", "pending")
    finals = [e.response.text for e in events if isinstance(e, ModelCallFinished) and not e.response.tool_calls]
    print(json.dumps({
        "summary": True,
        "status": status,
        "state": run.state,
        "final": finals[-1] if finals and status == "finished" else None,
        "events": [type(e).__name__ for e in events],
        "tool_starts": sum(isinstance(e, ToolCallStarted) and e.tool_call.name == "send_notice" for e in events),
        "model_calls": sum(isinstance(e, ModelCallStarted) for e in events),
        "approvals_asked": sum(isinstance(e, ApprovalRequestFinished) for e in events),
        "answers": [type(e).__name__ for e in events if isinstance(e, ApprovalGranted | ApprovalDenied | OutcomeResolved)],
    }))


def install_telemetry(phase: str) -> None:
    """TELEMETRY=batch|simple: the eval telemetry setup with that span processor,
    writing to WORK/telemetry/spans-<phase>-<pid>.jsonl (work plan Part 2, step 5:
    what a killed process leaves)."""
    mode = os.environ.get("TELEMETRY")
    if mode not in ("batch", "simple"):
        return
    import atexit

    from opentelemetry import metrics, trace

    from evals.telemetry_setup import configure

    telemetry = configure(WORK / "telemetry", f"{phase}-{os.getpid()}", mode)
    trace.set_tracer_provider(telemetry.tracer_provider)
    metrics.set_meter_provider(telemetry.meter_provider)
    atexit.register(telemetry.shutdown)


def main() -> None:
    phase = sys.argv[1]
    wait_for_go()  # case 6: before anything is built or read, so both racers start cold
    install_telemetry(phase)
    app = build_app()
    if phase == "start":
        response = app.execute("notice", goal="Send the renewal notice.")
        RUN.write_text(response.id)
        show(phase, response)
        summary(app, response.id)
        return
    # A start killed mid-run never wrote run_id.txt; its log is the only one here.
    run_id = RUN.read_text() if RUN.exists() else next(RUNS.glob("*.jsonl")).stem
    if phase in ("approve", "reject"):
        pending = [p for p in ApprovalService(app.repo).pending_for("default") if p.run_id == run_id]
        answer = "refused (not waiting)"
        if pending:
            answer = str(ApprovalService(app.repo).approve_action(ApproveAction(
                approval_text="ok" if phase == "approve" else "not now", approved=phase == "approve",
                id=run_id, approver="default", tool_call_id=pending[0].tool_call_id)))
        print(json.dumps({"phase": phase, "answer": answer}))
        try:
            show(phase, app.resume(run_id))
        except RunBusy as error:  # case 6: the other process holds the run's lease
            print(json.dumps({"phase": phase, "resume_error": f"{type(error).__name__}: {error}"[:160]}))
    elif phase == "resume":
        show(phase, app.resume(run_id))
    elif phase == "resolve":
        call_id = next(w for w in app.waiting_for_input() if w.run_id == run_id).tool_call.id
        resolution = os.environ.get("RESOLUTION", "sent")
        if resolution == "not_run":  # "it did not run, run it now" (ToolCallNotRun)
            result = app.resolve_not_run(run_id, call_id, "default", comment="checked: no notice went out")
        elif resolution == "not_run_error":  # before ToolCallNotRun: an error result, the model decides
            result = app.provide_tool_result(run_id, call_id, "Not sent: the process stopped before the notice went out.",
                                             "default", is_error=True)
        else:
            result = app.provide_tool_result(run_id, call_id, "sent", "default")
        print(json.dumps({"phase": phase, "resolution": resolution, "result": str(result)}))
        show(phase, app.resume(run_id))
    elif phase != "summary":
        raise SystemExit(phase)
    summary(app, run_id)


if __name__ == "__main__":
    main()
