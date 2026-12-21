"""Fault injection on Strands: Agent + FileSessionManager + the vended
human-in-the-loop handler (strands.vended_interventions.hitl.HumanInTheLoop):
look up a term, send a notice (approval required), finish.

Phases (each a separate process):
  start    run until the approval interrupt (or the end)
  approve  answer the open interrupt with "yes"
  reject   answer the open interrupt with "no"
  resume   a new Agent on the same session, prompted with "Continue."
  summary  print the session's messages, change nothing

KILL, POLICY, GO_AT and WORK: see faults_common.py. APPROVAL=off runs without
the handler (case 8).

The model is a pure function of the messages it is sent.
"""

import json
import os
import sys
from collections.abc import AsyncIterator
from typing import Any

from faults_common import (
    asks_for_notice,
    effect,
    maybe_kill,
    next_step,
    seen,
    wait_for_go,
    work_dir,
)
from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent
from strands.models import Model
from strands.session.file_session_manager import FileSessionManager
from strands.vended_interventions.hitl import HumanInTheLoop

WORK = work_dir("runs/faults/st")
EFFECTS = WORK / "effects.log"
SEEN = WORK / "model_seen.log"
INTERRUPT = WORK / "interrupt_id.txt"
GATED = os.environ.get("APPROVAL") != "off"


def tool_results(messages: Any) -> list[tuple[str, str, str]]:
    """(tool name, status, text) for every tool result, in order."""
    names: dict[str, str] = {}
    out: list[tuple[str, str, str]] = []
    for message in messages:
        for block in message["content"]:
            if "toolUse" in block:
                names[block["toolUse"]["toolUseId"]] = block["toolUse"]["name"]
            if "toolResult" in block:
                r = block["toolResult"]
                text = " ".join(c.get("text", "") for c in r.get("content", []))
                out.append((names.get(r["toolUseId"], "?"), r.get("status", "success"), text))
    return out


class PolicyModel(Model):
    def update_config(self, **model_config: Any) -> None: ...

    def get_config(self) -> Any:
        return {}

    def structured_output(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def stream(self, messages: Any, tool_specs: Any = None, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        results = tool_results(messages)
        seen(SEEN, len(messages), results)
        step = next_step(results)
        if asks_for_notice(step):
            maybe_kill("after_model")  # the response exists; the session does not have it
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(step, tuple):
            name, tool_input, call_id = step
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": call_id, "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockDelta": {"delta": {"text": step}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}}


@tool
def lookup(q: str) -> str:
    """Look up a contract term."""
    effect(EFFECTS, "lookup")
    return "90 days"


@tool
def send_notice(to: str) -> str:
    """Send a renewal notice. Not idempotent."""
    effect(EFFECTS, "send_notice")
    return "sent"


def kill_before_tool_start(event: BeforeToolCallEvent) -> None:
    """KILL=before_tool_start. Registered after the handler, so it runs once the
    call is approved (an unanswered approval interrupts before reaching it)."""
    if event.tool_use["name"] == "send_notice" and not event.cancel_tool:
        maybe_kill("before_tool_start")


def summary(agent: Agent) -> None:
    results = tool_results(agent.messages)
    last = agent.messages[-1] if agent.messages else None
    final = None
    if last is not None and last["role"] == "assistant":
        final = " ".join(b.get("text", "") for b in last["content"] if "text" in b)[:120] or None
    open_tool_use = bool(last and last["role"] == "assistant" and any("toolUse" in b for b in last["content"]))
    status = "approval" if agent._interrupt_state.activated else "pending" if open_tool_use else "finished"
    print(json.dumps({
        "summary": True,
        "status": status,
        "n_messages": len(agent.messages),
        "notice_results": [[status, text[:120]] for name, status, text in results if name == "send_notice"],
        "final": final,
    }))


def main() -> None:
    phase = sys.argv[1]
    wait_for_go()  # case 6: before the session is loaded, so both racers start cold
    agent = Agent(
        model=PolicyModel(),
        tools=[lookup, send_notice],
        interventions=[HumanInTheLoop(allowed_tools=["lookup"])] if GATED else [],
        session_manager=FileSessionManager(session_id="run-1", storage_dir=str(WORK / "sessions")),
        callback_handler=None,
    )
    agent.hooks.add_callback(BeforeToolCallEvent, kill_before_tool_start)
    if phase == "start":
        result = agent("Send the renewal notice.")
    elif phase in ("approve", "reject"):
        response = "yes" if phase == "approve" else "no"
        result = agent([{"interruptResponse": {"interruptId": INTERRUPT.read_text(), "response": response}}])
    elif phase == "resume":
        try:
            result = agent("Continue.")
        except TypeError as error:  # an open interrupt accepts only an interruptResponse
            print(json.dumps({"phase": phase, "refused": str(error)[:160]}))
            result = None
    elif phase == "summary":
        result = None
    else:
        raise SystemExit(phase)
    if result is not None:
        if result.stop_reason == "interrupt":
            INTERRUPT.write_text(result.interrupts[0].id)
        print(json.dumps({"phase": phase, "stop_reason": result.stop_reason}))
    summary(agent)


if __name__ == "__main__":
    main()
