"""Fault injection on LangChain create_agent + SqliteSaver + HumanInTheLoopMiddleware:
look up a term, send a notice (approval required), finish.

Phases (each a separate process):
  start    run until the approval interrupt (or the end)
  approve  resume with an approval
  reject   resume with a rejection
  resume   invoke(None, config): continue after a crash
  summary  print the checkpoint's state, change nothing

KILL, POLICY, GO_AT and WORK: see faults_common.py. APPROVAL=off runs without
the approval middleware (case 8). Durability is "sync" on every invoke.

The model is a pure function of the messages it is sent, so it gives the same
answer in a new process.
"""

import json
import os
import sqlite3
import sys
from collections.abc import Callable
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
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

WORK = work_dir("runs/faults/lg")
EFFECTS = WORK / "effects.log"
SEEN = WORK / "model_seen.log"
GATED = os.environ.get("APPROVAL") != "off"


class PolicyModel(BaseChatModel):
    """The scripted model, deciding from the tool results in the messages."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    @property
    def _llm_type(self) -> str:
        return "policy"

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        results = [(m.name or "?", m.status, str(m.content)) for m in messages if isinstance(m, ToolMessage)]
        seen(SEEN, len(messages), results)
        step = next_step(results)
        if asks_for_notice(step):
            maybe_kill("after_model")  # the response exists; the checkpoint does not have it
        if isinstance(step, str):
            msg = AIMessage(content=step)
        else:
            name, args, call_id = step
            msg = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


class KillBeforeToolStart(AgentMiddleware):
    """KILL=before_tool_start: dies in the tools node, before send_notice runs.
    The approval was saved with the human-in-the-loop node's checkpoint."""

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Any]) -> Any:
        if request.tool_call["name"] == "send_notice":
            maybe_kill("before_tool_start")
        return handler(request)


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


def summary(agent: Any, config: Any) -> None:
    state = agent.get_state(config)
    messages = state.values.get("messages", [])
    notices = [m for m in messages if isinstance(m, ToolMessage) and m.name == "send_notice"]
    status = "approval" if state.interrupts else "finished" if not state.next else "pending"
    print(json.dumps({
        "summary": True,
        "status": status,
        "next": list(state.next),
        "interrupted": bool(state.interrupts),
        "model_calls_in_state": sum(isinstance(m, AIMessage) for m in messages),
        "notice_results": [[m.status, str(m.content)[:120]] for m in notices],
        "final": str(messages[-1].content)[:120] if messages and isinstance(messages[-1], AIMessage) else None,
    }))


def main() -> None:
    phase = sys.argv[1]
    wait_for_go()  # case 6: before anything is built or read, so both racers start cold
    conn = sqlite3.connect(str(WORK / "cp.db"), check_same_thread=False)
    middleware: list[Any] = [KillBeforeToolStart()]
    if GATED:
        middleware.insert(0, HumanInTheLoopMiddleware(
            interrupt_on={"send_notice": {"allowed_decisions": ["approve", "reject"]}}))
    agent = create_agent(model=PolicyModel(), tools=[lookup, send_notice], middleware=middleware,
                         checkpointer=SqliteSaver(conn))
    config: Any = {"configurable": {"thread_id": "run-1"}}
    if phase == "start":
        out = agent.invoke({"messages": [{"role": "user", "content": "Send the renewal notice."}]}, config,
                           durability="sync")
    elif phase in ("approve", "reject"):
        decision: dict[str, Any] = {"type": "approve"} if phase == "approve" else {"type": "reject", "message": "not now"}
        out = agent.invoke(Command(resume={"decisions": [decision]}), config, durability="sync")
    elif phase == "resume":
        out = agent.invoke(None, config, durability="sync")
    elif phase == "summary":
        out = None
    else:
        raise SystemExit(phase)
    if out is not None:
        print(json.dumps({"phase": phase, "interrupted": bool(out.get("__interrupt__"))}))
    summary(agent, config)


if __name__ == "__main__":
    main()
