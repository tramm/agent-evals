"""The few tether test builders the harness uses: scripted model results for the
runtime adapter's tests (tests/eval_runtime_test.py) and the fault scripts
(scripts/faults/rt_smoke.py). Copied from the runtime's tests/builders.py, which
is not part of the tether package."""

from itertools import count
from typing import Any

from fake_client import FakeResultModel

from tether import StopReason, ToolCall
from tether.config import AgentConfig
from tether.tool_registry import TerminalToolConfig
from tether.types import Result

_ids = count(1)


def make_tool_call(
    id: str | None = None,
    name: str = "ok_tool",
    arguments: dict[str, Any] | None = None,
) -> ToolCall:
    return ToolCall(
        id or f"call_{next(_ids)}",
        name,
        arguments={} if arguments is None else arguments,
    )


def make_result_only_client(results: list[Result]) -> FakeResultModel:
    return FakeResultModel(results)


def make_agent_config(
    terminal_tool: TerminalToolConfig | None = None,
    max_turns: int = 3,
    input_token_budget: int = 1000,
    output_token_budget: int = 1000,
    max_output_tokens_per_call: int = 250,
    min_viable_call: int = 150,
) -> AgentConfig:
    return AgentConfig(
        max_turns=max_turns,
        input_token_budget=input_token_budget,
        output_token_budget=output_token_budget,
        max_output_tokens_per_call=max_output_tokens_per_call,
        min_viable_call=min_viable_call,
        terminal_tool=terminal_tool,
    )


def make_usage(input_tokens: int = 0, output_tokens: int = 0) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def make_result(
    text: str = "",
    tool_calls: list[ToolCall] | None = None,
    status: StopReason = StopReason.TOOL_CALLS,
    usage: dict[str, object] | None = None,
    output: Any | None = None,
    stop_detail: str = "",
    raw: object | None = None,
) -> Result:
    return Result(
        text=text,
        tool_calls=tool_calls or [],
        status=status,
        usage=usage or make_usage(),
        output=output or [],
        stop_detail=stop_detail,
        raw=raw,
    )


def make_tool_call_result(*tool_calls: ToolCall, usage: dict[str, Any] | None = None) -> Result:
    return make_result(tool_calls=list(tool_calls), usage=usage)


def make_done_result(text: str = "DONE", usage: dict[str, Any] | None = None) -> Result:
    return make_result(text=text, status=StopReason.DONE, usage=usage, raw={})
