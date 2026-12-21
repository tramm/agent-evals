"""Strands and LangGraph extraction systems for the scalar suite.

Held equal to `agent` (run_agent.py): model, prompt, the contract text as input, and the
`extract_terms` terminal tool (name, description, instruction, canonical schema; see
framework_support). Imported lazily by systems.py, so only these systems load the SDKs.
Provider errors, the turn cap and a missing or invalid submission return an incomplete Trial
with the reason; anything else propagates (spec invariant 6). Every Trial carries tokens,
cached tokens, model calls and model time, as the tether runtime's do.
"""

from typing import Any

from .cases import Case
from .framework_support import (
    Submission,
    langgraph_meter,
    strands_measures,
    strands_submit_tool,
    tool_schema,
    validate_response,
)
from .providers import api_errors, langchain_model, strands_model
from .run_agent import SYSTEM_PROMPT, Trial, get_prompt_text, terminal_tool
from .runtime import Measures
from .scalars.schema import ScalarTerms

# as the tether runtime: Chat Completions with reasoning off, same per-call output cap
MAX_CALL_TOKENS = 5000
TURNS = 2  # as run_agent: one answer, one retry
PROMPT = f"{SYSTEM_PROMPT}\n{terminal_tool.instruction}"


def trial(output: ScalarTerms | None, m: Measures, failure: str | None = None) -> Trial:
    return Trial(output, failure, m.tokens, None, m.cached_tokens, m.model_calls, m.model_time_s)


def run_strands(case: Case) -> Trial:
    from strands import Agent
    from strands.types.exceptions import (
        ContextWindowOverflowException,
        MaxTokensReachedException,
        ModelThrottledException,
    )

    submission = Submission(ScalarTerms)
    holder: list[Any] = []
    submit = strands_submit_tool(
        submission,
        terminal_tool.name,
        terminal_tool.description,
        on_accept=lambda: holder[0].cancel(after_current_tools=True),
    )
    agent = Agent(
        model=strands_model(MAX_CALL_TOKENS),
        tools=[submit],
        system_prompt=PROMPT,
        callback_handler=None,
    )
    holder.append(agent)
    try:
        outcome = agent(get_prompt_text(case.fixture), limits={"turns": TURNS})
    except (
        *api_errors(),
        ModelThrottledException,
        MaxTokensReachedException,
        ContextWindowOverflowException,
    ) as error:
        return trial(None, strands_measures(agent), f"{type(error).__name__}: {error}"[:500])
    if submission.value is None:
        reason = f"no valid submission ({submission.attempts} attempts), stop_reason={outcome.stop_reason}"
        return trial(None, strands_measures(agent), reason)
    return trial(submission.value, strands_measures(agent))


def run_langgraph(case: Case) -> Trial:
    from langchain.agents import (
        create_agent,  # pyright: ignore[reportUnknownVariableType]
    )
    from langchain.agents.structured_output import StructuredOutputError, ToolStrategy
    from langgraph.errors import GraphRecursionError

    schema = tool_schema(ScalarTerms) | {
        "title": terminal_tool.name,
        "description": terminal_tool.description,
    }
    agent = create_agent(  # pyright: ignore[reportUnknownVariableType]
        langchain_model(MAX_CALL_TOKENS),
        [],
        system_prompt=PROMPT,
        response_format=ToolStrategy[dict[str, Any]](schema),
    )
    meter = langgraph_meter()
    try:
        state = agent.invoke(  # pyright: ignore[reportUnknownMemberType]
            {"messages": [{"role": "user", "content": get_prompt_text(case.fixture)}]},
            config={"recursion_limit": 2 * TURNS + 1, "callbacks": [meter]},
        )
    except (*api_errors(), GraphRecursionError, StructuredOutputError) as error:
        return trial(None, meter.measures(), f"{type(error).__name__}: {error}"[:500])
    output = validate_response(ScalarTerms, state.get("structured_response"))
    if output is None:
        return trial(None, meter.measures(), "no valid structured response")
    return trial(output, meter.measures())
