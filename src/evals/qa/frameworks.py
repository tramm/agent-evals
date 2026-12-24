"""Strands and LangGraph agents for the question set.

Held equal to `qa_agent`: model, system prompt, the three contract tools (ContractTools), the
turn cap, and the terminal tool (name, description, instruction and canonical schema, see
framework_support). The framework is the only thing that changes. Imported lazily.

Incomplete runs: provider errors (rate limits, timeouts), the turn or token cap, and a missing
or invalid submission become `failure`; anything else propagates.

Every run reports tokens, cached tokens, model calls, model time and calls per contract tool,
as the tether runtime does, also when it did not complete.
"""

from typing import Any, Literal

from ..framework_support import (
    Submission,
    langgraph_meter,
    strands_measures,
    strands_submit_tool,
    tool_schema,
    validate_response,
)
from ..providers import api_errors, langchain_model, strands_model
from ..runtime import Measures
from .schema import QARecord, QAResponse
from .systems import (
    AGENT_TOKENS,
    AGENT_TURNS,
    SYSTEM_PROMPT,
    TERMINAL,
    QAResult,
    QASystem,
)
from .tools import ContractIndex, ContractTools

PROMPT = f"{SYSTEM_PROMPT}\n{TERMINAL.instruction}"
# as the tether runtime: Chat Completions with reasoning off, same per-call output cap
MAX_CALL_TOKENS = 6000


def result(
    response: QAResponse | None,
    tools: ContractTools,
    measures: Measures,
    failure: str | None = None,
) -> QAResult:
    return QAResult(
        response,
        list(tools.seen),
        failure,
        tokens=measures.tokens,
        cached_tokens=measures.cached_tokens,
        model_calls=measures.model_calls,
        model_time_s=measures.model_time_s,
        tool_calls=dict(tools.calls),
        cache_write_tokens=measures.cache_write_tokens,
    )


def failure_text(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:500]


def strands_system(corpus: dict[str, str]) -> QASystem:
    from strands import (
        Agent,
        tool,  # pyright: ignore[reportUnknownVariableType]  (SDK typing)
    )
    from strands.types.exceptions import (
        ContextWindowOverflowException,
        MaxTokensReachedException,
        ModelThrottledException,
    )

    expected = (
        *api_errors(),
        ModelThrottledException,
        MaxTokensReachedException,
        ContextWindowOverflowException,
    )
    index = ContractIndex(corpus)

    def run(case: QARecord) -> QAResult:
        tools = ContractTools(index)
        submission = Submission(QAResponse)
        holder: list[Any] = []
        submit = strands_submit_tool(
            submission,
            TERMINAL.name,
            TERMINAL.description,
            on_accept=lambda: holder[0].cancel(after_current_tools=True),
        )
        agent = Agent(
            model=strands_model(MAX_CALL_TOKENS),
            tools=[
                *(tool(fn) for fn in tools.functions(field_descriptions=False)),
                submit,
            ],
            system_prompt=PROMPT,
            callback_handler=None,  # the default handler streams to stdout
        )
        holder.append(agent)
        try:
            outcome = agent(
                f"Question: {case.question}",
                limits={"turns": AGENT_TURNS, "total_tokens": AGENT_TOKENS},
            )
        except expected as error:
            return result(None, tools, strands_measures(agent), failure_text(error))
        if submission.value is None:
            reason = f"no valid submission ({submission.attempts} attempts), stop_reason={outcome.stop_reason}"
            return result(None, tools, strands_measures(agent), reason)
        return result(submission.value, tools, strands_measures(agent))

    return QASystem("qa_strands", run)


def strands_last_turn(answer_tool: str, notice: str, turns: int = AGENT_TURNS) -> Any:
    """tether's last-turn rule as a Strands InvokeModelStage.Input middleware (public API,
    `strands.middleware`).

    Model call n is 1 + the assistant messages so far. Calls 1 to turns-1 are left as
    Strands builds them (no tool choice sent). Call `turns` carries `notice` as a user
    message and names `answer_tool`. The context's messages are a per-call copy, so the
    notice goes into that request only, as tether sends it. Strands' own turn limit stops
    the run before a call past `turns`."""
    from strands.middleware import InvokeModelContext

    def last_turn(context: InvokeModelContext) -> InvokeModelContext:
        call = 1 + sum(1 for m in context.messages if m.get("role") == "assistant")
        if call != turns:
            return context
        return context.replace(
            messages=[*context.messages, {"role": "user", "content": [{"text": notice}]}],
            tool_choice={"tool": {"name": answer_tool}},
        )

    return last_turn


def strands_last_system(corpus: dict[str, str]) -> QASystem:
    """Strands as `qa_strands`, plus tether's last-turn rule on the 10th model call
    (strands_last_turn). The run is strands_system's, with the middleware added."""
    from strands import (
        Agent,
        tool,  # pyright: ignore[reportUnknownVariableType]  (SDK typing)
    )
    from strands.middleware import InvokeModelStage
    from strands.types.exceptions import (
        ContextWindowOverflowException,
        MaxTokensReachedException,
        ModelThrottledException,
    )

    expected = (
        *api_errors(),
        ModelThrottledException,
        MaxTokensReachedException,
        ContextWindowOverflowException,
    )
    index = ContractIndex(corpus)
    last_turn = strands_last_turn(TERMINAL.name, TERMINAL.notice)

    def run(case: QARecord) -> QAResult:
        tools = ContractTools(index)
        submission = Submission(QAResponse)
        holder: list[Any] = []
        submit = strands_submit_tool(
            submission,
            TERMINAL.name,
            TERMINAL.description,
            on_accept=lambda: holder[0].cancel(after_current_tools=True),
        )
        agent = Agent(
            model=strands_model(MAX_CALL_TOKENS),
            tools=[
                *(tool(fn) for fn in tools.functions(field_descriptions=False)),
                submit,
            ],
            system_prompt=PROMPT,
            callback_handler=None,  # the default handler streams to stdout
        )
        agent.add_middleware(InvokeModelStage.Input, last_turn)
        holder.append(agent)
        try:
            outcome = agent(
                f"Question: {case.question}",
                limits={"turns": AGENT_TURNS, "total_tokens": AGENT_TOKENS},
            )
        except expected as error:
            return result(None, tools, strands_measures(agent), failure_text(error))
        if submission.value is None:
            reason = f"no valid submission ({submission.attempts} attempts), stop_reason={outcome.stop_reason}"
            return result(None, tools, strands_measures(agent), reason)
        return result(submission.value, tools, strands_measures(agent))

    return QASystem("qa_strands_last", run)


def langgraph_system(
    corpus: dict[str, str], tool_choice: Literal["any", "auto"] = "any"
) -> QASystem:
    """`tool_choice="any"` is what LangChain's structured output (ToolStrategy) binds: the
    model must call a tool on every turn. "auto" lets it reply without one, as the agents
    runtime and Strands do; a reply with no tool call then ends the run without an answer."""
    from langchain.agents import (
        create_agent,  # pyright: ignore[reportUnknownVariableType]
    )
    from langchain.agents.structured_output import StructuredOutputError, ToolStrategy
    from langgraph.errors import GraphRecursionError

    expected = (*api_errors(), GraphRecursionError, StructuredOutputError)
    index = ContractIndex(corpus)
    model = langchain_model(MAX_CALL_TOKENS)
    if tool_choice == "auto":
        # create_agent binds ToolStrategy tools with tool_choice="any"; this instance's
        # bind_tools replaces it (set on the instance, so the class stays untouched).
        bind: Any = model.bind_tools  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]

        def bind_auto(tools: Any, **kwargs: Any) -> Any:
            kwargs["tool_choice"] = "auto"
            return bind(tools, **kwargs)

        object.__setattr__(model, "bind_tools", bind_auto)
    schema = tool_schema(QAResponse) | {
        "title": TERMINAL.name,
        "description": TERMINAL.description,
    }

    def run(case: QARecord) -> QAResult:
        tools = ContractTools(index)
        meter = langgraph_meter()
        agent = create_agent(  # pyright: ignore[reportUnknownVariableType]
            model,
            tools.functions(),
            system_prompt=PROMPT,
            response_format=ToolStrategy[dict[str, Any]](schema),
        )
        try:
            state = agent.invoke(  # pyright: ignore[reportUnknownMemberType]
                {
                    "messages": [
                        {"role": "user", "content": f"Question: {case.question}"}
                    ]
                },
                # one turn is a model step plus a tool step
                config={"recursion_limit": 2 * AGENT_TURNS + 1, "callbacks": [meter]},
            )
        except expected as error:
            return result(None, tools, meter.measures(), failure_text(error))
        response = validate_response(QAResponse, state.get("structured_response"))
        if response is None:
            return result(None, tools, meter.measures(), "no valid structured response")
        return result(response, tools, meter.measures())

    suffix = "" if tool_choice == "any" else f"_{tool_choice}"
    return QASystem(f"qa_langgraph{suffix}", run)


def last_turn_middleware(answer_tool: str, notice: str, turns: int = AGENT_TURNS) -> Any:
    """tether's last-turn rule as a LangChain agent middleware (public API only).

    Model call n is 1 + the AI messages so far. Calls 1 to turns-1 go out with
    tool_choice "auto". Call `turns` carries `notice` as a user message (on that request
    only, not kept in the state, as tether sends it) and names `answer_tool`. A call
    past `turns` is not made: the run ends with no answer.

    An answer ends the run as ToolStrategy ends it: the raw arguments become
    `structured_response`, validated by the caller. Differences from ToolStrategy: two
    answers in one turn keep the first (ToolStrategy returns an error and retries), and
    contract tools called in the same turn as the answer are not run."""
    from langchain.agents.middleware import (
        AgentMiddleware,
        ExtendedModelResponse,
        ModelRequest,
        ModelResponse,
    )
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.types import Command

    class LastTurn(AgentMiddleware):  # pyright: ignore[reportMissingTypeArgument]
        def wrap_model_call(self, request: ModelRequest, handler: Any) -> Any:  # pyright: ignore[reportMissingTypeArgument, reportIncompatibleMethodOverride]
            call = 1 + sum(1 for m in request.messages if isinstance(m, AIMessage))
            if call > turns:
                return AIMessage(content="")  # no model call; no tool calls, so the run ends
            if call < turns:
                request = request.override(tool_choice="auto")
            else:
                request = request.override(
                    messages=[*request.messages, HumanMessage(content=notice)],
                    tool_choice=answer_tool,
                )
            response: ModelResponse = handler(request)  # pyright: ignore[reportMissingTypeArgument]
            output = next((m for m in response.result if isinstance(m, AIMessage)), None)
            answers = [c for c in (output.tool_calls if output else []) if c["name"] == answer_tool]
            if not answers:
                return response
            args = answers[0]["args"]
            reply = ToolMessage(
                content=f"Returning structured response: {args}",
                tool_call_id=answers[0]["id"],
                name=answer_tool,
            )
            return ExtendedModelResponse(
                ModelResponse(result=[*response.result, reply], structured_response=args),
                Command(update={"jump_to": "end"}),
            )

    return LastTurn()


def langgraph_last_system(corpus: dict[str, str]) -> QASystem:
    """LangGraph with tool choice left to the model, except on the last permitted call,
    which carries tether's notice and names the answer tool (last_turn_middleware).

    ToolStrategy binds tool_choice="any" whatever a middleware sets, so the answer tool is
    an ordinary tool here: the same schema, name and description ToolStrategy sends, after
    the contract tools, and no response format."""
    from langchain.agents import (
        create_agent,  # pyright: ignore[reportUnknownVariableType]
    )
    from langchain_core.tools import StructuredTool
    from langgraph.errors import GraphRecursionError

    expected = (*api_errors(), GraphRecursionError)
    index = ContractIndex(corpus)
    model = langchain_model(MAX_CALL_TOKENS)
    schema = tool_schema(QAResponse) | {
        "title": TERMINAL.name,
        "description": TERMINAL.description,
    }
    def never_run(**_: Any) -> str:  # the middleware ends the run on an answer
        return ""

    answer = StructuredTool(
        name=TERMINAL.name,
        description=TERMINAL.description,
        args_schema=schema,
        func=never_run,
    )
    middleware = last_turn_middleware(TERMINAL.name, TERMINAL.notice)

    def run(case: QARecord) -> QAResult:
        tools = ContractTools(index)
        meter = langgraph_meter()
        agent = create_agent(  # pyright: ignore[reportUnknownVariableType]
            model,
            [*tools.functions(), answer],
            system_prompt=PROMPT,
            middleware=[middleware],
        )
        try:
            state = agent.invoke(  # pyright: ignore[reportUnknownMemberType]
                {
                    "messages": [
                        {"role": "user", "content": f"Question: {case.question}"}
                    ]
                },
                config={"recursion_limit": 2 * AGENT_TURNS + 1, "callbacks": [meter]},
            )
        except expected as error:
            return result(None, tools, meter.measures(), failure_text(error))
        response = validate_response(QAResponse, state.get("structured_response"))
        if response is None:
            return result(None, tools, meter.measures(), "no valid structured response")
        return result(response, tools, meter.measures())

    return QASystem("qa_langgraph_last", run)
