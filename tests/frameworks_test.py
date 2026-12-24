"""Strands and LangGraph systems, end to end against scripted fake models. No API calls."""

import json
import re
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from strands.models.model import Model

import evals.frameworks as extraction
from evals.cases import load_cases
from evals.framework_support import tool_schema
from evals.qa.frameworks import langgraph_system, strands_system
from evals.qa.retrieval import load_corpus
from evals.qa.run import CORPUS_GOLDEN, QA_PATH
from evals.qa.schema import QAResponse
from evals.qa.score import load_questions

SEARCH = ("search_contracts", {"query": "Vedanta Valley Shubham payment invoice"})
ANSWER = {
    "answer": {"kind": "days", "value": 60},
    "evidence": [{"doc_id": "ifm-0007", "section": "Amendment No. 1"}],
}


@pytest.fixture(scope="module")
def corpus() -> dict[str, str]:
    return load_corpus(CORPUS_GOLDEN)


@pytest.fixture(scope="module")
def question() -> Any:
    return next(q for q in load_questions(QA_PATH) if q.id == "qa-004")


def without_descriptions(node: Any) -> Any:
    if isinstance(node, dict):
        items = cast(dict[str, Any], node).items()
        return {k: without_descriptions(v) for k, v in items if k != "description"}
    if isinstance(node, list):
        return [without_descriptions(v) for v in cast(list[Any], node)]
    return node


# ---- Strands ----


class ScriptedStrandsModel(Model):
    """Emits one scripted tool call per turn; records what the agent sent it."""

    def __init__(self, script: list[tuple[str, dict[str, Any]]]) -> None:
        self.script = list(script)
        self.calls = 0
        self.tool_specs: list[Any] = []

    def update_config(self, **model_config: Any) -> None: ...

    def get_config(self) -> Any:
        return {}

    def structured_output(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def stream(
        self, messages: Any, tool_specs: Any = None, *args: Any, **kwargs: Any
    ) -> AsyncIterator[Any]:  # type: ignore[override]
        self.tool_specs = tool_specs or []
        self.calls += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.script:
            name, tool_input = self.script.pop(0)
            tool_use = {"toolUseId": f"call-{self.calls}", "name": name}
            yield {"contentBlockStart": {"start": {"toolUse": tool_use}}}
            yield {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": json.dumps(tool_input)}}
                }
            }
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockDelta": {"delta": {"text": "done"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        usage = {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
        yield {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}}


def use_strands(
    monkeypatch: pytest.MonkeyPatch, script: list[tuple[str, dict[str, Any]]]
) -> ScriptedStrandsModel:
    model = ScriptedStrandsModel(script)

    def factory(**_: Any) -> ScriptedStrandsModel:
        return model

    monkeypatch.setattr("strands.models.openai.OpenAIModel", factory)
    return model


def test_strands_searches_submits_and_stops(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    model = use_strands(monkeypatch, [SEARCH, ("submit_answer", ANSWER)])
    result = strands_system(corpus).run(question)
    assert result.response == QAResponse.model_validate(ANSWER)
    assert result.retrieved, "search hits are logged as retrieved"
    assert model.calls == 2, "the run stops after a valid submission"
    assert result.tokens == 30
    assert result.model_calls == 2
    assert result.tool_calls == {"search_contracts": 1}


def test_strands_sees_the_canonical_schema(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    model = use_strands(monkeypatch, [("submit_answer", ANSWER)])
    strands_system(corpus).run(question)
    specs = {s["name"]: s for s in model.tool_specs}
    assert set(specs) == {
        "list_contracts",
        "search_contracts",
        "read_section",
        "submit_answer",
    }
    submit = specs["submit_answer"]["inputSchema"]["json"]
    # Strands only fills in missing "description" keys; the structure is ours, unchanged
    assert without_descriptions(submit) == without_descriptions(tool_schema(QAResponse))
    assert len(submit["properties"]["answer"]["oneOf"]) == 7
    assert "$ref" not in json.dumps(submit)


def test_strands_rejects_then_accepts(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    bad: dict[str, Any] = {"answer": {"kind": "days", "value": "sixty"}, "evidence": []}
    use_strands(monkeypatch, [("submit_answer", bad), ("submit_answer", ANSWER)])
    result = strands_system(corpus).run(question)
    assert result.response == QAResponse.model_validate(ANSWER)


def test_strands_without_submission_is_incomplete(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    use_strands(monkeypatch, [])
    result = strands_system(corpus).run(question)
    assert (
        result.response is None
        and result.failure
        and "no valid submission" in result.failure
    )


class RecordingStrandsModel(ScriptedStrandsModel):
    """Also records, per model call, the messages and tool choice it was sent."""

    def __init__(self, script: list[tuple[str, dict[str, Any]]]) -> None:
        super().__init__(script)
        self.sent: list[list[Any]] = []
        self.choices: list[Any] = []

    async def stream(
        self, messages: Any, tool_specs: Any = None, *args: Any, **kwargs: Any
    ) -> AsyncIterator[Any]:  # type: ignore[override]
        self.sent.append(json.loads(json.dumps(messages, default=str)))
        self.choices.append(kwargs.get("tool_choice"))
        async for event in super().stream(messages, tool_specs, *args, **kwargs):
            yield event


def use_recording_strands(
    monkeypatch: pytest.MonkeyPatch, script: Sequence[tuple[str, dict[str, Any]]]
) -> RecordingStrandsModel:
    model = RecordingStrandsModel(list(script))

    def factory(**_: Any) -> RecordingStrandsModel:
        return model

    monkeypatch.setattr("strands.models.openai.OpenAIModel", factory)
    return model


def notice_count(messages: list[Any], notice: str) -> int:
    return sum(
        1 for m in messages for block in m.get("content", []) if block.get("text") == notice
    )


def test_strands_last_changes_only_the_tenth_call(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from evals.qa.frameworks import strands_last_system
    from evals.qa.systems import AGENT_TURNS, TERMINAL

    model = use_recording_strands(
        monkeypatch, [SEARCH] * (AGENT_TURNS - 1) + [("submit_answer", ANSWER)]
    )
    system = strands_last_system(corpus)
    result = system.run(question)
    assert system.id == "qa_strands_last"
    assert result.response == QAResponse.model_validate(ANSWER)
    assert model.calls == AGENT_TURNS
    assert model.choices == [None] * (AGENT_TURNS - 1) + [{"tool": {"name": "submit_answer"}}]
    for messages in model.sent[:-1]:  # calls 1 to 9: no notice
        assert notice_count(messages, TERMINAL.notice) == 0
    last = model.sent[-1][-1]
    assert last["role"] == "user" and last["content"] == [{"text": TERMINAL.notice}]
    assert notice_count(model.sent[-1], TERMINAL.notice) == 1


def test_strands_last_makes_no_eleventh_call(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from evals.qa.frameworks import strands_last_system
    from evals.qa.systems import AGENT_TURNS

    # a model that ignores the named tool and searches again
    model = use_recording_strands(monkeypatch, [SEARCH] * (AGENT_TURNS + 2))
    result = strands_last_system(corpus).run(question)
    assert result.response is None and result.failure
    assert model.calls == AGENT_TURNS


def test_strands_last_early_answer_is_untouched(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from evals.qa.frameworks import strands_last_system

    model = use_recording_strands(monkeypatch, [SEARCH, ("submit_answer", ANSWER)])
    result = strands_last_system(corpus).run(question)
    assert result.response == QAResponse.model_validate(ANSWER)
    assert model.choices == [None, None]


def test_strands_last_turn_keeps_the_notice_out_of_the_history() -> None:
    from strands.middleware import InvokeModelContext

    from evals.qa.frameworks import strands_last_turn

    history: list[Any] = [
        {"role": "user", "content": [{"text": "Question: q"}]},
        {"role": "assistant", "content": [{"text": "a"}]},
    ]
    context = InvokeModelContext(
        agent=cast(Any, None), messages=list(history), system_prompt="s",
        tool_specs=[], tool_choice=None, invocation_state={}, model=cast(Any, None),
    )
    changed = strands_last_turn("submit_answer", "last", turns=2)(context)
    assert changed.messages[-1] == {"role": "user", "content": [{"text": "last"}]}
    assert changed.tool_choice == {"tool": {"name": "submit_answer"}}
    assert context.messages == history  # the context passed in is not changed
    untouched = strands_last_turn("submit_answer", "last", turns=3)(context)
    assert untouched is context


# ---- LangGraph ----


class ScriptedChatModel(FakeMessagesListChatModel):
    bound: ClassVar[list[Any]] = []
    bound_kwargs: ClassVar[dict[str, Any]] = {}

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        ScriptedChatModel.bound = list(tools)
        ScriptedChatModel.bound_kwargs = kwargs
        return self


def use_langgraph(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, dict[str, Any]]]
) -> None:
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    responses = [
        AIMessage(
            content="",
            tool_calls=[{"name": n, "args": a, "id": f"c{i}"}],
            usage_metadata=usage,
        )  # type: ignore[arg-type]
        for i, (n, a) in enumerate(calls)
    ]
    def factory(**_: Any) -> ScriptedChatModel:
        return ScriptedChatModel(responses=cast(list[BaseMessage], responses))

    monkeypatch.setattr("langchain_openai.ChatOpenAI", factory)


def test_langgraph_searches_and_submits(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    use_langgraph(monkeypatch, [SEARCH, ("submit_answer", ANSWER)])
    result = langgraph_system(corpus).run(question)
    assert result.response == QAResponse.model_validate(ANSWER)
    assert result.retrieved
    assert result.tokens == 30
    names: set[Any] = {
        t["name"] if isinstance(t, dict) else getattr(t, "name", None)
        for t in ScriptedChatModel.bound
    }
    assert {"search_contracts", "read_section", "list_contracts"} <= names


def test_langgraph_invalid_submission_is_incomplete(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    use_langgraph(
        monkeypatch,
        [("submit_answer", {"answer": {"kind": "days", "value": "x"}, "evidence": []})],
    )
    result = langgraph_system(corpus).run(question)
    assert result.response is None and result.failure


def test_langgraph_reports_calls_and_tool_use(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    use_langgraph(monkeypatch, [SEARCH, ("submit_answer", ANSWER)])
    result = langgraph_system(corpus).run(question)
    assert result.model_calls == 2
    assert result.model_time_s is not None and result.model_time_s >= 0
    assert result.tool_calls == {"search_contracts": 1}
    # LangChain's structured output forces a tool call on every turn.
    assert ScriptedChatModel.bound_kwargs["tool_choice"] == "any"


def test_langgraph_auto_lets_the_model_choose(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from evals.qa.frameworks import langgraph_system as build

    use_langgraph(monkeypatch, [SEARCH, ("submit_answer", ANSWER)])
    system = build(corpus, tool_choice="auto")
    result = system.run(question)
    assert system.id == "qa_langgraph_auto"
    assert ScriptedChatModel.bound_kwargs["tool_choice"] == "auto"
    assert result.response == QAResponse.model_validate(ANSWER)


class RecordingChatModel(ScriptedChatModel):
    """Also records, per model call, the tool choice it was bound with and the messages."""

    choices: ClassVar[list[Any]] = []
    sent: ClassVar[list[list[BaseMessage]]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        RecordingChatModel.choices.append(kwargs.get("tool_choice"))
        return super().bind_tools(tools, **kwargs)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        RecordingChatModel.sent.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def use_recording(
    monkeypatch: pytest.MonkeyPatch, calls: Sequence[tuple[str, dict[str, Any]]]
) -> None:
    RecordingChatModel.choices, RecordingChatModel.sent = [], []
    responses = [
        AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"c{i}"}])
        for i, (n, a) in enumerate(calls)
    ]

    def factory(**_: Any) -> RecordingChatModel:
        return RecordingChatModel(responses=cast(list[BaseMessage], responses))

    monkeypatch.setattr("langchain_openai.ChatOpenAI", factory)


def test_langgraph_last_changes_only_the_tenth_call(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from langchain_core.messages import HumanMessage

    from evals.qa.frameworks import langgraph_last_system
    from evals.qa.systems import AGENT_TURNS, TERMINAL

    use_recording(monkeypatch, [SEARCH] * (AGENT_TURNS - 1) + [("submit_answer", ANSWER)])
    system = langgraph_last_system(corpus)
    result = system.run(question)
    assert system.id == "qa_langgraph_last"
    assert result.response == QAResponse.model_validate(ANSWER)
    assert result.model_calls == AGENT_TURNS
    assert RecordingChatModel.choices == ["auto"] * (AGENT_TURNS - 1) + ["submit_answer"]
    notice = TERMINAL.notice
    for messages in RecordingChatModel.sent[:-1]:  # calls 1 to 9: no notice
        assert not any(m.content == notice for m in messages)
    last = RecordingChatModel.sent[-1][-1]
    assert isinstance(last, HumanMessage) and last.content == notice
    # the notice is sent on that call only, as tether sends it
    assert sum(m.content == notice for m in RecordingChatModel.sent[-1]) == 1


def test_langgraph_last_makes_no_eleventh_call(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from evals.qa.frameworks import langgraph_last_system
    from evals.qa.systems import AGENT_TURNS

    # a model that ignores the named tool and searches again
    use_recording(monkeypatch, [SEARCH] * (AGENT_TURNS + 2))
    result = langgraph_last_system(corpus).run(question)
    assert result.response is None and result.failure
    assert result.model_calls == AGENT_TURNS
    assert len(RecordingChatModel.sent) == AGENT_TURNS


def test_langgraph_last_early_answer_is_untouched(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from evals.qa.frameworks import langgraph_last_system

    use_recording(monkeypatch, [SEARCH, ("submit_answer", ANSWER)])
    result = langgraph_last_system(corpus).run(question)
    assert result.response == QAResponse.model_validate(ANSWER)
    assert RecordingChatModel.choices == ["auto", "auto"]
    assert result.tool_calls == {"search_contracts": 1}


def test_langgraph_last_invalid_submission_is_incomplete(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], question: Any
) -> None:
    from evals.qa.frameworks import langgraph_last_system

    invalid: dict[str, Any] = {"answer": {"kind": "days", "value": "x"}, "evidence": []}
    use_recording(monkeypatch, [("submit_answer", invalid), SEARCH])
    result = langgraph_last_system(corpus).run(question)
    assert result.response is None
    assert result.failure == "no valid structured response"
    assert result.model_calls == 1  # the run ends, as langgraph_auto's does


# ---- scalar extraction ----


def golden_case() -> Any:
    return load_cases(Path(__file__).parent / "fixtures" / "scalars" / "golden.jsonl")[0]


def test_strands_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    case = golden_case()
    terms = case.expected.model_dump(mode="json")
    model = use_strands(monkeypatch, [("extract_terms", terms)])
    assert extraction.run_strands(case).output == case.expected
    assert {s["name"] for s in model.tool_specs} == {"extract_terms"}
    assert not re.search(r"\$ref", json.dumps(model.tool_specs))


def test_langgraph_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    case = golden_case()
    use_langgraph(
        monkeypatch, [("extract_terms", case.expected.model_dump(mode="json"))]
    )
    assert extraction.run_langgraph(case).output == case.expected
