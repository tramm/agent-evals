"""Systems under test for the question set (docs/qa_suite.md, section 4).

gold, full, rag and agent answer with the eval model (gpt-5.6 unless EVAL_MODEL) through the tether runtime and a typed
QAResponse terminal tool; strands and langgraph (frameworks.py) use the same model, prompt,
tools and limits. Each returns the sections it saw, so retrieval can be scored.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass, field

from tether import (
    AgentConfig,
    ToolRegistry,
)
from tether.tool_registry import FunctionTool, TerminalToolConfig

from ..providers import runtime_model
from ..runtime import run_agent
from .retrieval import BM25, chunk_corpus, directory, section_texts
from .schema import Evidence, QARecord, QAResponse
from .tools import ContractIndex, ContractTools, show

RAG_K = 8
AGENT_TURNS = 10  # every agentic system gets the same caps
AGENT_TOKENS = 300_000

SYSTEM_PROMPT = """\
You answer questions about a collection of Indian facilities management service agreements \
between a Client and a Service Provider. Use only the contract text you are given or find \
with your tools.

Answer format:
- days, months, date, percent or yes_no for a single value; documents for a list of \
document ids (e.g. "ifm-0007").
- not_found when the answer is not in the collection: the contract named in the question \
is not one of the agreements, or it is but does not state what is asked. A contract \
matches only if both its Client and its Service Provider match the names in the question; \
an agreement with only one of them is a different contract. not_found is an answer: \
submit it with no evidence.
- Convert periods to the unit asked: a month is 30 days and a year is 12 months.
- evidence lists the sections that state the answer, as document id plus the top-level \
section label: a heading "4. TITLE" is "Clause 4"; "ARTICLE 4 – TITLE" is "Article 4"; \
"ARTICLE IV – TITLE" is "Article IV"; "ANNEXURE I – TITLE" is "Annexure I"; \
"AMENDMENT NO. 1" is "Amendment No. 1"; text before the first numbered heading is \
"Preamble". Never cite a sub-clause. Give no evidence for not_found.
"""

# Only `completed`: every question has an answer (not_found included), and the
# Strands and LangGraph systems get the bare QAResponse, so they cannot give up
# either. Both outcomes go: without cannot_complete, Luna gave up via needs_input.
# Not strict: with property titles gone from tool schemas, Luna no longer sends
# "Answer" for "answer", and under strict mode it garbled date years (1509-09-15)
# until dates had a stated format (found 26 Nov).
TERMINAL = TerminalToolConfig(
    "submit_answer",
    "Submit the answer and its evidence",
    QAResponse,
    allow_cannot_complete=False,
    allow_needs_input=False,
)


@dataclass
class QAResult:
    response: QAResponse | None  # None: the run did not complete
    retrieved: list[Evidence] = field(default_factory=lambda: list[Evidence]())
    failure: str | None = None  # why the run did not complete, from the agent runtime
    tokens: int | None = None  # input + output tokens, where the framework reports them
    agent_run_id: str | None = None  # the agents-runtime run, to read its log
    cached_tokens: int | None = None  # from the run's log (tether runtime)
    model_calls: int | None = None
    model_time_s: float | None = None
    tool_calls: dict[str, int] | None = None  # per contract tool (agentic systems)
    cache_write_tokens: int | None = None  # input tokens written to the cache (Anthropic)


@dataclass(frozen=True)
class QASystem:
    id: str
    run: Callable[[QARecord], QAResult]


def ask(
    system_id: str,
    question: str,
    context: str,
    registry: ToolRegistry | None = None,
    max_turns: int = 2,
    input_budget: int = 400_000,
) -> QAResult:
    """One answering run, as the agent named after the system."""
    model = runtime_model(timeout_s=300)
    config = AgentConfig(
        max_turns=max_turns,
        input_token_budget=input_budget,
        output_token_budget=40_000,
        max_output_tokens_per_call=6_000,
        terminal_tool=TERMINAL,
    )
    goal = f"{context}\n\nQuestion: {question}" if context else f"Question: {question}"
    trial = run_agent(
        system_id, model, registry or ToolRegistry(), config, goal, SYSTEM_PROMPT
    )
    response = QAResponse.model_validate(trial.response.raw) if trial.completed else None
    m = trial.measures
    return QAResult(
        response,
        failure=trial.failure,
        tokens=m.tokens,
        agent_run_id=trial.run_id,
        cached_tokens=m.cached_tokens,
        model_calls=m.model_calls,
        model_time_s=m.model_time_s,
        cache_write_tokens=m.cache_write_tokens,
    )


def seen_by(result: QAResult, retrieved: list[Evidence]) -> QAResult:
    result.retrieved = retrieved
    return result


def documents_block(corpus: dict[str, str], doc_ids: list[str]) -> str:
    return "\n\n".join(f"=== Document {i} ===\n{corpus[i]}" for i in doc_ids)


def all_sections(corpus: dict[str, str], doc_ids: list[str]) -> list[Evidence]:
    return [
        Evidence(doc_id=i, section=label)
        for i in doc_ids
        for label, _ in section_texts(corpus[i])
    ]


def gold_system(corpus: dict[str, str]) -> QASystem:
    """Perfect retrieval: the full text of the documents the question is about."""

    def run(case: QARecord) -> QAResult:
        if case.documents:
            context = documents_block(corpus, case.documents)
        else:
            context = f"Contracts in the collection:\n{directory(corpus)}"
        return seen_by(
            ask("qa_gold", case.question, context), all_sections(corpus, case.documents)
        )

    return QASystem("qa_gold", run)


def full_system(corpus: dict[str, str]) -> QASystem:
    """Every document in one prompt."""
    ids = sorted(corpus)
    context = documents_block(corpus, ids)
    seen = all_sections(corpus, ids)

    def run(case: QARecord) -> QAResult:
        return seen_by(ask("qa_full", case.question, context, input_budget=900_000), seen)

    return QASystem("qa_full", run)


def rag_system(corpus: dict[str, str]) -> QASystem:
    """BM25 over section chunks, top 8, one answering call."""
    index = BM25(chunk_corpus(corpus))

    def run(case: QARecord) -> QAResult:
        hits = index.search(case.question, RAG_K)
        context = f"Retrieved contract passages:\n\n{show(hits)}"
        seen = [Evidence(doc_id=c.doc_id, section=c.section) for c in hits]
        return seen_by(ask("qa_rag", case.question, context), seen)

    return QASystem("qa_rag", run)


def agent_system(corpus: dict[str, str]) -> QASystem:
    """An agent on the tether runtime that lists, searches and reads contracts."""
    index = ContractIndex(corpus)

    def run(case: QARecord) -> QAResult:
        tools = ContractTools(index)
        registry = ToolRegistry()
        for fn in tools.functions():
            registry.add(
                FunctionTool(fn, name=fn.__name__, description=fn.__doc__ or "")
            )
        result = ask(
            "qa_agent",
            case.question,
            "",
            registry,
            # EVAL_AGENT_TURNS: a lower limit to reach the last turn on purpose
            max_turns=int(os.environ.get("EVAL_AGENT_TURNS") or AGENT_TURNS),
            input_budget=AGENT_TOKENS,
        )
        result.tool_calls = dict(tools.calls)
        return seen_by(result, tools.seen)

    return QASystem("qa_agent", run)


def strands_system(corpus: dict[str, str]) -> QASystem:
    from .frameworks import strands_system as build

    return build(corpus)


def langgraph_system(corpus: dict[str, str]) -> QASystem:
    from .frameworks import langgraph_system as build

    return build(corpus)


def langgraph_auto_system(corpus: dict[str, str]) -> QASystem:
    """LangGraph with tool_choice="auto" instead of LangChain's "any" (an experiment)."""
    from .frameworks import langgraph_system as build

    return build(corpus, tool_choice="auto")


def strands_last_system(corpus: dict[str, str]) -> QASystem:
    """Strands; tether's last-turn rule on the 10th call."""
    from .frameworks import strands_last_system as build

    return build(corpus)


def langgraph_last_system(corpus: dict[str, str]) -> QASystem:
    """LangGraph, tool choice left to the model; tether's last-turn rule on the 10th call."""
    from .frameworks import langgraph_last_system as build

    return build(corpus)


SYSTEMS: dict[str, Callable[[dict[str, str]], QASystem]] = {
    "gold": gold_system,
    "full": full_system,
    "rag": rag_system,
    "agent": agent_system,
    "strands": strands_system,
    "strands_last": strands_last_system,
    "langgraph": langgraph_system,
    "langgraph_auto": langgraph_auto_system,
    "langgraph_last": langgraph_last_system,
}
