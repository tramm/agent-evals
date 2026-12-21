from decimal import Decimal
from pathlib import Path

import pytest

from corpus.plan import PLAN, materialize
from corpus.validate import sections
from evals.qa import systems
from evals.qa.retrieval import BM25, chunk_corpus, load_corpus, parties, section_texts
from evals.qa.run import CORPUS_GOLDEN, QA_PATH, QARunRecord, load_records, report, run
from evals.qa.schema import (
    Days,
    Documents,
    Evidence,
    NotFound,
    Percent,
    QARecord,
    QAResponse,
)
from evals.qa.score import (
    QAVerdict,
    cited_gold,
    load_questions,
    overlap,
    recall,
    verdict,
)


@pytest.fixture(scope="module")
def corpus() -> dict[str, str]:
    return load_corpus(CORPUS_GOLDEN)


# ---- scoring ----


def test_verdicts() -> None:
    d45, d30, nf = (
        Days(kind="days", value=45),
        Days(kind="days", value=30),
        NotFound(kind="not_found"),
    )
    assert verdict(d45, d45) == QAVerdict.Correct
    assert verdict(d45, d30) == QAVerdict.Wrong
    assert verdict(d45, nf) == QAVerdict.Missed
    assert verdict(nf, d30) == QAVerdict.Hallucinated
    assert (
        verdict(
            Percent(kind="percent", value=Decimal("6.0")),
            Percent(kind="percent", value=Decimal(6)),
        )
        == QAVerdict.Correct
    )


def test_document_lists_compare_as_sets() -> None:
    want = Documents(kind="documents", value=["ifm-0003", "ifm-0028"])
    assert (
        verdict(want, Documents(kind="documents", value=["ifm-0028", "ifm-0003"]))
        == QAVerdict.Correct
    )
    assert overlap(want, Documents(kind="documents", value=["ifm-0003"])) == 0.5


def test_recall_and_citation() -> None:
    gold = [Evidence(doc_id="ifm-0007", section="Amendment No. 1")]
    seen = [
        Evidence(doc_id="ifm-0007", section="amendment no.  1"),
        Evidence(doc_id="x", section="y"),
    ]
    assert recall(gold, seen) == 1.0
    assert recall([], seen) is None
    assert cited_gold(gold, [Evidence(doc_id="ifm-0007", section="Article 5")]) is False


# ---- system-side retrieval agrees with the corpus ----


def test_chunk_labels_match_the_corpus_validator(corpus: dict[str, str]) -> None:
    for doc_id, markdown in corpus.items():
        ours = {label for label, _ in section_texts(markdown)} - {"Preamble"}
        assert ours == set(sections(markdown)), doc_id


def test_parties_are_read_from_the_preamble(corpus: dict[str, str]) -> None:
    for r in PLAN:
        facts, _ = materialize(r)
        p = parties(r.doc_id, corpus[r.doc_id])
        assert (p.client, p.provider) == (
            facts.parties.client.upper(),
            facts.parties.provider,
        )


def test_bm25_finds_a_contract_by_its_parties(corpus: dict[str, str]) -> None:
    index = BM25(chunk_corpus(corpus))
    facts, _ = materialize(PLAN[0])
    hits = index.search(f"{facts.parties.client} {facts.parties.provider} payment", 8)
    assert hits and hits[0].doc_id == facts.doc_id


# ---- systems log what they saw; the runner round-trips ----


def stub_answer(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    contexts: list[str] = []

    def fake(
        system_id: str, question: str, context: str, *args: object, **kwargs: object
    ) -> systems.QAResult:
        # Each system runs as the agent named after it (its own run logs).
        assert system_id.startswith("qa_")
        contexts.append(context)
        return systems.QAResult(
            QAResponse(answer=NotFound(kind="not_found"), evidence=[])
        )

    monkeypatch.setattr(systems, "ask", fake)
    return contexts


def question(qid: str) -> QARecord:
    return next(q for q in load_questions(QA_PATH) if q.id == qid)


def test_gold_sees_the_question_documents(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str]
) -> None:
    contexts = stub_answer(monkeypatch)
    q = question("qa-004")
    result = systems.gold_system(corpus).run(q)
    assert recall(q.evidence, result.retrieved) == 1.0
    assert "=== Document ifm-0007 ===" in contexts[0]


def test_rag_logs_its_retrieved_chunks(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str]
) -> None:
    contexts = stub_answer(monkeypatch)
    result = systems.rag_system(corpus).run(question("qa-004"))
    assert 0 < len(result.retrieved) <= systems.RAG_K
    assert all(f"[{e.doc_id} | {e.section}]" in contexts[0] for e in result.retrieved)


def test_run_records_round_trip(
    monkeypatch: pytest.MonkeyPatch, corpus: dict[str, str], tmp_path: Path
) -> None:
    stub_answer(monkeypatch)
    cases = [question("qa-001"), question("qa-004")]
    records, path = run(systems.gold_system(corpus), cases, 2, 2, out_dir=tmp_path)
    assert len(path.read_text().splitlines()) == 4
    assert sorted(load_records(path), key=lambda r: (r.case_id, r.trial)) == sorted(
        records, key=lambda r: (r.case_id, r.trial)
    )
    text = report(cases, records)
    assert "missed 2" in text  # qa-004 expects 60 days; the stub says not_found
    assert "by trial" in text and "trial 2" in text
    assert "qa-004 [" in text and "] M M" in text  # missed in both trials


def test_all_runs_accuracy_counts_an_incomplete_run_as_wrong() -> None:
    q = question("qa-001")  # expects not_found
    answered = QAResponse(answer=NotFound(kind="not_found"), evidence=[])
    records = [
        QARunRecord(q.id, 1, "s", answered, [], 0.0),
        QARunRecord(q.id, 2, "s", None, [], 0.0, failure="FAILED: gave up"),
    ]
    text = report([q], records)
    assert "accuracy  all runs" in text
    assert "1.000     0.500" in text  # completed only, then incomplete counted wrong


def test_the_qa_answer_tool_cannot_give_up() -> None:
    from tether import ToolRegistry

    reg = ToolRegistry()
    # As the agent registers it: QA agents have no input tool, so the agent
    # itself would allow needs_input; the config must still leave it out.
    reg.register_terminal_tool(systems.TERMINAL, allow_needs_input=True)
    tool = reg.terminal_tool
    assert tool is not None
    assert tool.schema["properties"]["outcome"]["enum"] == ["completed"]
    assert "cannot_complete" not in systems.TERMINAL.notice
    # Not strict: no titles to copy as keys, and dates have a stated format.
    assert not tool.strict


def test_answer_schemas_have_no_titles_and_a_date_format() -> None:
    """What every framework receives: the runtime's tool schema and tool_schema()."""
    import json

    from tether import ToolRegistry
    from evals.framework_support import tool_schema
    from evals.scalars.schema import ScalarTerms

    reg = ToolRegistry()
    reg.register_terminal_tool(systems.TERMINAL, allow_needs_input=True)
    assert reg.terminal_tool is not None
    for schema in (reg.terminal_tool.schema, tool_schema(QAResponse), tool_schema(ScalarTerms)):
        text = json.dumps(schema)
        assert '"title": "Answer"' not in text and '"title": "Value"' not in text
        assert "YYYY-MM-DD" in text
    assert tool_schema(QAResponse)["title"] == "QAResponse"  # LangChain names its tool by it
