from collections import Counter
from pathlib import Path

from corpus.questions import QA_PATH, build_questions, load_docs
from corpus.validate import sections
from evals.qa.schema import NotFound
from evals.qa.score import load_questions


def test_question_set_is_deterministic(tmp_path: Path) -> None:
    out = tmp_path / "qa.jsonl"
    build_questions(out)
    assert out.read_text() == QA_PATH.read_text()


def test_every_type_is_present() -> None:
    types = Counter(q.qtype for q in load_questions(QA_PATH))
    for qtype in (
        "lookup",
        "trap",
        "definition",
        "precedence",
        "amendment",
        "temporal",
        "list",
    ):
        assert types[qtype] >= 1, qtype
    assert types["negative"] >= 5  # spec 2.3
    assert types["no_such_contract"] >= 1


def test_evidence_sections_exist_and_match_answers() -> None:
    docs = load_docs()
    for q in load_questions(QA_PATH):
        assert isinstance(q.expected, NotFound) == (not q.evidence), q.id
        for ev in q.evidence:
            assert ev.doc_id in q.documents, q.id
            assert ev.section in sections(docs[ev.doc_id].text), (q.id, ev)


def test_names_point_at_the_question_documents() -> None:
    docs = load_docs()
    for q in load_questions(QA_PATH):
        if q.qtype in ("list", "temporal"):
            continue
        named = sorted(d.id for d in docs.values() if d.name in q.question)
        assert named == q.documents, q.id


def test_both_splits_hold_each_common_type() -> None:
    by_type: dict[str, set[str]] = {}
    for q in load_questions(QA_PATH):
        by_type.setdefault(q.qtype, set()).add(q.tags[-1])
    for qtype in ("trap", "definition", "negative", "list"):
        assert by_type[qtype] == {"dev", "test"}, qtype
