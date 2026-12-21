"""Scoring for the question set: typed answers, retrieval recall, citations."""

from enum import StrEnum
from pathlib import Path

from .schema import Answer, Documents, Evidence, NotFound, QARecord


class QAVerdict(StrEnum):
    Correct = "correct"
    Wrong = "wrong"
    Missed = "missed"  # expected a value, got not_found
    Hallucinated = "hallucinated"  # expected not_found, got a value


def load_questions(path: Path) -> list[QARecord]:
    records = [
        QARecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [r.id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids in {path}")
    return records


def same(expected: Answer, actual: Answer) -> bool:
    if isinstance(expected, Documents) and isinstance(actual, Documents):
        return set(expected.value) == set(actual.value)
    return expected == actual


def verdict(expected: Answer, actual: Answer) -> QAVerdict:
    if same(expected, actual):
        return QAVerdict.Correct
    if isinstance(actual, NotFound):
        return QAVerdict.Missed
    if isinstance(expected, NotFound):
        return QAVerdict.Hallucinated
    return QAVerdict.Wrong


def overlap(expected: Answer, actual: Answer) -> float | None:
    """Jaccard overlap for document-list answers."""
    if not isinstance(expected, Documents):
        return None
    got = set(actual.value) if isinstance(actual, Documents) else set[str]()
    want = set(expected.value)
    return len(want & got) / len(want | got) if want | got else 1.0


def key(e: Evidence) -> tuple[str, str]:
    return e.doc_id.strip().lower(), " ".join(e.section.casefold().split())


def recall(gold: list[Evidence], seen: list[Evidence]) -> float | None:
    """Share of gold evidence sections the system retrieved or read."""
    if not gold:
        return None
    got = {key(e) for e in seen}
    return sum(key(e) in got for e in gold) / len(gold)


def cited_gold(gold: list[Evidence], cited: list[Evidence]) -> bool | None:
    """Whether the system's own evidence includes at least one gold section."""
    if not gold:
        return None
    return bool({key(e) for e in gold} & {key(e) for e in cited})
