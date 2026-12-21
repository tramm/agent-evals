"""M5: the independent reader, document-level retry, and quarantine. No API calls."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

import corpus.document
from corpus.clauses import ClauseSpec, Realized
from corpus.document import build_case
from corpus.facts import ContractFacts, sample_facts
from corpus.phrases import duration
from corpus.skeleton import sample_skeleton
from corpus.validate import (
    read_dates,
    read_days,
    read_durations,
    read_months,
    read_values,
)
from evals.cases import load_cases

RENEWAL = {
    "auto": "This Agreement shall automatically renew for a further period.",
    "not_auto": "This Agreement shall not be automatically renewed.",
    "mutual": "This Agreement may be renewed on terms the Parties mutually agree.",
    "silent": "",
}


def faithful(spec: ClauseSpec, facts: ContractFacts) -> str:
    text = " ".join(spec.required) + "."
    if spec.clause == "tenure":
        text += " " + RENEWAL[facts.renewal]
    return text


# ---- the reader ----


def test_reads_dates_in_every_format() -> None:
    text = "from 11 August 2025, or 11th August 2025, or the 3rd day of May, 2026"
    assert read_dates(text) == {date(2025, 8, 11), date(2026, 5, 3)}


def test_reads_durations_in_digits_words_and_both() -> None:
    assert read_days("within 45 days") == {45}
    assert read_days("within forty-five days") == {45}
    assert read_days("by giving 30 (thirty) days notice") == {30}
    assert read_days("one month notice") == {30}
    assert read_days("15 (fifteen) working days") == {15}
    assert read_months("a period of 1 (one) year") == {12}
    assert read_months("36 (thirty-six) months") == {36}


def test_flags_digits_and_words_that_disagree() -> None:
    _, mismatches = read_durations("within 30 (forty) days and 12 (twelve) months")
    assert mismatches == ["30 (forty) days"]


def test_reads_invoice_day_and_margin() -> None:
    assert read_values("invoice_day_of_month", "on the 5th day of each month") == {5}
    assert read_values(
        "service_margin_percent", "a margin of 6.0% or 7.5 per cent"
    ) == {
        Decimal("6.0"),
        Decimal("7.5"),
    }


# ---- retry and quarantine ----


def test_corrupted_clause_is_regenerated_with_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First draft of Consideration states the wrong payment period; round 2 fixes it."""
    f = sample_facts(42)
    s = sample_skeleton(42, f)
    assert f.payment_days
    right = duration(f.payment_days)
    calls: list[tuple[str, tuple[str, ...]]] = []

    def corrupting(
        spec: ClauseSpec, facts: ContractFacts, feedback: tuple[str, ...] = ()
    ) -> Realized:
        calls.append((spec.clause, feedback))
        text = faithful(spec, facts)
        if spec.clause == "consideration" and not feedback:
            text = text.replace(
                right, "99 days"
            )  # slips past the clause checker's phrase list
        return Realized(text, 1, False)

    monkeypatch.setattr(corpus.document, "realize", corrupting)
    outcome = build_case(f, s, out_dir=tmp_path)
    assert outcome.written and outcome.rounds == 2
    retried = [(c, fb) for c, fb in calls if fb]
    assert [c for c, _ in retried] == ["consideration"]  # only the clause at fault
    assert any("payment_terms_days" in msg for msg in retried[0][1])
    (case,) = load_cases(tmp_path / "golden.jsonl")
    assert case.id == f.doc_id


def test_persistent_corruption_is_quarantined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = sample_facts(42)
    s = sample_skeleton(42, f)
    assert f.payment_days
    right = duration(f.payment_days)

    def always_wrong(
        spec: ClauseSpec, facts: ContractFacts, feedback: tuple[str, ...] = ()
    ) -> Realized:
        text = faithful(spec, facts)
        return Realized(
            text.replace(right, "99 days") if spec.clause == "consideration" else text,
            1,
            False,
        )

    monkeypatch.setattr(corpus.document, "realize", always_wrong)
    outcome = build_case(f, s, out_dir=tmp_path)
    assert not outcome.written and outcome.rounds == corpus.document.MAX_ROUNDS
    assert (tmp_path / "quarantine" / f"{f.doc_id}.json").is_file()
    assert (tmp_path / "quarantine" / f"{f.doc_id}.md").is_file()
    assert not (tmp_path / "golden.jsonl").exists()  # never admitted


def test_mismatched_number_words_are_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'30 (forty) days': the phrase check alone would miss a corrupted word."""
    f = sample_facts(11, ("numeric",))
    s = sample_skeleton(11, f)

    def bad_words(
        spec: ClauseSpec, facts: ContractFacts, feedback: tuple[str, ...] = ()
    ) -> Realized:
        text = faithful(spec, facts)
        if spec.clause == "termination":
            text += " Notices take 30 (forty) days."
        return Realized(text, 1, False)

    monkeypatch.setattr(corpus.document, "realize", bad_words)
    outcome = build_case(f, s, out_dir=tmp_path)
    assert not outcome.written
    assert any("digits and words disagree" in i for i in outcome.issues)
