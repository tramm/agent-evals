from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

from corpus.clauses import ClauseSpec, check, tenure_spec
from corpus.export import write_case
from corpus.facts import Amendment, Duration, sample_facts
from corpus.phrases import calendar_date, duration, ordinal, words
from corpus.skeleton import heading, sample_skeleton
from corpus.truth import expected
from evals.cases import load_cases
from evals.run import RunRecord, report
from evals.scalars.schema import Cited, NotStated


def test_words_and_durations() -> None:
    assert [words(n) for n in (1, 12, 21, 45, 90)] == [
        "one",
        "twelve",
        "twenty-one",
        "forty-five",
        "ninety",
    ]
    assert duration(Duration(1, "years", "words_and_digits")) == "1 (one) year"
    assert duration(Duration(45, "days", "words")) == "forty-five days"
    assert duration(Duration(30, "days", "digits")) == "30 days"


def test_dates() -> None:
    assert [ordinal(n) for n in (1, 2, 3, 11, 12, 13, 21, 22)] == [
        "1st",
        "2nd",
        "3rd",
        "11th",
        "12th",
        "13th",
        "21st",
        "22nd",
    ]
    assert calendar_date(date(2026, 8, 10), True) == "10th August 2026"
    assert calendar_date(date(2025, 8, 11), False) == "11 August 2025"


# ---- the golden answer ----


def test_expected_baseline_cites_clause_labels() -> None:
    f = sample_facts(42)
    s = sample_skeleton(42, f)
    e = expected(f, s)
    assert (
        isinstance(e.effective_date, Cited) and e.effective_date.section == "Clause 1"
    )
    assert isinstance(e.auto_renewal, Cited) and e.auto_renewal.value is True
    assert isinstance(e.service_margin_percent, Cited)
    assert e.service_margin_percent.section == s.label("consideration")


def test_expected_renewal_rules() -> None:
    def renewal(tags: tuple[str, ...]):
        f = sample_facts(1, tags)
        return expected(f, sample_skeleton(1, f)).auto_renewal

    assert isinstance(r := renewal(("negation",)), Cited) and r.value is False
    assert isinstance(r := renewal(("implied_negation",)), Cited) and r.value is False


def test_expected_partial_document_is_not_stated_elsewhere() -> None:
    f = sample_facts(42)
    e = expected(f, sample_skeleton(42, f), frozenset({"tenure"}))
    assert isinstance(e.term_months, Cited)
    assert isinstance(e.payment_terms_days, NotStated)
    assert isinstance(e.material_breach_cure_days, NotStated)


def test_expected_amendment_wins() -> None:
    f = sample_facts(7, ("conflict", "xref"), "amendment")
    f = replace(
        f, amendment=Amendment("margin_percent", Decimal("8.0"), date(2026, 1, 1))
    )
    if f.margin_percent == Decimal("8.0"):
        f = replace(f, margin_percent=Decimal("6.0"))
    e = expected(f, sample_skeleton(7, f))
    assert isinstance(e.service_margin_percent, Cited)
    assert e.service_margin_percent.value == Decimal("8.0")
    assert e.service_margin_percent.section == "Amendment No. 1"


def test_expected_derived_has_no_end_date() -> None:
    f = sample_facts(3, ("derived",))
    assert isinstance(expected(f, sample_skeleton(3, f)).end_date, NotStated)


# ---- the clause checker ----


def baseline_tenure():
    f = replace(
        sample_facts(42),
        effective_date=date(2025, 8, 11),
        end_date=date(2026, 8, 10),
        term=Duration(12, "months", "digits"),
        renewal="not_auto",
    )
    s = sample_skeleton(42, f)
    return f, s, tenure_spec(f, s)


def good_text(spec: ClauseSpec) -> str:
    start, term, end, ref = spec.required
    return (
        f"This Agreement shall be effective from {start} and shall continue for a period of "
        f"{term}, ending on {end}, {ref}. This Agreement shall not be automatically renewed."
    )


def test_check_accepts_faithful_clause() -> None:
    f, _, spec = baseline_tenure()
    assert check(good_text(spec), spec, f) == []


def test_check_rejects_missing_phrase() -> None:
    f, _, spec = baseline_tenure()
    text = good_text(spec).replace(spec.required[2], "the end of the term")
    assert any("missing required phrase" in e for e in check(text, spec, f))


def test_check_rejects_invented_number_and_month() -> None:
    f, _, spec = baseline_tenure()
    text = good_text(spec) + " Either Party may give 90 days notice before March."
    errors = check(text, spec, f)
    assert any("number 90" in e for e in errors)
    assert any("month March" in e for e in errors)


def test_check_rejects_invented_number_word() -> None:
    f, _, spec = baseline_tenure()
    errors = check(
        good_text(spec) + " Notice shall be given within thirty days.", spec, f
    )
    assert any('"thirty"' in e for e in errors)


def test_check_rejects_wrong_renewal_wording() -> None:
    f, _, spec = baseline_tenure()
    text = good_text(spec).replace(
        "shall not be automatically renewed", "may be renewed by mutual consent"
    )
    assert any("renewal wording" in e for e in check(text, spec, f))


def test_check_rejects_heading() -> None:
    f, _, spec = baseline_tenure()
    assert any(
        "heading" in e for e in check("## 1. TENURE\n" + good_text(spec), spec, f)
    )


def test_stale_xref_cites_wrong_clause() -> None:
    f = sample_facts(9, ("stale_xref", "position"))
    s = sample_skeleton(9, f)
    assert s.stale_xref
    ref = tenure_spec(f, s).required[-1]
    assert ref.endswith(str(s.stale_xref[1])) or s.numbering == "roman"
    assert str(s.number("termination")) not in ref.split()[-1] or s.numbering == "roman"


# ---- export round trip ----


def test_case_round_trips_through_harness(tmp_path: Path) -> None:
    f, s, spec = baseline_tenure()
    record = write_case(f, s, {"tenure": good_text(spec)}, out_dir=tmp_path)
    text = (tmp_path / record.fixture).read_text()
    assert f"## {heading(s, 'tenure')}" in text
    (case,) = load_cases(tmp_path / "golden.jsonl")
    assert case.id == f.doc_id and "partial" in case.tags
    r = report([case], [RunRecord(case.id, 1, "ref", case.expected, 0.0)])
    assert r.accuracy == 1.0

    write_case(
        f, s, {"tenure": good_text(spec)}, out_dir=tmp_path
    )  # upsert, not append
    assert len(load_cases(tmp_path / "golden.jsonl")) == 1
