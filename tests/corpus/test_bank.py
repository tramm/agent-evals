from dataclasses import replace

from corpus.bank import check_bank_text, fill, slots
from corpus.clauses import check, consideration_spec, termination_spec
from corpus.document import definitions_text
from corpus.facts import Duration, sample_facts
from corpus.phrases import duration
from corpus.skeleton import sample_skeleton
from corpus.truth import expected
from evals.scalars.schema import Cited

# ---- bank checker ----


def test_bank_accepts_statute_years_and_slots() -> None:
    text = (
        "(a) The Service Provider shall comply with the Minimum Wages Act, 1948 and the laws "
        "of the State of {state}."
    )
    assert check_bank_text(text, "labour") == []


def test_bank_rejects_stray_duration_amount_and_unknown_slot() -> None:
    text = (
        "The Service Provider shall replace staff within {replacement_days}, absentees within "
        "{absenteeism_hours} and leavers within {attrition_days}, and shall file returns "
        "within 30 days and pay Rs. 500 for {city}."
    )
    errors = check_bank_text(text, "covenants")
    assert any('duration "30 days"' in e for e in errors)
    assert any("amount" in e for e in errors)
    assert any("unknown placeholder {city}" in e for e in errors)


def test_bank_rejects_missing_slot_and_word_duration() -> None:
    errors = check_bank_text("Obligations survive for five years.", "confidentiality")
    assert any("missing placeholder" in e for e in errors)
    assert any("five years" in e for e in errors)


def test_fill_uses_sampled_numbers() -> None:
    f = sample_facts(42)
    text = fill("replace within {replacement_days}; seat at {city}", slots(f))
    assert f"{f.replacement_days} (" in text and f.parties.city in text


# ---- fact clause checkers ----


def test_notice_vs_cure_rejects_a_remedy_window() -> None:
    f = sample_facts(3, ("notice_vs_cure",))
    spec = termination_spec(f, sample_skeleton(3, f))
    assert f.breach_notice
    notice, breach = duration(f.convenience_notice), duration(f.breach_notice)
    who = "Either Party" if f.convenience_party == "either" else "The Client"
    good = (
        f"{who} may terminate this Agreement without assigning any reason by giving {notice} "
        f"written notice. On a material breach by the Service Provider, the Client may "
        f"terminate this Agreement by serving {breach} notice."
    )
    assert check(good, spec, f) == []
    bad = good.replace("by serving", "if the breach is not remedied, by serving")
    assert any("remedy/cure" in e for e in check(bad, spec, f))


def test_termination_rejects_notice_outside_convenience_sentence() -> None:
    f = replace(
        sample_facts(4),
        convenience_party="either",
        cure=Duration(15, "days", "digits"),
        breach_notice=None,
    )
    spec = termination_spec(f, sample_skeleton(4, f))
    notice = duration(f.convenience_notice)
    text = (
        f"Either Party may terminate this Agreement by giving {notice} notice. If a material "
        "breach is not remedied within 15 days of notice, the Client may terminate forthwith."
    )
    assert any("without-cause" in e for e in check(text, spec, f))


def test_annexure_margin_must_not_appear_in_clause() -> None:
    f = sample_facts(6, ("table",))
    spec = consideration_spec(f, sample_skeleton(6, f))
    text = " ".join(spec.required) + f" The margin is {f.margin_percent}%."
    assert any("belongs in Annexure I" in e for e in check(text, spec, f))


# ---- xref through Definitions ----


def test_credit_period_is_cited_to_definitions() -> None:
    f = sample_facts(7, ("conflict", "xref"), "precedence")
    s = sample_skeleton(7, f)
    assert s.defines_credit_period and f.payment_days
    assert f"means {duration(f.payment_days)}" in definitions_text(f, s)
    e = expected(f, s)
    assert isinstance(e.payment_terms_days, Cited) or f.precedence == "annexure"
    if f.precedence == "agreement":
        assert isinstance(e.payment_terms_days, Cited)
        assert e.payment_terms_days.section == s.label("definitions")
    assert any("Credit Period" in r for r in consideration_spec(f, s).required)
