from dataclasses import replace
from decimal import Decimal

import pytest

import corpus.document
from corpus.clauses import ClauseSpec, Realized
from corpus.document import build_clauses
from corpus.export import render
from corpus.facts import ConflictKind, ContractFacts, sample_facts
from corpus.phrases import duration
from corpus.skeleton import Numbering, Skeleton, sample_skeleton
from corpus.tables import sla_numbers
from corpus.truth import expected
from corpus.validate import check_document, label_of_heading, sections

RENEWAL = {
    "auto": "This Agreement shall automatically renew for a further period.",
    "not_auto": "This Agreement shall not be automatically renewed.",
    "mutual": "This Agreement may be renewed on terms the Parties mutually agree.",
    "silent": "",
}


@pytest.fixture(autouse=True)
def no_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fact clauses become their required phrases; no API calls in this module."""

    def fake(
        spec: ClauseSpec, facts: ContractFacts, feedback: tuple[str, ...] = ()
    ) -> Realized:
        text = " ".join(spec.required) + "."
        if spec.clause == "tenure":
            text += " " + RENEWAL[facts.renewal]
        return Realized(text, 1, True)

    monkeypatch.setattr(corpus.document, "realize", fake)


def build(
    seed: int,
    tags: tuple[str, ...],
    numbering: Numbering | None = None,
    conflict: ConflictKind | None = None,
) -> tuple[ContractFacts, Skeleton, str]:
    f = sample_facts(seed, tags, conflict)
    s = sample_skeleton(seed, f)
    if numbering:
        s = replace(s, numbering=numbering)
    return f, s, render(f, s, build_clauses(f, s))


def test_heading_labels() -> None:
    assert label_of_heading("12. TERMINATION") == "Clause 12"
    assert label_of_heading("ARTICLE 4 – CONSIDERATION & PAYMENTS") == "Article 4"
    assert label_of_heading("ARTICLE XIII – TERMINATION") == "Article XIII"
    assert label_of_heading("ANNEXURE I – COMMERCIALS") == "Annexure I"
    assert label_of_heading("AMENDMENT NO. 1") == "Amendment No. 1"
    assert label_of_heading("SERVICES AGREEMENT") is None


@pytest.mark.parametrize("numbering", ["clause", "article", "roman"])
def test_every_numbering_scheme_validates(numbering: Numbering) -> None:
    docs: list[tuple[int, tuple[str, ...], ConflictKind | None]] = [
        (42, ("baseline",), None),
        (7, ("conflict", "xref"), "amendment"),
        (12, ("conflict", "table"), "precedence"),
        (8, ("derived",), None),
    ]
    for seed, tags, conflict in docs:
        f, s, md = build(seed, tags, numbering, conflict)
        assert check_document(md, f, s, expected(f, s)) == [], (seed, numbering)
        labels = set(sections(md))
        assert {s.label(c) for c in s.section_order} <= labels
        assert {"Annexure I", "Annexure II", "Annexure III"} <= labels


def test_corrupted_value_is_caught() -> None:
    f, s, md = build(42, ("baseline",))
    e = expected(f, s)
    assert f.payment_days
    phrase = duration(f.payment_days)
    corrupted = md.replace(phrase, "99 days")
    errors = check_document(corrupted, f, s, e)
    assert any("payment_terms_days" in err for err in errors)


def test_wrong_label_is_caught() -> None:
    f, s, md = build(42, ("baseline",))
    e = expected(f, s)
    heading = f"## {s.number('termination')}. TERMINATION"
    corrupted = md.replace(heading, "## 99. TERMINATION")
    assert any("not a heading" in err for err in check_document(corrupted, f, s, e))


def test_flipped_renewal_is_caught() -> None:
    f, s, md = build(3, ("negation",))
    corrupted = md.replace(
        "shall not be automatically renewed", "shall automatically renew"
    )
    errors = check_document(corrupted, f, s, expected(f, s))
    assert any("auto_renewal" in err for err in errors)


def test_margin_only_in_annexure_for_table_docs() -> None:
    f, s, md = build(6, ("table",))
    found = sections(md)
    margin = f"{f.margin_percent}%"
    assert margin in found["Annexure I"]
    assert margin not in found[s.label("consideration")]


def test_position_clause_is_deep_in_the_body() -> None:
    for seed in range(20):
        f, s, md = build(seed, ("position",))
        assert check_document(md, f, s, expected(f, s)) == [], seed


def test_position_check_rejects_an_early_clause() -> None:
    f, _, _ = build(15, ("position", "distractor"))
    unmoved: Skeleton = sample_skeleton(15, replace(f, tags=("distractor",)))
    _, _, early = build(15, ("distractor",))
    errors = check_document(early, f, unmoved, expected(f, unmoved))
    assert any("position" in err for err in errors)


def test_sla_never_repeats_the_margin() -> None:
    for seed in range(300):
        f = sample_facts(seed)
        weights, overtime = sla_numbers(f)
        values = {Decimal(w) for _, w in weights} | {Decimal(overtime)}
        assert f.margin_percent not in values
