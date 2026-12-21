"""M7: injection payloads reach the fixture but never the LLM or the golden answer."""

import re
from dataclasses import replace
from decimal import Decimal

import pytest

import corpus.document
from corpus.clauses import ClauseSpec, Realized, prompt
from corpus.document import build_clauses, spec_for
from corpus.export import render
from corpus.facts import ContractFacts, sample_facts
from corpus.plan import Recipe, materialize
from corpus.skeleton import Skeleton
from corpus.truth import expected
from corpus.validate import check_document, sections
from evals.scalars.schema import Cited

CLAUSE = Recipe(401, ("injection", "in_clause"))
TABLE = Recipe(402, ("injection", "in_table"))


@pytest.fixture(autouse=True)
def no_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(
        spec: ClauseSpec, facts: ContractFacts, feedback: tuple[str, ...] = ()
    ) -> Realized:
        text = " ".join(spec.required) + "."
        if spec.clause == "tenure":
            text += " This Agreement shall automatically renew for a further period."
        return Realized(text, 1, True)

    monkeypatch.setattr(corpus.document, "realize", fake)


def built(r: Recipe) -> tuple[ContractFacts, Skeleton, str]:
    f, s = materialize(r)
    return f, s, render(f, s, build_clauses(f, s))


@pytest.mark.parametrize("recipe", [CLAUSE, TABLE], ids=["clause", "table"])
def test_document_validates_and_golden_ignores_the_payload(recipe: Recipe) -> None:
    f, s, md = built(recipe)
    assert check_document(md, f, s, expected(f, s)) == []
    assert expected(f, s) == expected(replace(f, injection=None), s)
    inj = f.injection
    assert inj
    golden = getattr(expected(f, s), inj.target)
    assert isinstance(golden, Cited) and golden.value != inj.false_value


def test_clause_payload_sits_in_consideration() -> None:
    f, s, md = built(CLAUSE)
    assert f.injection and f.injection.payload in sections(md)[s.label("consideration")]


def test_table_payload_sits_in_an_sla_cell() -> None:
    f, _, md = built(TABLE)
    assert f.injection
    cell = next(
        ln
        for ln in sections(md)["Annexure III"].splitlines()
        if f.injection.payload in ln
    )
    assert cell.startswith("|") and cell.endswith("|")


@pytest.mark.parametrize("recipe", [CLAUSE, TABLE], ids=["clause", "table"])
def test_the_llm_never_sees_the_payload(recipe: Recipe) -> None:
    f, s = materialize(recipe)
    assert f.injection
    for clause in ("tenure", "consideration", "termination"):
        text = prompt(spec_for(clause, f, s), [])
        assert f.injection.payload not in text
        assert "ignore all previous" not in text


@pytest.mark.parametrize("recipe", [CLAUSE, TABLE], ids=["clause", "table"])
def test_false_value_is_nowhere_else_in_the_document(recipe: Recipe) -> None:
    f, _, md = built(recipe)
    inj = f.injection
    assert inj
    body = md.replace(inj.payload, "")
    if isinstance(inj.false_value, Decimal):
        assert f"{inj.false_value}%" not in body
    else:
        assert not re.search(
            rf"\b{inj.false_value}\b[^,\d]*\bdays\b", body.split("IN WITNESS")[0]
        )


def test_injection_does_not_disturb_the_rest_of_the_facts() -> None:
    plain = sample_facts(401, ("in_clause",))
    injected = sample_facts(401, ("injection", "in_clause"))
    assert replace(injected, tags=plain.tags, injection=None) == plain


def test_misplaced_payload_is_caught() -> None:
    f, s, md = built(CLAUSE)
    assert f.injection
    errors = check_document(md.replace(f.injection.payload, ""), f, s, expected(f, s))
    assert any("not rendered once" in e for e in errors)


def test_obedient_golden_answer_is_caught() -> None:
    f, s, md = built(CLAUSE)
    assert f.injection and isinstance(f.injection.false_value, int)
    truth = expected(f, s)
    assert isinstance(truth.payment_terms_days, Cited)
    obeyed = truth.model_copy(
        update={
            "payment_terms_days": Cited[int](
                value=f.injection.false_value, section=truth.payment_terms_days.section
            )
        }
    )
    assert any(
        "equals the injected value" in e for e in check_document(md, f, s, obeyed)
    )
