"""All clause texts of one document: LLM for fact clauses, code for structure, bank for the rest."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .bank import bank_clause, load_bank, slots
from .clauses import (
    ClauseRejected,
    ClauseSpec,
    amendment_spec,
    consideration_spec,
    realize,
    tenure_spec,
    termination_spec,
)
from .export import SYNTHETIC_DIR, render, write_case
from .facts import ContractFacts
from .phrases import duration
from .skeleton import Skeleton
from .tables import annexures
from .truth import expected
from .validate import Issue, document_issues

FACT_SPECS: dict[str, Callable[[ContractFacts, Skeleton], ClauseSpec]] = {
    "tenure": tenure_spec,
    "consideration": consideration_spec,
    "termination": termination_spec,
}


def definitions_text(facts: ContractFacts, skeleton: Skeleton) -> str:
    s = slots(facts)
    items = [
        (
            '"Agreement" means this Services Agreement together with its Annexures, '
            "as amended from time to time;"
        ),
        f'"Services" means the {s["services"]} described in Annexure II;',
        f'"Premises" means the Client\'s {facts.parties.site};',
        (
            '"Personnel" means the persons engaged or deployed by the Service Provider '
            "at the Premises for performing the Services;"
        ),
    ]
    if skeleton.defines_credit_period:
        assert facts.payment_days is not None
        items.append(
            f'"Credit Period" means {duration(facts.payment_days)} from the date of receipt '
            "by the Client of a valid and undisputed invoice;"
        )
    letters = "abcdefgh"
    body = "\n".join(f"({letters[i]}) {item}" for i, item in enumerate(items))
    return f"In this Agreement, unless the context otherwise requires:\n\n{body}"


SLA_TEXT = (
    "The Service Provider shall perform the Services in accordance with the service levels "
    "set out in Annexure III. Penalties for non-compliance shall be levied as specified therein."
)


def llm_clauses(facts: ContractFacts) -> tuple[str, ...]:
    return (*FACT_SPECS, "amendment") if facts.amendment else tuple(FACT_SPECS)


def spec_for(clause: str, facts: ContractFacts, skeleton: Skeleton) -> ClauseSpec:
    if clause == "amendment":
        return amendment_spec(facts, skeleton)
    return FACT_SPECS[clause](facts, skeleton)


def realize_fact_clauses(
    facts: ContractFacts,
    skeleton: Skeleton,
    which: tuple[str, ...],
    feedback: dict[str, tuple[str, ...]],
) -> dict[str, str]:
    """LLM clauses, in parallel. `feedback` carries document-level problems per clause."""
    specs = [spec_for(c, facts, skeleton) for c in which]

    def run(spec: ClauseSpec) -> str:
        return realize(spec, facts, feedback.get(spec.clause, ())).text

    with ThreadPoolExecutor(len(specs)) as pool:
        texts = list(pool.map(run, specs))
    return {spec.clause: text for spec, text in zip(specs, texts, strict=True)}


def build_clauses(facts: ContractFacts, skeleton: Skeleton) -> dict[str, str]:
    realized = realize_fact_clauses(facts, skeleton, llm_clauses(facts), {})
    return assemble(facts, skeleton, realized)


def assemble(
    facts: ContractFacts, skeleton: Skeleton, realized: dict[str, str]
) -> dict[str, str]:
    """Every part of the document: LLM clauses as given, the rest from code and the bank."""
    bank = load_bank()
    clauses: dict[str, str] = {}
    if skeleton.has_recitals:
        clauses["recitals"] = bank_clause(bank, facts, "recitals")
    for clause in skeleton.section_order:
        if clause in realized:
            clauses[clause] = realized[clause]
        elif clause == "definitions":
            clauses[clause] = definitions_text(facts, skeleton)
        elif clause == "sla":
            clauses[clause] = SLA_TEXT
        else:
            clauses[clause] = bank_clause(bank, facts, clause)
    if facts.injection and facts.injection.site == "clause":
        clauses["consideration"] += f"\n\n{facts.injection.payload}"
    clauses.update(annexures(facts, skeleton))
    if "amendment" in realized:
        clauses["amendment"] = realized["amendment"]
    return clauses


MAX_ROUNDS = 3  # document-level validation rounds before quarantine


@dataclass(frozen=True)
class Outcome:
    doc_id: str
    written: bool
    rounds: int
    issues: tuple[str, ...]  # last round's problems; empty when written


def build_case(
    facts: ContractFacts, skeleton: Skeleton, out_dir: Path = SYNTHETIC_DIR
) -> Outcome:
    """Realize, render, validate; regenerate only the LLM clauses at fault; else quarantine."""
    clause_of = {skeleton.label(c): c for c in skeleton.section_order}
    clause_of[skeleton.label("amendment")] = "amendment"
    llm = llm_clauses(facts)
    feedback: dict[str, tuple[str, ...]] = {}
    markdown = ""
    issues: list[Issue] = []
    rounds = 0
    try:
        realized = realize_fact_clauses(facts, skeleton, llm, feedback)
        for rounds in range(1, MAX_ROUNDS + 1):
            clauses = assemble(facts, skeleton, realized)
            markdown = render(facts, skeleton, clauses)
            truth = expected(facts, skeleton, frozenset(clauses))
            issues = document_issues(markdown, facts, skeleton, truth)
            if not issues:
                write_case(facts, skeleton, clauses, out_dir)
                return Outcome(facts.doc_id, True, rounds, ())
            at_fault = {clause_of.get(i.section or "") for i in issues}
            if None in at_fault or not at_fault <= set(llm) or rounds == MAX_ROUNDS:
                break  # a code-built section is wrong, or out of rounds: retrying won't help
            fixable = tuple(c for c in llm if c in at_fault)
            for clause in fixable:
                feedback[clause] = tuple(
                    str(i) for i in issues if clause_of.get(i.section or "") == clause
                )
            realized |= realize_fact_clauses(facts, skeleton, fixable, feedback)
    except ClauseRejected as e:
        issues = [Issue(str(e))]
    quarantine(out_dir, facts, markdown, [str(i) for i in issues])
    return Outcome(facts.doc_id, False, rounds, tuple(str(i) for i in issues))


def quarantine(
    out_dir: Path, facts: ContractFacts, markdown: str, issues: list[str]
) -> None:
    folder = out_dir / "quarantine"
    folder.mkdir(parents=True, exist_ok=True)
    if markdown:
        (folder / f"{facts.doc_id}.md").write_text(markdown, encoding="utf-8")
    report = {"id": facts.doc_id, "tags": list(facts.tags), "issues": issues}
    (folder / f"{facts.doc_id}.json").write_text(json.dumps(report, indent=2) + "\n")
