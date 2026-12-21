"""Layer 1b: document layout. Owns the rendered section labels the golden line cites."""

import random
from dataclasses import dataclass
from typing import Literal

from .facts import ContractFacts

Numbering = Literal["clause", "article", "roman"]

# Body clauses in the order of a typical IFM agreement (spec 5). "definitions" is optional and always first.
BODY = (
    "tenure",
    "labour",
    "covenants",
    "consideration",
    "relationship",
    "indemnity",
    "confidentiality",
    "warranties",
    "ip",
    "non_solicitation",
    "misc",
    "termination",
    "disputes",
    "force_majeure",
    "sla",
)
FACT_CLAUSES = ("tenure", "consideration", "termination")
ANNEXURES = {
    "commercials": "Annexure I",
    "scope": "Annexure II",
    "sla_table": "Annexure III",
}
AMENDMENT_LABEL = "Amendment No. 1"


def roman(n: int) -> str:
    out = ""
    for value, numeral in (
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ):  # fmt: skip
        while n >= value:
            out += numeral
            n -= value
    return out


@dataclass(frozen=True)
class Skeleton:
    numbering: Numbering
    has_recitals: bool
    has_definitions: bool
    section_order: tuple[str, ...]
    stale_xref: tuple[str, int] | None  # (referring clause, wrong number it cites)
    # `xref`: payment days live in Definitions as "the Credit Period"; Consideration points there
    defines_credit_period: bool = False

    def number(self, clause: str) -> int:
        return self.section_order.index(clause) + 1

    def label(self, clause: str) -> str:
        """Top-level citation label as rendered (labelling rule 10)."""
        if clause in ANNEXURES:
            return ANNEXURES[clause]
        if clause == "amendment":
            return AMENDMENT_LABEL
        n = self.number(clause)
        match self.numbering:
            case "clause":
                return f"Clause {n}"
            case "article":
                return f"Article {n}"
            case "roman":
                return f"Article {roman(n)}"


def sample_skeleton(seed: int, facts: ContractFacts) -> Skeleton:
    rng = random.Random(f"skeleton-{seed}")
    t = set(facts.tags)
    baseline = "baseline" in t
    order: list[str] = list(BODY)
    if "position" in t:
        # push a fact clause to the middle of the body or to its end (spec: early/middle/late)
        moved = rng.choice(FACT_CLAUSES)
        order.remove(moved)
        if moved == "termination" or rng.random() < 0.5:
            order.insert(order.index("force_majeure") + 1, moved)
        else:
            order.insert(order.index("non_solicitation") + 1, moved)
    defined = "xref" in t or "defined_term" in t
    has_definitions = defined or (not baseline and rng.random() < 0.3)
    if has_definitions:
        order.insert(0, "definitions")
    stale: tuple[str, int] | None = None
    if "stale_xref" in t:
        right = order.index("termination") + 1
        wrong = rng.choice(
            [n for n in range(right + 1, len(order) + 1) if n != right] or [right - 1]
        )
        stale = ("tenure", wrong)
    return Skeleton(
        numbering="clause" if baseline else rng.choice(("clause", "article", "roman")),
        has_recitals=baseline or rng.random() < 0.8,
        has_definitions=has_definitions,
        section_order=tuple(order),
        stale_xref=stale,
        defines_credit_period=defined and facts.payment_days is not None,
    )


def check_skeleton(s: Skeleton, facts: ContractFacts) -> list[str]:
    errors: list[str] = []
    body = [c for c in s.section_order if c != "definitions"]
    if sorted(body) != sorted(BODY):
        errors.append("section_order is not a permutation of the body clauses")
    if s.has_definitions != (s.section_order[0] == "definitions"):
        errors.append("definitions flag disagrees with section_order")
    if "xref" in facts.tags and not s.has_definitions:
        errors.append("xref doc without definitions")
    labels = [s.label(c) for c in s.section_order]
    if len(set(labels)) != len(labels):
        errors.append("duplicate section labels")
    if s.stale_xref:
        _, wrong = s.stale_xref
        if wrong == s.number("termination") or not 1 <= wrong <= len(s.section_order):
            errors.append("stale xref points at termination or outside the document")
    if "stale_xref" in facts.tags and not s.stale_xref:
        errors.append("tag stale_xref not realised")
    return errors


TITLES = {
    "definitions": "DEFINITIONS",
    "tenure": "TENURE OF THE AGREEMENT",
    "labour": "COMPLIANCE WITH LABOUR LAWS",
    "covenants": "COVENANTS OF THE SERVICE PROVIDER",
    "consideration": "CONSIDERATION & PAYMENTS",
    "relationship": "RELATIONSHIP BETWEEN PARTIES",
    "indemnity": "INDEMNITY",
    "confidentiality": "CONFIDENTIALITY",
    "warranties": "WARRANTIES",
    "ip": "BRAND NAME & INTELLECTUAL PROPERTY RIGHTS",
    "non_solicitation": "NON-SOLICITATION",
    "misc": "MISCELLANEOUS",
    "termination": "TERMINATION",
    "disputes": "DISPUTE RESOLUTION",
    "force_majeure": "FORCE MAJEURE",
    "sla": "SLA",
}


def heading(s: Skeleton, clause: str) -> str:
    """Rendered heading. The clause scheme follows a typical IFM agreement ("1. TENURE ..."), cited "Clause 1"."""
    n, title = s.number(clause), TITLES[clause]
    match s.numbering:
        case "clause":
            return f"{n}. {title}"
        case "article":
            return f"ARTICLE {n} – {title}"
        case "roman":
            return f"ARTICLE {roman(n)} – {title}"
