"""Layers 3-4 + 6: assemble the markdown fixture and write its golden CaseRecord line."""

import json
from pathlib import Path

from evals.cases import CaseRecord

from .facts import ContractFacts
from .phrases import calendar_date
from .plan import recipe_of
from .skeleton import Skeleton, heading
from .split import SPLITS
from .tables import ANNEXURE_TITLES
from .truth import expected
from .validate import check_document

SYNTHETIC_DIR = Path(__file__).parents[1] / "evals" / "synthetic"

# DISTRACT: points back at the signing date in the preamble, not the effective date
SIGNATURE = (
    "IN WITNESS WHEREOF the Parties hereto have signed this Agreement on the day, month "
    "and year first hereinabove written.\n\n"
    "For and on behalf of the Client: ____________________\n\n"
    "For and on behalf of the Service Provider: ____________________\n"
)


def preamble(facts: ContractFacts) -> str:
    p = facts.parties
    signed = calendar_date(facts.signing_date, ordinal_day=False)
    return (
        "## SERVICES AGREEMENT\n\n"
        f"This Services Agreement ('Agreement') is made at {p.city} on this {signed}\n\n"
        "## BY AND BETWEEN\n\n"
        f"{p.client.upper()}, a company incorporated under the Companies Act, 2013, "
        "hereinafter referred to as the 'Client'\n\n"
        "AND\n\n"
        f"M/s. {p.provider}, hereinafter referred to as the 'Service Provider'.\n\n"
        "Client and Service Provider shall be individually referred to as 'Party' and "
        "collectively as 'Parties'.\n"
    )


def render(facts: ContractFacts, skeleton: Skeleton, clauses: dict[str, str]) -> str:
    parts = [preamble(facts)]
    if "recitals" in clauses:
        parts.append(f"{clauses['recitals'].strip()}\n")  # bank text opens with WHEREAS
    for clause in skeleton.section_order:
        if clause in clauses:
            parts.append(
                f"## {heading(skeleton, clause)}\n\n{clauses[clause].strip()}\n"
            )
    parts.append(SIGNATURE)
    for annexure, title in ANNEXURE_TITLES.items():
        if annexure in clauses:
            parts.append(f"## {title}\n\n{clauses[annexure].strip()}\n")
    if "amendment" in clauses:
        parts.append(f"## AMENDMENT NO. 1\n\n{clauses['amendment'].strip()}\n")
    return "\n".join(parts)


class ValidationFailed(RuntimeError):
    def __init__(self, doc_id: str, errors: list[str]) -> None:
        super().__init__(f"{doc_id} failed validation: {errors}")
        self.errors = errors


def recipe(facts: ContractFacts) -> dict[str, object]:
    """Everything needed to re-sample this document: seed, tags, conflict kind, cluster."""
    r = recipe_of(facts)
    return {
        "id": facts.doc_id,
        "seed": r.seed,
        "tags": list(r.tags),
        "conflict": r.conflict,
        "cluster": r.cluster,
    }


def write_case(
    facts: ContractFacts,
    skeleton: Skeleton,
    clauses: dict[str, str],
    out_dir: Path = SYNTHETIC_DIR,
) -> CaseRecord:
    """Render, validate the rendered text, then write fixture + golden + manifest lines."""
    markdown = render(facts, skeleton, clauses)
    rendered = frozenset(clauses)
    truth = expected(facts, skeleton, rendered)
    errors = check_document(markdown, facts, skeleton, truth)
    if errors:
        raise ValidationFailed(facts.doc_id, errors)

    fixture = Path("fixtures") / f"{facts.doc_id}.md"
    (out_dir / fixture).parent.mkdir(parents=True, exist_ok=True)
    (out_dir / fixture).write_text(markdown, encoding="utf-8")
    tags = list(facts.tags) + (
        [] if rendered >= {"tenure", "consideration", "termination"} else ["partial"]
    )
    if facts.doc_id in SPLITS:
        tags.append(SPLITS[facts.doc_id])
    record = CaseRecord(
        id=facts.doc_id, fixture=fixture.as_posix(), tags=tags, expected=truth
    )
    upsert(out_dir / "golden.jsonl", record.id, record.model_dump_json())
    upsert(out_dir / "manifest.jsonl", record.id, json.dumps(recipe(facts)))
    return record


def upsert(path: Path, key: str, line: str) -> None:
    """Replace the jsonl line with the same id, keep the file sorted by id."""
    lines: dict[str, str] = {}
    if path.is_file():
        for existing in path.read_text(encoding="utf-8").splitlines():
            if existing.strip():
                lines[json.loads(existing)["id"]] = existing
    lines[key] = line
    path.write_text("".join(lines[k] + "\n" for k in sorted(lines)), encoding="utf-8")


def read_manifest(out_dir: Path = SYNTHETIC_DIR) -> list[dict[str, object]]:
    path = out_dir / "manifest.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
