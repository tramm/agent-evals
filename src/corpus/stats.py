"""cli stats: coverage per tag, allocation vs plan, citations, corpus properties (spec 2)."""

from collections import Counter
from pathlib import Path

from evals.cases import Case, load_cases
from evals.scalars.schema import Cited, ScalarTerms

from .bank import load_bank
from .export import SYNTHETIC_DIR, read_manifest
from .facts import TAGS
from .plan import ALLOCATION, PLAN, ROLE_TAGS, Recipe, allocation_row, materialize
from .skeleton import Skeleton

DEFINITION_DEPENDENCY_TARGET = 8  # spec 2.3


def citation_kind(section: str, skeleton: Skeleton) -> str:
    if section.startswith("Annexure"):
        return "annexure"
    if section.startswith("Amendment"):
        return "amendment"
    if skeleton.has_definitions and section == skeleton.label("definitions"):
        return "definitions"
    return "clause"


def stats(out_dir: Path = SYNTHETIC_DIR) -> str:
    cases: dict[str, Case] = {c.id: c for c in load_cases(out_dir / "golden.jsonl")}
    recipes = {r.doc_id: r for r in map(Recipe.from_manifest, read_manifest(out_dir))}
    skeletons = {
        doc_id: materialize(r)[1] for doc_id, r in recipes.items() if doc_id in cases
    }
    lines: list[str] = [f"documents: {len(cases)} (plan: {len(PLAN)})"]

    # tags
    tag_counts = Counter(t for c in cases.values() for t in c.tags)
    lines.append("\ncoverage per tag (documents carrying it):")
    for tag in sorted(TAGS, key=lambda t: (-tag_counts[t], t)):
        lines.append(f"  {tag:<17} {tag_counts[tag]:>3}")

    # allocation
    rows = Counter(allocation_row(c.tags) for c in cases.values())
    lines.append("\nallocation (spec 2.4)   built / target")
    for row, target in ALLOCATION.items():
        mark = "ok" if rows[row] >= target else "MISSING"
        lines.append(f"  {row:<10} {rows[row]:>3} / {target:<3} {mark}")
    if rows["other"]:
        lines.append(f"  other      {rows['other']:>3}   (not in the allocation)")
    missing = [r.doc_id for r in PLAN if r.doc_id not in cases]
    lines.append(f"  planned but not built: {', '.join(missing) or 'none'}")

    # layout and labels
    numbering = Counter(s.numbering for s in skeletons.values())
    lines.append(f"\nnumbering: {dict(sorted(numbering.items()))}")
    lines.append(
        "\nper field: cited in clause / definitions / annexure / amendment, not stated"
    )
    for field in ScalarTerms.model_fields:
        kinds: Counter[str] = Counter()
        for doc_id, case in cases.items():
            value = getattr(case.expected, field)
            if isinstance(value, Cited) and doc_id in skeletons:
                kinds[citation_kind(value.section, skeletons[doc_id])] += 1
            elif not isinstance(value, Cited):
                kinds["not_stated"] += 1
        lines.append(
            f"  {field:<26} {kinds['clause']:>3} {kinds['definitions']:>3} "
            f"{kinds['annexure']:>3} {kinds['amendment']:>3}   {kinds['not_stated']:>3}"
        )

    # corpus properties (spec 2.3)
    dependent = sum(s.defines_credit_period for s in skeletons.values())
    clusters = {r.cluster for r in recipes.values() if r.cluster is not None}
    bank = load_bank()
    lines.append("\ncorpus properties (spec 2.3):")
    lines.append("  near-miss termination pairs: every document, by construction")
    lines.append(
        f"  boilerplate collapse: {len(bank)} clauses x {len(next(iter(bank.values())))} variants"
    )
    mark = "ok" if dependent >= DEFINITION_DEPENDENCY_TARGET else "BELOW TARGET"
    lines.append(
        f"  definition dependency: {dependent} / {DEFINITION_DEPENDENCY_TARGET} documents {mark}"
    )
    lines.append(f"  cross-document clusters: {len(clusters)}")
    lines.append("  negative retrieval questions: Q&A tier (not built here)")

    lines.append("\nsplits: tag dev / test (tags on a single document sit on one side)")
    lines.append(f"  documents         {tag_counts['dev']:>3} / {tag_counts['test']}")
    for tag in sorted(TAGS - ROLE_TAGS):
        dev = sum(tag in c.tags and "dev" in c.tags for c in cases.values())
        test = sum(tag in c.tags and "test" in c.tags for c in cases.values())
        lines.append(f"  {tag:<17} {dev:>3} / {test}")

    quarantined = sorted(p.stem for p in (out_dir / "quarantine").glob("*.json"))
    lines.append(f"\nquarantined: {', '.join(quarantined) or 'none'}")
    return "\n".join(lines)
