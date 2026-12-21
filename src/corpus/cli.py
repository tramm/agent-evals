"""python -m corpus.cli {sample,bank,clause,case} [--seed 42] [--tags negation,table] [--conflict amendment]"""

import argparse
import json
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from typing import Any

from evals.cases import load_cases

from .bank import build_bank
from .clauses import realize
from .document import FACT_SPECS, Outcome, build_case
from .export import SYNTHETIC_DIR, read_manifest
from .facts import ConflictKind, ContractFacts
from .llm import CALLS
from .plan import PLAN, InvalidSample, Recipe, materialize
from .questions import build_questions, describe
from .skeleton import Skeleton
from .stats import stats
from .truth import expected
from .validate import check_document


def to_json(o: Any) -> str:
    if isinstance(o, date | Decimal):
        return str(o)
    raise TypeError(f"not serialisable: {type(o).__name__}")


def build(
    seed: int, tags: tuple[str, ...], conflict: ConflictKind | None
) -> tuple[ContractFacts, Skeleton]:
    try:
        return materialize(Recipe(seed, tags, conflict))
    except InvalidSample as e:
        raise SystemExit(f"invalid sample: {e}") from e


def check_all() -> int:
    """Re-sample each manifest entry, re-derive its golden line, re-validate its fixture."""
    cases = {c.id: c for c in load_cases(SYNTHETIC_DIR / "golden.jsonl")}
    failed = 0
    for entry in read_manifest():
        recipe = Recipe.from_manifest(entry)
        doc_id, tags = recipe.doc_id, recipe.tags
        facts, skeleton = materialize(recipe)
        case = cases[doc_id]
        errors = check_document(
            case.fixture.read_text(), facts, skeleton, case.expected
        )
        if "partial" not in case.tags and case.expected != expected(facts, skeleton):
            errors.append("golden line differs from expected(facts, skeleton)")
        status = "ok" if not errors else f"FAIL {errors}"
        print(f"{doc_id} [{skeleton.numbering}] {','.join(tags)}: {status}")
        failed += bool(errors)
    print(f"{len(cases) - failed}/{len(cases)} fixtures valid")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m corpus.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("bank", help="generate (or reload from cache) the boilerplate bank")
    sub.add_parser(
        "check", help="re-validate every fixture in the synthetic golden file"
    )
    b = sub.add_parser(
        "batch", help="build several documents: SEED:TAG,TAG[:CONFLICT] ..."
    )
    b.add_argument("docs", nargs="+")
    p = sub.add_parser("plan", help="build the PLAN documents that are not built yet")
    p.add_argument("--rebuild", action="store_true", help="rebuild every PLAN document")
    sub.add_parser(
        "stats", help="coverage per tag, allocation vs plan, corpus properties"
    )
    sub.add_parser(
        "questions", help="build and validate the cross-contract question set"
    )
    for name, help in (
        ("sample", "print sampled ContractFacts + Skeleton as JSON"),
        ("clause", "realize one fact clause with the LLM and print it"),
        ("case", "build a full document and write fixture + golden line"),
    ):
        p = sub.add_parser(name, help=help)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--tags", default="baseline", help="comma-separated tags")
        p.add_argument("--conflict", choices=["amendment", "precedence"])
        if name == "clause":
            p.add_argument("--clause", choices=sorted(FACT_SPECS), default="tenure")
    args = parser.parse_args()

    if args.command == "bank":
        bank = build_bank()
        print(
            f"bank: {sum(len(v) for v in bank.values())} variants, LLM calls: {CALLS.n}"
        )
        return
    if args.command == "check":
        raise SystemExit(check_all())
    if args.command == "batch":
        raise SystemExit(batch(args.docs))
    if args.command == "plan":
        raise SystemExit(build_plan(args.rebuild))
    if args.command == "questions":
        print(describe(build_questions()))
        return
    if args.command == "stats":
        print(stats())
        return
    tags = tuple(t.strip() for t in args.tags.split(",") if t.strip())
    facts, skeleton = build(args.seed, tags, args.conflict)

    if args.command == "sample":
        out = {"facts": asdict(facts), "skeleton": asdict(skeleton)}
        print(json.dumps(out, indent=2, default=to_json))
    elif args.command == "clause":
        spec = FACT_SPECS[args.clause](facts, skeleton)
        result = realize(spec, facts)
        print(f"# {facts.doc_id} {list(tags)} {spec.clause} attempts={result.attempts}")
        print(f"# required: {list(spec.required)} | style={spec.style}\n")
        print(result.text)
    else:
        report(build_case(facts, skeleton))
        print(f"LLM calls (uncached): {CALLS.n}")


def report(outcome: Outcome) -> None:
    if outcome.written:
        print(f"{outcome.doc_id}: written (round {outcome.rounds})")
    else:
        print(
            f"{outcome.doc_id}: QUARANTINED after {outcome.rounds} rounds: {outcome.issues}"
        )


def parse_doc(spec: str) -> tuple[int, tuple[str, ...], Any]:
    """'7:conflict,xref:amendment' -> (7, ('conflict', 'xref'), 'amendment')"""
    seed, _, rest = spec.partition(":")
    tags, _, conflict = rest.partition(":")
    return int(seed), tuple(t for t in tags.split(",") if t), conflict or None


def build_plan(rebuild: bool) -> int:
    """Build every PLAN document that has no golden line yet (or all of them)."""
    golden = SYNTHETIC_DIR / "golden.jsonl"
    built = {c.id for c in load_cases(golden)} if golden.is_file() else set[str]()
    todo = [r for r in PLAN if rebuild or r.doc_id not in built]
    outcomes = [build_case(*materialize(r)) for r in todo]
    return summarise(outcomes)


def batch(docs: list[str]) -> int:
    return summarise([build_case(*build(*parse_doc(d))) for d in docs])


def summarise(outcomes: list[Outcome]) -> int:
    for outcome in outcomes:
        report(outcome)
    quarantined = sum(not o.written for o in outcomes)
    print(
        f"{len(outcomes) - quarantined} written, {quarantined} quarantined, LLM calls {CALLS.n}"
    )
    return 1 if quarantined else 0


if __name__ == "__main__":
    main()
