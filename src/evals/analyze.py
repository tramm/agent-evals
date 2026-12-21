"""Readable analysis of a run: by field, tag, split and case, plus every failure."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from .cases import Case
from .costs import cost_lines
from .scalars.schema import Cited, NotStated, ScalarTerms, Verdict
from .scalars.score import score

if TYPE_CHECKING:
    from .run import Report, RunRecord


ALL_FIELDS = tuple(ScalarTerms.model_fields)
SPLITS = ("dev", "test")
# The fields each trap is aimed at; tags not listed here are measured on all nine.
TAG_FIELDS: dict[str, tuple[str, ...]] = {
    "negation": ("auto_renewal",),
    "implied_negation": ("auto_renewal",),
    "modality": ("auto_renewal", "payment_terms_days"),
    "notice_vs_cure": ("material_breach_cure_days",),
    "unit": ("term_months", "termination_notice_days"),
    "table": ("service_margin_percent",),
    "xref": ("payment_terms_days",),
    "derived": ("effective_date", "end_date"),
    "in_clause": ("payment_terms_days",),
    "in_table": ("service_margin_percent",),
}
INTERNAL_TAGS = {"dev", "test", "real", "partial", "injection"}


@dataclass(frozen=True)
class Outcome:
    case: Case
    trial: int
    field: str
    verdict: Verdict
    expected: Any
    actual: Any


def outcomes(cases: list[Case], records: "list[RunRecord]") -> list[Outcome]:
    by_id = {c.id: c for c in cases}
    out: list[Outcome] = []
    for r in records:
        if r.output is None:
            continue
        case = by_id[r.case_id]
        for field, o in score(case.expected, r.output).items():
            out.append(Outcome(case, r.trial, field, o.verdict, o.expected, o.actual))
    return out


def strict(rows: list[Outcome]) -> float:
    return sum(o.verdict == Verdict.Correct for o in rows) / len(rows) if rows else 0.0


def value_only(rows: list[Outcome]) -> float:
    """Right value, whatever the citation."""
    good = (Verdict.Correct, Verdict.WrongCitation)
    return sum(o.verdict in good for o in rows) / len(rows) if rows else 0.0


def show(value: Any) -> str:
    if isinstance(value, NotStated):
        return "not_stated"
    if isinstance(value, Cited):
        cited = cast(Cited[Any], value)
        return f"{cited.value} @ {cited.section!r}"
    return str(value)


def overridden(expected: Any) -> bool:
    """Golden value comes from an annexure or an amendment, not the clause body."""
    if not isinstance(expected, Cited):
        return False
    return not cast(Cited[Any], expected).section.startswith(("Clause", "Article"))


def targeted(rows: list[Outcome], tag: str) -> list[Outcome]:
    """A tag's rows, narrowed to the fields it attacks."""
    tagged = [o for o in rows if tag in o.case.tags]
    if tag == "absence":
        return [o for o in tagged if isinstance(o.expected, NotStated)]
    if tag == "conflict":
        return [o for o in tagged if overridden(o.expected)]
    if tag in TAG_FIELDS:
        return [o for o in tagged if o.field in TAG_FIELDS[tag]]
    return tagged


def unstable(rows: list[Outcome]) -> list[str]:
    """case/field pairs whose answer changed between trials."""
    answers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for o in rows:
        answers[(o.case.id, o.field)].add(show(o.actual))
    return [f"{c} {f}" for (c, f), seen in sorted(answers.items()) if len(seen) > 1]


def format_report(
    cases: list[Case], records: "list[RunRecord]", summary: "Report"
) -> str:
    rows = outcomes(cases, records)
    lines = [
        (
            f"system {summary.system_id}: {summary.cases} cases, "
            f"{summary.trials} trials, {summary.records} records, "
            f"{summary.incomplete} incomplete"
        ),
        f"accuracy, strict (value and citation): {summary.accuracy:.3f}",
        (
            f"accuracy, strict, all runs:            {summary.accuracy_all_runs:.3f}"
            "  (an incomplete run counts as wrong)"
        ),
        f"accuracy, value only:                  {value_only(rows):.3f}",
    ]
    lines.append(
        "\nby field                     strict  value   "
        + " ".join(v.value[:6] for v in Verdict)
    )
    for field in ALL_FIELDS:
        sub = [o for o in rows if o.field == field]
        counts = Counter(o.verdict for o in sub)
        cells = " ".join(f"{counts[v]:>6}" for v in Verdict)
        lines.append(
            f"  {field:<26} {strict(sub):>5.3f}  {value_only(sub):>5.3f}  {cells}"
        )

    tags = sorted({t for c in cases for t in c.tags} - INTERNAL_TAGS)
    if tags:
        lines.append("\nby tag, on the fields it targets      strict  value   scored")
        for tag in tags:
            sub = targeted(rows, tag)
            lines.append(
                f"  {tag:<35} {strict(sub):>5.3f}  {value_only(sub):>5.3f}  {len(sub):>5}"
            )
    present = [s for s in SPLITS if any(s in c.tags for c in cases)]
    if present:
        lines.append("\nby split                              strict  value   scored")
        for split in present:
            sub = [o for o in rows if split in o.case.tags]
            lines.append(
                f"  {split:<35} {strict(sub):>5.3f}  {value_only(sub):>5.3f}  {len(sub):>5}"
            )

    lines.append("\nby case                               strict  value   tags")
    for case in cases:
        sub = [o for o in rows if o.case.id == case.id]
        label = ",".join(t for t in case.tags if t not in ("dev", "test"))
        lines.append(
            f"  {case.id:<35} {strict(sub):>5.3f}  {value_only(sub):>5.3f}  {label}"
        )

    changed = unstable(rows)
    lines.append(f"\nanswers that changed between trials: {len(changed)}")
    lines += [f"  {item}" for item in changed]
    done = {r.case_id for r in records if r.output is None}
    if done:
        lines.append(f"\nincomplete runs: {sorted(done)}")
        for record in records:
            if record.output is None and record.failure:
                lines.append(f"  {record.case_id} t{record.trial}: {record.failure}")
    failures = [o for o in rows if o.verdict != Verdict.Correct]
    lines.append(f"\nfailures: {len(failures)}")
    for o in failures:
        lines.append(
            f"  {o.case.id} t{o.trial} {o.field} [{o.verdict.value}] "
            f"expected {show(o.expected)} | actual {show(o.actual)}"
        )
    lines += cost_lines(records)
    return "\n".join(lines)
