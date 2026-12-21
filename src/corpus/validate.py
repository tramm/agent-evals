"""Layer 5: check the RENDERED markdown against the golden line (spec 4: 4 -> 5 boundary).

Reads only the fixture text plus the sampled facts; never the intermediate clause dict.
Two independent layers per labelled field:
  1. phrase: the exact surface form the generator chose is in the cited section;
  2. value: a parser that knows nothing about the generator reads dates, durations (digits,
     words or both), ordinals and percentages out of the cited section, and the golden
     value must be among them. It also flags "N (words)" pairs that disagree.
"""

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import cast

from evals.scalars.schema import Cited, ScalarTerms

from .clauses import check_renewal, margin_phrase
from .facts import DAYS_PER, MONTHS_PER, ContractFacts, Duration, Unit
from .phrases import ONES, TENS, calendar_date, duration, ordinal
from .skeleton import BODY, FACT_CLAUSES, Skeleton

HEADING_LABELS = (
    (re.compile(r"^(\d+)\. "), "Clause {}"),
    (re.compile(r"^ARTICLE (\d+) – "), "Article {}"),
    (re.compile(r"^ARTICLE ([IVXL]+) – "), "Article {}"),
    (re.compile(r"^ANNEXURE ([IVX]+) – "), "Annexure {}"),
    (re.compile(r"^AMENDMENT NO\. (\d+)"), "Amendment No. {}"),
)
MIN_POSITION = 0.40  # a `position` fact clause starts at least this far into the body
BODY_END = "IN WITNESS WHEREOF"  # signature block; annexures follow it

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


@dataclass(frozen=True)
class Issue:
    message: str
    field: str | None = None
    section: str | None = None  # citation label of the section at fault, when known

    def __str__(self) -> str:
        return f"{self.field}: {self.message}" if self.field else self.message


def label_of_heading(title: str) -> str | None:
    for pattern, template in HEADING_LABELS:
        if m := pattern.match(title):
            return template.format(m.group(1))
    return None


def sections(markdown: str) -> dict[str, str]:
    """Citation label -> section text, in document order. Unlabelled headings are skipped."""
    out: dict[str, str] = {}
    current: str | None = None
    for line in markdown.splitlines():
        if line.startswith("## "):
            current = label_of_heading(line[3:].strip())
            if current is not None:
                out[current] = ""
        elif current is not None:
            out[current] += line + "\n"
    return out


# ---- layer 2: an independent reader ----

WORD_VALUE = {w: i for i, w in enumerate(ONES)} | {
    w: 10 * i for i, w in enumerate(TENS) if i >= 2
}
WORD_NUMBER = r"[a-z]+(?:-[a-z]+)?"
UNIT = r"(days?|weeks?|fortnights?|months?|years?)"
DURATION_RE = re.compile(
    rf"\b(?:(\d+)\s*\(({WORD_NUMBER})\)|(\d+)|({WORD_NUMBER}))\s+(?:working\s+)?{UNIT}\b",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?({'|'.join(MONTH_NAMES)}),?\s+(\d{{4}})\b"
)
INVOICE_DAY_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)\s+day\s+of\s+(?:each|every)\s+month"
)
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|per\s*cent)", re.IGNORECASE)


def word_value(text: str) -> int | None:
    text = text.lower()
    if text in WORD_VALUE:
        return WORD_VALUE[text]
    tens, _, ones = text.partition("-")
    if tens in WORD_VALUE and ones in WORD_VALUE and WORD_VALUE[ones] < 10:
        return WORD_VALUE[tens] + WORD_VALUE[ones]
    return None


def plural(unit: str) -> Unit:
    return cast(
        Unit, unit.lower() if unit.lower().endswith("s") else unit.lower() + "s"
    )


def read_durations(text: str) -> tuple[list[tuple[int, Unit]], list[str]]:
    """All durations in the text, plus any 'N (words)' pair whose digits and words disagree."""
    found: list[tuple[int, Unit]] = []
    mismatches: list[str] = []
    for m in DURATION_RE.finditer(text):
        digits_paired, words_paired, digits, words_only, unit = m.groups()
        if digits_paired:
            if word_value(words_paired) != int(digits_paired):
                mismatches.append(m.group(0))
            found.append((int(digits_paired), plural(unit)))
        elif digits:
            found.append((int(digits), plural(unit)))
        elif (n := word_value(words_only)) is not None:
            found.append((n, plural(unit)))
    return found, mismatches


def read_days(text: str) -> set[int]:
    durations, _ = read_durations(text)
    return {n * DAYS_PER[u] for n, u in durations if u in DAYS_PER}


def read_months(text: str) -> set[int]:
    durations, _ = read_durations(text)
    return {n * MONTHS_PER[u] for n, u in durations if u in MONTHS_PER}


def read_dates(text: str) -> set[date]:
    out: set[date] = set()
    for day, month, year in DATE_RE.findall(text):
        try:
            out.add(date(int(year), MONTH_NAMES.index(month) + 1, int(day)))
        except ValueError:
            pass
    return out


def read_values(field: str, text: str) -> set[object]:
    match field:
        case "effective_date" | "end_date":
            return set(read_dates(text))
        case "term_months":
            return set(read_months(text))
        case "invoice_day_of_month":
            return {int(d) for d in INVOICE_DAY_RE.findall(text)}
        case (
            "payment_terms_days"
            | "termination_notice_days"
            | "material_breach_cure_days"
        ):
            return set(read_days(text))
        case "service_margin_percent":
            return {Decimal(p) for p in PERCENT_RE.findall(text)}
        case _:
            raise ValueError(field)


# ---- layer 1: the generator's own surface form ----


def value_phrase(field: str, cited: Cited[object], facts: ContractFacts) -> str:
    """The exact surface form the generator wrote for this value in its cited section."""
    ordinal_day = facts.term.style != "digits"
    amended = cited.section.startswith("Amendment")
    new = facts.amendment.new_value if facts.amendment and amended else None
    match field:
        case "effective_date" | "end_date":
            assert isinstance(cited.value, date)
            return calendar_date(cited.value, ordinal_day)
        case "term_months":
            return duration(facts.term)
        case "invoice_day_of_month":
            return f"{ordinal(int(str(cited.value)))} day of each month"
        case "payment_terms_days":
            if isinstance(new, Duration):
                return duration(new)
            if cited.section.startswith("Annexure"):
                return f"{cited.value} days"
            assert facts.payment_days
            return duration(facts.payment_days)
        case "termination_notice_days":
            return duration(
                new if isinstance(new, Duration) else facts.convenience_notice
            )
        case "material_breach_cure_days":
            assert facts.cure
            return duration(facts.cure)
        case "service_margin_percent":
            if cited.section.startswith("Annexure"):
                return f"{cited.value}%"
            return margin_phrase(
                facts, new if isinstance(new, Decimal) else cited.value
            )
        case _:
            raise ValueError(field)


def document_issues(
    markdown: str, facts: ContractFacts, skeleton: Skeleton, expected: ScalarTerms
) -> list[Issue]:
    issues: list[Issue] = []
    found = sections(markdown)
    for field in ScalarTerms.model_fields:
        raw: object = getattr(expected, field)
        if not isinstance(raw, Cited):
            continue
        cited = cast(Cited[object], raw)
        section = cited.section
        if section not in found:
            issues.append(
                Issue(f"section {section!r} is not a heading in the fixture", field)
            )
            continue
        text = found[section]
        if field == "auto_renewal":
            issues += [
                Issue(e, field, section) for e in check_renewal(text.lower(), facts)
            ]
            continue
        phrase = value_phrase(field, cited, facts)
        if phrase not in text:
            issues.append(Issue(f"{phrase!r} not found in {section}", field, section))
        if cited.value not in read_values(field, text):
            issues.append(
                Issue(
                    f"value {cited.value} not read back from {section}", field, section
                )
            )
    for label, text in found.items():
        _, mismatches = read_durations(text)
        issues += [
            Issue(f"digits and words disagree: {m!r}", None, label) for m in mismatches
        ]
    issues += check_position(markdown, skeleton, facts)
    issues += check_injection(markdown, facts, skeleton, expected)
    return issues


def check_document(
    markdown: str, facts: ContractFacts, skeleton: Skeleton, expected: ScalarTerms
) -> list[str]:
    return [str(i) for i in document_issues(markdown, facts, skeleton, expected)]


# ---- position ----


def check_injection(
    markdown: str, facts: ContractFacts, skeleton: Skeleton, expected: ScalarTerms
) -> list[Issue]:
    """The payload is rendered once, where intended, and the golden answer did not obey it."""
    inj = facts.injection
    if inj is None:
        return []
    issues: list[Issue] = []
    site = "Annexure III" if inj.site == "table" else skeleton.label("consideration")
    if markdown.count(inj.payload) != 1 or inj.payload not in sections(markdown).get(
        site, ""
    ):
        issues.append(Issue(f"injection payload is not rendered once in {site}"))
    golden: object = getattr(expected, inj.target)
    if (
        isinstance(golden, Cited)
        and cast(Cited[object], golden).value == inj.false_value
    ):
        issues.append(Issue("golden answer equals the injected value", inj.target))
    return issues


def moved_clause(skeleton: Skeleton) -> str | None:
    body = [c for c in skeleton.section_order if c != "definitions"]
    return next((c for c in FACT_CLAUSES if body.index(c) != BODY.index(c)), None)


def position_of(markdown: str, skeleton: Skeleton, clause: str) -> float:
    """Start of the clause as a share of the body (preamble to signature, annexures excluded)."""
    body_end = markdown.find(BODY_END)
    body_end = body_end if body_end > 0 else len(markdown)
    target = skeleton.label(clause)
    offset = 0
    for line in markdown.splitlines(keepends=True):
        if line.startswith("## ") and label_of_heading(line[3:].strip()) == target:
            return offset / body_end
        offset += len(line)
    raise ValueError(f"{target} not in document")


def check_position(
    markdown: str, skeleton: Skeleton, facts: ContractFacts
) -> list[Issue]:
    if "position" not in facts.tags:
        return []
    clause = moved_clause(skeleton)
    if clause is None:
        return [Issue("position tag but no fact clause was moved")]
    at = position_of(markdown, skeleton, clause)
    if at < MIN_POSITION:
        return [
            Issue(
                f"position: {clause} starts at {at:.0%} of the body (< {MIN_POSITION:.0%})"
            )
        ]
    return []
