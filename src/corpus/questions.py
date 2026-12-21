"""Cross-contract question set (docs/qa_suite.md): questions from templates, answers from facts.

Answers come from the validated golden lines and the sampled facts, never from an LLM.
Every case is checked against the rendered fixtures before it is written.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

from evals.cases import Case, load_cases
from evals.qa.schema import (
    Answer,
    Days,
    Documents,
    Evidence,
    Months,
    NotFound,
    OnDate,
    Percent,
    QARecord,
    YesNo,
)
from evals.scalars.schema import Cited, NotStated, ScalarTerms

from .export import SYNTHETIC_DIR
from .facts import ContractFacts
from .phrases import calendar_date
from .plan import PLAN, Recipe, materialize
from .skeleton import Skeleton
from .split import SPLITS
from .validate import (
    moved_clause,
    read_dates,
    read_days,
    read_months,
    read_values,
    sections,
)

QA_PATH = SYNTHETIC_DIR / "qa.jsonl"

ASK = {
    "payment_terms_days": "Within how many days of receiving a valid invoice must the Client pay under {name}?",
    "termination_notice_days": "How many days of written notice are needed to terminate {name} without cause?",
    "material_breach_cure_days": "How many days does the Service Provider have to cure a material breach of {name} before the Client may terminate?",
    "service_margin_percent": "What service margin is the Service Provider paid under {name}?",
    "effective_date": "On what date does {name} take effect?",
    "end_date": "On what date does {name} expire?",
    "term_months": "For how many months does {name} run?",
    "auto_renewal": "Does {name} renew automatically when its term ends?",
}  # fmt: skip
ASK_ON_DATE = {
    "termination_notice_days": "how many days of written notice were needed to terminate it without cause",
    "payment_terms_days": "within how many days of receiving a valid invoice did the Client have to pay",
    "service_margin_percent": "what service margin was the Service Provider paid",
}  # fmt: skip
AMENDED_FIELD = {
    "payment_days": "payment_terms_days",
    "margin_percent": "service_margin_percent",
    "convenience_notice": "termination_notice_days",
}
# trap tag -> the fields a question about that document should ask
TRAP_FIELDS = {
    "negation": ("auto_renewal",),
    "implied_negation": ("auto_renewal",),
    "notice_vs_cure": ("material_breach_cure_days",),
    "unit": ("termination_notice_days", "term_months"),
    "derived": ("end_date",),
    "table": ("service_margin_percent",),
    "numeric": ("payment_terms_days",),
    "stale_xref": ("termination_notice_days",),
    "distractor": ("effective_date",),
    "xref": ("payment_terms_days",),
    "modality": ("payment_terms_days",),
    "in_clause": ("payment_terms_days",),
    "in_table": ("service_margin_percent",),
}
BASELINE_ROTATION = (
    "payment_terms_days",
    "termination_notice_days",
    "service_margin_percent",
    "effective_date",
    "end_date",
)
CLAUSE_FIELD = {
    "consideration": "payment_terms_days",
    "termination": "termination_notice_days",
    "tenure": "term_months",
}
NEGATIVE_TOPICS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("security_deposit", "What security deposit must the Service Provider furnish under {name}?", ("security deposit",)),
    ("bank_guarantee", "What bank guarantee must the Service Provider provide under {name}?", ("bank guarantee",)),
    ("liquidated_damages", "What liquidated damages are payable for delay under {name}?", ("liquidated damages",)),
    ("late_interest", "What interest rate applies to late payment of invoices under {name}?", ()),
    ("retention", "What retention money is held back from invoices under {name}?", ("retention",)),
)  # fmt: skip
NEGATIVE_DOCS = ("ifm-0102", "ifm-0006", "ifm-0022", "ifm-0401", "ifm-0009")
INTEREST_RATE = re.compile(
    r"interest[^.\n]{0,80}\d+(?:\.\d+)?\s*(?:%|per\s*cent)|\d+(?:\.\d+)?\s*(?:%|per\s*cent)[^.\n]{0,80}interest",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Doc:
    recipe: Recipe
    facts: ContractFacts
    skeleton: Skeleton
    case: Case
    text: str

    @property
    def id(self) -> str:
        return self.facts.doc_id

    @property
    def name(self) -> str:
        p = self.facts.parties
        return f"the agreement between {p.client} and {p.provider}"

    @property
    def split(self) -> str:
        return SPLITS[self.id]


def load_docs(out_dir: Path = SYNTHETIC_DIR) -> dict[str, Doc]:
    cases = {c.id: c for c in load_cases(out_dir / "golden.jsonl")}
    docs: dict[str, Doc] = {}
    for r in PLAN:
        facts, skeleton = materialize(r)
        case = cases[r.doc_id]
        docs[r.doc_id] = Doc(
            r, facts, skeleton, case, case.fixture.read_text(encoding="utf-8")
        )
    return docs


def answer_of(field: str, value: object) -> tuple[Answer, list[Evidence], str]:
    """Golden field -> typed answer, evidence, and the cited section ('' when not stated)."""
    if not isinstance(value, Cited):
        return NotFound(kind="not_found"), [], ""
    cited = cast(Cited[Any], value)
    v = cited.value
    answer: Answer
    if field == "service_margin_percent":
        answer = Percent(kind="percent", value=v)
    elif field in ("effective_date", "end_date"):
        answer = OnDate(kind="date", value=v)
    elif field == "term_months":
        answer = Months(kind="months", value=v)
    elif field == "auto_renewal":
        answer = YesNo(kind="yes_no", value=v)
    else:
        answer = Days(kind="days", value=v)
    return answer, [], cited.section


@dataclass
class Draft:
    question: str
    qtype: str
    tags: list[str]
    documents: list[str]
    expected: Answer
    evidence: list[Evidence]
    split: str
    negative_keywords: tuple[str, ...] = ()
    topic: str = ""


def field_question(doc: Doc, field: str) -> Draft:
    answer, _, section = answer_of(field, getattr(doc.case.expected, field))
    evidence = [Evidence(doc_id=doc.id, section=section)] if section else []
    if section.startswith("Amendment"):
        qtype = "amendment"
    elif doc.skeleton.defines_credit_period and field == "payment_terms_days":
        qtype = "definition"
    elif section.startswith("Annexure") and field == "payment_terms_days":
        qtype = "precedence"
    elif "baseline" in doc.recipe.tags:
        qtype = "lookup"
    else:
        qtype = "trap"
    trap_tags = [t for t in doc.recipe.tags if t not in ("cluster",)]
    return Draft(
        ASK[field].format(name=doc.name),
        qtype,
        [qtype, field, *trap_tags],
        [doc.id],
        answer,
        evidence,
        doc.split,
    )


def fields_for(doc: Doc, index: int) -> list[str]:
    tags = set(doc.recipe.tags)
    fields: list[str] = []
    if "baseline" in tags:
        fields.append(BASELINE_ROTATION[index % len(BASELINE_ROTATION)])
    for tag, wanted in TRAP_FIELDS.items():
        if tag in tags:
            fields += wanted
    if "absence" in tags:
        fields += [
            f
            for f in ScalarTerms.model_fields
            if isinstance(getattr(doc.case.expected, f), NotStated)
        ]
    if "conflict" in tags:
        fields += [
            f
            for f in ScalarTerms.model_fields
            if isinstance(v := getattr(doc.case.expected, f), Cited)
            and cast(Cited[Any], v).section.startswith(("Amendment", "Annexure"))
        ]
    if "position" in tags and (moved := moved_clause(doc.skeleton)):
        fields.append(CLAUSE_FIELD[moved])
    if doc.skeleton.defines_credit_period:
        fields.append("payment_terms_days")
    expected = doc.case.expected
    if isinstance(expected.end_date, NotStated) and isinstance(
        expected.effective_date, Cited
    ):
        # start + term implies an end date, with an ambiguous day count: not a fair question
        fields = [f for f in fields if f != "end_date"]
    return list(dict.fromkeys(fields))  # ordered, unique


def breach_notice_question(doc: Doc) -> Draft | None:
    f = doc.facts
    if f.cure is not None or f.breach_notice is None:
        return None
    section = doc.skeleton.label("termination")
    return Draft(
        f"How many days of notice must the Client serve to terminate {doc.name} for a material breach?",
        "trap",
        ["trap", "breach_notice", *doc.recipe.tags],
        [doc.id],
        Days(kind="days", value=f.breach_notice.in_days()),
        [Evidence(doc_id=doc.id, section=section)],
        doc.split,
    )


def temporal_questions(docs: dict[str, Doc]) -> list[Draft]:
    base = next(r.cluster for r in PLAN if r.cluster is not None)
    original, renewal, amended = (docs[f"ifm-{base + i:04d}"] for i in range(3))
    a = amended.facts.amendment
    assert (
        a
        and original.facts.effective_date
        and renewal.facts.effective_date
        and renewal.facts.end_date
    )
    field = AMENDED_FIELD[a.field]
    on_original = original.facts.effective_date + timedelta(days=60)
    on_renewal = renewal.facts.effective_date + timedelta(days=30)
    on_amended = a.dated + timedelta(days=20)
    assert on_renewal < a.dated and on_amended < renewal.facts.end_date
    drafts: list[Draft] = []
    for when, source, held_in in (
        (on_original, original, [original]),
        (on_renewal, renewal, [renewal, amended]),
        (on_amended, amended, [amended]),
    ):
        answer, _, section = answer_of(field, getattr(source.case.expected, field))
        p = source.facts.parties
        question = (
            f"Under the agreement between {p.client} and {p.provider}, "
            f"{ASK_ON_DATE[field]} on {calendar_date(when, ordinal_day=False)}?"
        )
        evidence = [Evidence(doc_id=d.id, section=section) for d in held_in]
        drafts.append(
            Draft(
                question,
                "temporal",
                ["temporal", field, "cluster"],
                [d.id for d in held_in],
                answer,
                evidence,
                source.split,
            )
        )
    return drafts


def list_questions(docs: dict[str, Doc]) -> list[Draft]:
    specs: list[tuple[str, str, Callable[[Doc], bool], Callable[[Doc], str]]] = [
        (
            "Which agreements give the Service Provider no period to cure a material breach before the Client may terminate?",
            "no_cure",
            lambda d: isinstance(d.case.expected.material_breach_cure_days, NotStated),
            lambda d: d.skeleton.label("termination"),
        ),
        (
            "Which agreements renew automatically when their term ends?",
            "auto_renews",
            lambda d: (
                isinstance(v := d.case.expected.auto_renewal, Cited) and v.value is True
            ),
            lambda d: d.skeleton.label("tenure"),
        ),
        (
            "In which agreements do the Annexures prevail over the body of the agreement if the two conflict?",
            "annexures_prevail",
            lambda d: d.facts.precedence == "annexure",
            lambda d: d.skeleton.label("misc"),
        ),
        (
            "Which agreements have been amended?",
            "amended",
            lambda d: d.facts.amendment is not None,
            lambda d: d.skeleton.label("amendment"),
        ),
    ]
    drafts: list[Draft] = []
    for i, (question, topic, keep, section_of) in enumerate(specs):
        chosen = sorted(d.id for d in docs.values() if keep(d))
        evidence = [Evidence(doc_id=i_, section=section_of(docs[i_])) for i_ in chosen]
        drafts.append(
            Draft(
                f"{question} Answer with document ids.",
                "list",
                ["list", topic],
                chosen,
                Documents(kind="documents", value=chosen),
                evidence,
                "dev" if i % 2 == 0 else "test",
                topic=topic,
            )
        )
    return drafts


def negative_questions(docs: dict[str, Doc]) -> list[Draft]:
    drafts: list[Draft] = []
    for (topic, template, keywords), doc_id in zip(
        NEGATIVE_TOPICS, NEGATIVE_DOCS, strict=True
    ):
        doc = docs[doc_id]
        drafts.append(
            Draft(
                template.format(name=doc.name),
                "negative",
                ["negative", topic],
                [doc.id],
                NotFound(kind="not_found"),
                [],
                doc.split,
                negative_keywords=keywords,
                topic=topic,
            )
        )
    return drafts


def no_such_contract_questions(docs: dict[str, Doc]) -> list[Draft]:
    """A real client named with a real provider it never contracted with."""
    pairs = {(d.facts.parties.client, d.facts.parties.provider) for d in docs.values()}
    clients = sorted({c for c, _ in pairs})
    providers = sorted({p for _, p in pairs})
    unused = [(c, p) for c in clients for p in providers if (c, p) not in pairs]
    chosen = (unused[0], unused[len(unused) // 2])
    drafts: list[Draft] = []
    for i, (client, provider) in enumerate(chosen):
        drafts.append(
            Draft(
                ASK["payment_terms_days"].format(
                    name=f"the agreement between {client} and {provider}"
                ),
                "no_such_contract",
                ["no_such_contract"],
                [],
                NotFound(kind="not_found"),
                [],
                "dev" if i == 0 else "test",
            )
        )
    return drafts


def build_drafts(docs: dict[str, Doc]) -> list[Draft]:
    drafts: list[Draft] = []
    baseline_index = 0
    for doc in sorted(docs.values(), key=lambda d: d.id):
        if "cluster" in doc.recipe.tags:
            continue
        for field in fields_for(doc, baseline_index):
            drafts.append(field_question(doc, field))
        baseline_index += "baseline" in doc.recipe.tags
        if (q := breach_notice_question(doc)) is not None:
            drafts.append(q)
    drafts += temporal_questions(docs)
    drafts += list_questions(docs)
    drafts += negative_questions(docs)
    drafts += no_such_contract_questions(docs)
    return drafts


# ---- validation against the rendered fixtures ----


def read_back(answer: Answer, text: str) -> bool:
    match answer:
        case Days(value=v):
            return v in read_days(text)
        case Months(value=v):
            return v in read_months(text)
        case OnDate(value=v):
            return v in read_dates(text)
        case Percent(value=v):
            return v in read_values("service_margin_percent", text)
        case _:
            return True  # yes_no and documents come from validated golden lines


def check(draft: Draft, docs: dict[str, Doc]) -> list[str]:
    errors: list[str] = []
    for ev in draft.evidence:
        found = sections(docs[ev.doc_id].text)
        if ev.section not in found:
            errors.append(f"{ev.doc_id}: no section {ev.section}")
        elif not read_back(draft.expected, found[ev.section]):
            errors.append(f"{ev.doc_id} {ev.section}: answer not read back")
    if draft.qtype not in ("list", "temporal", "no_such_contract"):
        named = [d for d in docs.values() if d.name in draft.question]
        if [d.id for d in named] != draft.documents:
            errors.append(
                f"name identifies {[d.id for d in named]}, not {draft.documents}"
            )
    if draft.qtype == "negative":
        for doc in docs.values():
            lowered = doc.text.lower()
            if any(k in lowered for k in draft.negative_keywords):
                errors.append(f"{doc.id} mentions {draft.negative_keywords}")
            if draft.topic == "late_interest" and INTEREST_RATE.search(doc.text):
                errors.append(f"{doc.id} states an interest rate")
    if draft.qtype == "no_such_contract" and any(
        d.name in draft.question for d in docs.values()
    ):
        errors.append("the named pair exists")
    if isinstance(draft.expected, NotFound) == bool(draft.evidence):
        errors.append("evidence must be empty exactly when the answer is not_found")
    return errors


def build_questions(out: Path = QA_PATH) -> list[QARecord]:
    docs = load_docs()
    drafts = build_drafts(docs)
    problems = {i: check(d, docs) for i, d in enumerate(drafts)}
    bad = {i: e for i, e in problems.items() if e}
    if bad:
        raise ValueError(
            "invalid questions:\n"
            + "\n".join(f"{drafts[i].question}: {e}" for i, e in bad.items())
        )
    records = [
        QARecord(
            id=f"qa-{i:03d}",
            question=d.question,
            qtype=d.qtype,
            tags=[*dict.fromkeys(d.tags), d.split],
            documents=d.documents,
            expected=d.expected,
            evidence=d.evidence,
        )
        for i, d in enumerate(drafts, 1)
    ]
    out.write_text(
        "".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8"
    )
    return records


def describe(records: list[QARecord]) -> str:
    from collections import Counter

    by_type = Counter(r.qtype for r in records)
    by_split = Counter(r.tags[-1] for r in records)
    lines = [f"{len(records)} questions; split {dict(sorted(by_split.items()))}"]
    lines += [f"  {t:<17} {n:>3}" for t, n in sorted(by_type.items())]
    return "\n".join(lines)
