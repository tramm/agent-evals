"""Layer 2: realize(facts, clause) -> clause body text. The LLM sees only one clause's facts."""

import random
import re
from dataclasses import dataclass
from decimal import Decimal

from .facts import ContractFacts
from .llm import generate
from .phrases import ONES, TENS, calendar_date, duration, ordinal
from .skeleton import Skeleton, roman

MAX_ATTEMPTS = 3

SYSTEM = """\
You draft single clauses for Indian integrated facilities management (IFM) service \
agreements between a client and a service provider, in the register of Indian commercial \
contracts ("This Agreement shall ...").

Rules:
- Output only the clause body: no heading, no clause number, no markdown, no commentary.
- Refer to the parties only as "the Client" and "the Service Provider".
- Copy every REQUIRED PHRASE into the clause exactly as written, character for character.
- Do not state any term, date, number, duration, period, amount or obligation that is not \
listed. If a detail is unspecified, omit it rather than inventing it.
- Do not number sub-clauses with digits."""

STYLES = (
    "one paragraph",
    "two short paragraphs",
    "sub-clauses labelled (a), (b), (c)",
)

MONTHS = [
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
NUMBER_WORDS = [w for w in ONES[1:] + TENS[2:]]

RENEWAL_INSTRUCTIONS = {
    "auto": "State that on expiry the Agreement shall automatically renew for a further "
    "period of the same duration unless either Party gives written notice of non-renewal "
    "before expiry. Do not specify any notice period.",
    "not_auto": "State explicitly that the Agreement shall not be automatically renewed. "
    'Use the words "shall not be automatically renewed".',
    "mutual": "State that the Agreement may be renewed on expiry on such terms and conditions "
    'as the Parties may mutually agree in writing. Do not use the word "automatic" or "automatically".',
    "silent": "Say nothing at all about renewal, extension or expiry consequences.",
}


@dataclass(frozen=True)
class ClauseSpec:
    clause: str
    title: str
    required: tuple[str, ...]  # must appear verbatim
    instructions: tuple[str, ...]
    style: str


def tenure_spec(facts: ContractFacts, skeleton: Skeleton) -> ClauseSpec:
    ordinal_day = facts.term.style != "digits"
    required: list[str] = []
    lines: list[str] = []
    if facts.effective_date:
        start = calendar_date(facts.effective_date, ordinal_day)
        required.append(start)
        lines.append(f'The Agreement is effective from: "{start}".')
    else:
        lines.append(
            "The Agreement takes effect from the date on which the Service Provider first "
            "deploys its staff at the Client's premises. Do not give any calendar date."
        )
    term = duration(facts.term)
    required.append(term)
    lines.append(f'It continues for a period of: "{term}".')
    if facts.end_date:
        end = calendar_date(facts.end_date, ordinal_day)
        required.append(end)
        lines.append(f'The term ends on: "{end}".')
    else:
        lines.append("Do not state any end date or expiry date.")
    cited = (
        skeleton.stale_xref[1]
        if skeleton.stale_xref
        else skeleton.number("termination")
    )
    ref = f"unless terminated earlier as provided in {reference(skeleton, cited)}"
    required.append(ref)
    lines.append(f'Include the words: "{ref}".')
    lines.append(RENEWAL_INSTRUCTIONS[facts.renewal])
    style = random.Random(f"style-tenure-{facts.doc_id}").choice(STYLES)
    return ClauseSpec(
        "tenure", "Tenure of the Agreement", tuple(required), tuple(lines), style
    )


def reference(skeleton: Skeleton, number: int) -> str:
    """How body text cites another clause by number, in the document's numbering scheme."""

    match skeleton.numbering:
        case "clause":
            return f"Clause {number}"
        case "article":
            return f"Article {number}"
        case "roman":
            return f"Article {roman(number)}"


def prompt(spec: ClauseSpec, errors: list[str]) -> str:
    required = "\n".join(f"- {r}" for r in spec.required)
    facts = "\n".join(f"- {line}" for line in spec.instructions)
    text = (
        f"Clause: {spec.title}\n\n"
        f"Facts and instructions:\n{facts}\n\n"
        f"REQUIRED PHRASES (copy exactly):\n{required}\n\n"
        f"Layout: {spec.style}."
    )
    if errors:
        problems = "\n".join(f"- {e}" for e in errors)
        text += f"\n\nA previous draft was rejected for these reasons. Avoid them:\n{problems}"
    return text


def check(text: str, spec: ClauseSpec, facts: ContractFacts) -> list[str]:
    errors = [f'missing required phrase "{r}"' for r in spec.required if r not in text]
    allowed = " ".join(spec.required).lower()
    for n in sorted(set(re.findall(r"\d+", text))):
        if n not in re.findall(r"\d+", allowed):
            errors.append(f"number {n} is not in the facts")
    lowered = text.lower()
    for word in NUMBER_WORDS:
        if re.search(rf"\b{word}\b", lowered) and not re.search(
            rf"\b{word}\b", allowed
        ):
            errors.append(f'number word "{word}" is not in the facts')
    allowed_cased = " ".join(spec.required)
    for month in MONTHS:  # case-sensitive: "May" the month, not "may" the verb
        pattern = rf"\b{month}\b"
        if re.search(pattern, text) and not re.search(pattern, allowed_cased):
            errors.append(f"month {month} is not in the facts")
    if spec.clause == "tenure":
        errors.extend(check_renewal(lowered, facts))
    if spec.clause == "consideration":
        errors.extend(check_consideration(lowered, allowed, facts))
    if spec.clause == "termination":
        errors.extend(check_termination(text, facts))
    if "#" in text or text.lstrip()[:1].isdigit():
        errors.append("clause starts with a heading or number")
    return errors


def check_renewal(lowered: str, facts: ContractFacts) -> list[str]:
    negated = bool(re.search(r"(shall|will) not (be )?automatically renew", lowered))
    match facts.renewal:
        case "auto":
            ok = "automatically renew" in lowered and not negated
        case "not_auto":
            ok = negated
        case "mutual":
            ok = "mutual" in lowered and "automatic" not in lowered
        case "silent":
            ok = "renew" not in lowered and "extension" not in lowered
    return [] if ok else [f"renewal wording does not express '{facts.renewal}'"]


ORDINAL_WORDS = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "fifteenth",
    "twentieth",
    "thirtieth",
]
CURE_WORDS = re.compile(r"remed|cure|rectif", re.IGNORECASE)
EITHER_PARTY = re.compile(
    r"either (party|of the parties|the client or the service provider"
    r"|the service provider or the client)"
)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;:])\s+|\n+", text) if s.strip()]


def sentence_with(text: str, phrase: str) -> str:
    return next((s for s in sentences(text) if phrase in s), "")


def check_consideration(lowered: str, allowed: str, facts: ContractFacts) -> list[str]:
    errors: list[str] = []
    for word in ORDINAL_WORDS:
        if re.search(rf"\b{word}\b", lowered) and word not in allowed:
            errors.append(f'ordinal "{word}" is not in the facts')
    if facts.margin_in == "annexure" and ("%" in lowered or "per cent" in lowered):
        errors.append(
            "margin percentage stated in the clause; it belongs in Annexure I"
        )
    return errors


def check_termination(text: str, facts: ContractFacts) -> list[str]:
    errors: list[str] = []
    notice = sentence_with(text, duration(facts.convenience_notice)).lower()
    if not re.search(r"without (assigning )?(any )?(reason|cause)|convenience", notice):
        errors.append("convenience notice is not in a without-cause sentence")
    either = bool(EITHER_PARTY.search(notice))
    if facts.convenience_party == "either" and not either:
        errors.append("convenience right must belong to either Party")
    if facts.convenience_party == "client" and (
        either or "client" not in notice or "service provider may" in notice
    ):
        errors.append("convenience right must belong to the Client only")
    if facts.cure:
        if not CURE_WORDS.search(sentence_with(text, duration(facts.cure))):
            errors.append("cure period is not in a remedy sentence")
    elif CURE_WORDS.search(text):
        errors.append("clause mentions a remedy/cure window that the facts do not have")
    breach = duration(facts.breach_notice) if facts.breach_notice else None
    if breach and "breach" not in sentence_with(text, breach).lower():
        errors.append("breach notice is not in a breach sentence")
    return errors


def margin_phrase(facts: ContractFacts, value: object) -> str:
    return f"{value} per cent" if "numeric" in facts.tags else f"{value}%"


def consideration_spec(facts: ContractFacts, skeleton: Skeleton) -> ClauseSpec:
    required: list[str] = []
    lines = [
        (
            "The Consideration is the monthly manpower cost for the personnel deployed, "
            "billed against monthly invoices raised by the Service Provider."
        ),
        (
            "Mention that any statutory revision of minimum wages shall be passed on, "
            "without stating any amount or rate."
        ),
    ]
    if facts.margin_in == "clause":
        margin = margin_phrase(facts, facts.margin_percent)
        required.append(margin)
        lines.append(
            f'The Service Provider is entitled to a service margin of "{margin}" on the '
            "total manpower cost."
        )
    else:
        required.append("as per Annexure I")
        lines.append(
            'The Consideration, including the service margin, is "as per Annexure I". '
            "Do not state any percentage or amount."
        )
    if facts.invoice_day:
        day = f"on the {ordinal(facts.invoice_day)} day of each month"
        required.append(day)
        lines.append(f'The Service Provider raises its invoice "{day}".')
    else:
        lines.append(
            "Invoices are raised monthly. Do not state any day or week of the month."
        )
    if skeleton.defines_credit_period:
        defs = reference(skeleton, skeleton.number("definitions"))
        ref = f"within the Credit Period as defined in {defs}"
        required.append(ref)
        lines.append(
            f'The Client pays undisputed invoices "{ref}". Do not state the period.'
        )
    elif facts.payment_days:
        pay = f"within {duration(facts.payment_days)} of receipt of"
        required.append(pay)
        lines.append(f'The Client pays undisputed invoices "{pay}" a valid invoice.')
    else:
        lines.append(
            "The Client pays undisputed invoices in accordance with its payment cycle. "
            "Do not state any period or number of days."
        )
    if "modality" in facts.tags:
        lines.append(
            "Make payment subject to the Service Provider first furnishing proof of payment "
            "of wages and statutory dues (Provident Fund and ESIC challans) and the "
            "attendance register for the month. State no period for these documents."
        )
    style = random.Random(f"style-consideration-{facts.doc_id}").choice(STYLES)
    return ClauseSpec(
        "consideration",
        "Consideration & Payments",
        tuple(required),
        tuple(lines),
        style,
    )


def termination_spec(facts: ContractFacts, skeleton: Skeleton) -> ClauseSpec:
    notice = duration(facts.convenience_notice)
    required = [notice]
    who = "Either Party" if facts.convenience_party == "either" else "The Client (only)"
    lines = [
        (
            f"{who} may terminate this Agreement without assigning any reason by giving "
            f'"{notice}" written notice.'
        )
    ]
    breach = duration(facts.breach_notice) if facts.breach_notice else None
    if facts.cure:
        cure = duration(facts.cure)
        required.append(cure)
        tail = (
            f'by giving "{breach}" written notice'
            if breach
            else "forthwith by written notice"
        )
        lines.append(
            "On a material breach by the Service Provider, the Client shall give written notice "
            f'of the breach; if the breach is not remedied within "{cure}" of that notice, '
            f"the Client may terminate this Agreement {tail}."
        )
    elif breach:
        lines.append(
            "On a material breach by the Service Provider, the Client may terminate this "
            f'Agreement by serving "{breach}" notice. Do not give the Service Provider any '
            "opportunity or period to remedy, cure or rectify the breach, and do not use the "
            'words "remedy", "cure" or "rectify".'
        )
    else:
        lines.append(
            "On a material breach by the Service Provider, the Client may terminate this "
            'Agreement forthwith by written notice. Do not use the words "remedy", "cure" or '
            '"rectify" and give no period.'
        )
    if breach:
        required.append(breach)
    lines.append(
        "The Client may also terminate forthwith if the Service Provider becomes insolvent."
    )
    style = random.Random(f"style-termination-{facts.doc_id}").choice(STYLES)
    return ClauseSpec(
        "termination", "Termination", tuple(required), tuple(lines), style
    )


def amendment_spec(facts: ContractFacts, skeleton: Skeleton) -> ClauseSpec:
    a = facts.amendment
    assert a is not None
    ordinal_day = facts.term.style != "digits"
    dated = calendar_date(a.dated, ordinal_day)
    signed = calendar_date(facts.signing_date, ordinal_day)
    if a.field == "margin_percent":
        target = "consideration" if facts.margin_in == "clause" else "commercials"
        value = margin_phrase(facts, a.new_value)
        change = f'the service margin shall be "{value}" on the total manpower cost'
    elif a.field == "payment_days":
        target = "definitions" if skeleton.defines_credit_period else "consideration"
        assert not isinstance(a.new_value, Decimal)
        value = duration(a.new_value)
        change = (
            f'undisputed invoices shall be paid within "{value}" of receipt of invoice'
        )
    else:
        target = "termination"
        assert not isinstance(a.new_value, Decimal)
        value = duration(a.new_value)
        change = (
            "the notice period for termination without assigning any reason shall be "
            f'"{value}"'
        )
    label = skeleton.label(target)
    lines = [
        (
            f'This is Amendment No. 1 to the Services Agreement dated "{signed}" between '
            "the Client and the Service Provider."
        ),
        (
            f'With effect from "{dated}", "{label}" of the Agreement stands amended so that '
            f"{change}."
        ),
        "All other terms and conditions of the Agreement remain unchanged and in full force.",
    ]
    return ClauseSpec(
        "amendment",
        "Amendment No. 1",
        (signed, dated, label, value),
        tuple(lines),
        "one paragraph",
    )


@dataclass(frozen=True)
class Realized:
    text: str
    attempts: int
    cached: bool


def realize(
    spec: ClauseSpec, facts: ContractFacts, feedback: tuple[str, ...] = ()
) -> Realized:
    """`feedback`: problems the document validator found in an earlier draft of this clause."""
    errors: list[str] = list(feedback)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        generation = generate(SYSTEM, prompt(spec, errors))
        errors = check(generation.text, spec, facts)
        if not errors:
            return Realized(generation.text, attempt, generation.cached)
    raise ClauseRejected(spec.clause, facts.doc_id, errors)


class ClauseRejected(RuntimeError):
    def __init__(self, clause: str, doc_id: str, errors: list[str]) -> None:
        super().__init__(
            f"{doc_id}/{clause} rejected after {MAX_ATTEMPTS} attempts: {errors}"
        )
        self.errors = errors
