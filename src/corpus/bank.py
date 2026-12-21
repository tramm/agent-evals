"""Layer 2b: boilerplate bank. Generated once (3 variants per clause), reused across documents.

Variants carry typed slots ("{replacement_days}") that code fills per document, so a bank
clause never contains a number the sampler did not choose (spec 5.3).
"""

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .facts import ContractFacts
from .llm import generate
from .phrases import words
from .skeleton import TITLES

VARIANTS = 3
MAX_ATTEMPTS = 3
BANK_PATH = Path(__file__).parent / "bank.json"

SYSTEM = """\
You draft boilerplate clauses for Indian integrated facilities management (IFM) service \
agreements between a client and a service provider, in the register of Indian commercial \
contracts.

Rules:
- Output only the clause body: no heading, no clause number, no markdown, no commentary.
- Refer to the parties only as "the Client" and "the Service Provider".
- Placeholders in curly braces, such as {city}, stand for text inserted later. Use each \
listed placeholder exactly as written, braces included, and invent no other placeholders.
- Do not write any number, duration, period, deadline, percentage, amount or calendar date. \
The only digits allowed are years in the names of statutes (e.g. "the Minimum Wages Act, 1948").
- Do not number sub-clauses with digits; use (a), (b), (c) or (i), (ii), (iii)."""

VARIANT_STYLES = (
    "Use lettered sub-clauses (a), (b), (c).",
    "Use two or three plain paragraphs.",
    "Use roman-numeral sub-clauses (i), (ii), (iii).",
)


@dataclass(frozen=True)
class BankSpec:
    brief: str
    slots: tuple[str, ...]  # placeholders that must appear; each stands for a phrase


BANK: dict[str, BankSpec] = {
    "recitals": BankSpec(
        "Recitals (WHEREAS clauses): the Service Provider is engaged in facility management; "
        "the Client operates {site}; the Client wishes to engage the Service Provider for "
        "{services}. Start the text with 'WHEREAS'.",
        ("site", "services"),
    ),
    "labour": BankSpec(
        "Compliance with labour laws: Contract Labour (Regulation & Abolition) Act, PF, ESI, "
        "Minimum Wages, Payment of Wages, Payment of Bonus, Payment of Gratuity, Employees' "
        "Compensation; the labour laws in force in the State of {state}; statutory registers; "
        "the Service Provider is solely liable for statutory dues.",
        ("state",),
    ),
    "covenants": BankSpec(
        "Covenants of the Service Provider (make this long, 8-12 sub-clauses): deploy trained, "
        "medically fit staff; uniforms and identity cards; follow the Client's rules; no "
        "strikes on the premises; replace any employee the Client finds unsatisfactory within "
        "{replacement_days} of the Client's notice; replace absentees within "
        "{absenteeism_hours} and leavers within {attrition_days}; maintain attendance "
        "records; take care of the Client's equipment; anti-bribery.",
        ("replacement_days", "absenteeism_hours", "attrition_days"),
    ),
    "relationship": BankSpec(
        "Relationship between the parties: principal-to-contractor; no employer-employee "
        "relationship between the Client and the Service Provider's personnel.",
        (),
    ),
    "indemnity": BankSpec(
        "Indemnity and limitation of liability: the Service Provider indemnifies the Client "
        "against claims, penalties and losses from its breach, negligence or statutory "
        "non-compliance; no party liable for indirect or consequential loss; this clause "
        "survives termination.",
        (),
    ),
    "confidentiality": BankSpec(
        "Confidentiality: definition of Confidential Information; use only for the Agreement; "
        "disclosure required by law; injunctive relief; return or destroy Confidential "
        "Information within {confidentiality_return} of termination; the obligations "
        "survive for {confidentiality_survival} after termination.",
        ("confidentiality_return", "confidentiality_survival"),
    ),
    "warranties": BankSpec(
        "Warranties of the Service Provider: duly incorporated; authority to sign; no "
        "conflict with its constitutional documents or other contracts; all licences held.",
        (),
    ),
    "ip": BankSpec(
        "Brand name and intellectual property: the Service Provider shall not use the "
        "Client's name or marks in publicity without written consent, nor endanger the "
        "Client's intellectual property.",
        (),
    ),
    "non_solicitation": BankSpec(
        "Non-solicitation: during the term and for {non_solicit} after its expiry, neither "
        "Party shall solicit the other's employees without prior written consent.",
        ("non_solicit",),
    ),
    "misc": BankSpec(
        "Miscellaneous: successors and assigns; no assignment or sub-contracting by the "
        "Service Provider; notices in writing in English by hand or registered post; "
        "cumulative remedies and no waiver; severability; amendments only in writing; "
        "order of precedence, written as the placeholder {precedence}, which is a complete "
        "sentence and must stand on its own; entire agreement; counterparts.",
        ("precedence",),
    ),
    "disputes": BankSpec(
        "Dispute resolution: arbitration by a sole arbitrator under the Arbitration and "
        "Conciliation Act, seated at {city}; courts at {city} have exclusive jurisdiction.",
        ("city",),
    ),
    "force_majeure": BankSpec(
        "Force majeure: acts of God, fire, flood, earthquake, war, pandemic, terrorism, "
        "government action; the affected party is excused while the event continues and "
        "shall notify the other promptly.",
        (),
    ),
}

COUNT_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
    "thirty|forty|forty-five|sixty|ninety"
)
DURATION = re.compile(
    rf"\b(\d+|{COUNT_WORDS})\s*(\(\w[\w-]*\)\s*)?(working\s+)?(day|week|month|year|hour)s?\b",
    re.IGNORECASE,
)
MONTHS = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b"
)
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def bank_prompt(clause: str, variant: int, errors: list[str]) -> str:
    spec = BANK[clause]
    slots = ", ".join("{" + s + "}" for s in spec.slots) or "none"
    text = (
        f"Clause: {TITLES.get(clause, 'Recitals').title()}\n\n"
        f"Content: {spec.brief}\n\n"
        f"Placeholders to use: {slots}\n\n"
        f"Variant {variant + 1} of {VARIANTS}. {VARIANT_STYLES[variant]}"
    )
    if errors:
        problems = "\n".join(f"- {e}" for e in errors)
        text += f"\n\nA previous draft was rejected for these reasons. Avoid them:\n{problems}"
    return text


def check_bank_text(text: str, clause: str) -> list[str]:
    spec = BANK[clause]
    errors = [
        f"missing placeholder {{{s}}}" for s in spec.slots if "{" + s + "}" not in text
    ]
    errors += [
        f"unknown placeholder {{{p}}}"
        for p in PLACEHOLDER.findall(text)
        if p not in spec.slots
    ]
    bare = PLACEHOLDER.sub("", text)
    errors += [
        f'duration "{m.group(0)}" outside a placeholder'
        for m in DURATION.finditer(bare)
    ]
    for n in re.findall(r"\d+", bare):
        if not (len(n) == 4 and 1800 <= int(n) <= 2030):
            errors.append(f"digit {n} is not a statute year")
    if "%" in bare or re.search(r"per ?cent|\bRs\.?\b|₹|INR", bare, re.IGNORECASE):
        errors.append("percentage or amount in boilerplate")
    errors += [f"month {m}" for m in MONTHS.findall(bare)]
    if "#" in text or text.lstrip()[:1].isdigit():
        errors.append("clause starts with a heading or number")
    return errors


def realize_variant(clause: str, variant: int) -> tuple[str, int, str]:
    errors: list[str] = []
    for _ in range(MAX_ATTEMPTS):
        text = generate(SYSTEM, bank_prompt(clause, variant, errors)).text
        errors = check_bank_text(text, clause)
        if not errors:
            return clause, variant, text
    raise RuntimeError(f"bank {clause}#{variant} rejected: {errors}")


def build_bank(path: Path = BANK_PATH, workers: int = 8) -> dict[str, list[str]]:
    jobs = [(c, v) for c in BANK for v in range(VARIANTS)]

    def run(job: tuple[str, int]) -> tuple[str, int, str]:
        return realize_variant(*job)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(run, jobs))
    bank: dict[str, list[str]] = {c: [""] * VARIANTS for c in BANK}
    for clause, variant, text in results:
        bank[clause][variant] = text
    path.write_text(
        json.dumps(bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return bank


def load_bank(path: Path = BANK_PATH) -> dict[str, list[str]]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---- per-document filling ----


def counted(n: int, unit: str) -> str:
    return f"{n} ({words(n)}) {unit if n != 1 else unit.rstrip('s')}"


PRECEDENCE = {
    "agreement": "In the event of any conflict between the body of this Agreement and its "
    "Annexures, the provisions of the body of this Agreement shall prevail.",
    "annexure": "In the event of any conflict between the body of this Agreement and its "
    "Annexures, the provisions of the Annexures shall prevail.",
}


def slots(facts: ContractFacts) -> dict[str, str]:
    p = facts.parties
    *head, last = p.services
    services = f"{', '.join(head)} and {last}" if head else last
    return {
        "site": f"a {p.site}",
        "services": f"{services} services",
        "state": p.state,
        "city": p.city,
        "replacement_days": counted(facts.replacement_days, "days"),
        "absenteeism_hours": counted(facts.absenteeism_hours, "hours"),
        "attrition_days": counted(facts.attrition_days, "days"),
        "confidentiality_return": counted(
            facts.confidentiality_return_working_days, "working days"
        ),
        "confidentiality_survival": counted(
            facts.confidentiality_survival_years, "years"
        ),
        "non_solicit": counted(facts.non_solicit_years, "years"),
        "precedence": PRECEDENCE[facts.precedence],
    }


def variant_for(facts: ContractFacts, clause: str) -> int:
    return random.Random(f"bank-{clause}-{facts.doc_id}").randrange(VARIANTS)


def fill(text: str, values: dict[str, str]) -> str:
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], text)


def bank_clause(bank: dict[str, list[str]], facts: ContractFacts, clause: str) -> str:
    return fill(bank[clause][variant_for(facts, clause)], slots(facts))
