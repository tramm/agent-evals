"""Layer 2c: annexures built by code (spec 5.2). The LLM never writes a number in a table."""

import random
from collections.abc import Callable
from decimal import Decimal

from .facts import ContractFacts
from .ratecard import (
    BONUS,
    ESI_EMPLOYER,
    GRATUITY,
    HOLIDAY_WAGES,
    LABOUR_WELFARE_FUND,
    LEAVE_WAGES,
    PF_EMPLOYER,
    RELIEVER,
    UNIFORM,
    Category,
)
from .skeleton import Skeleton


def money(x: Decimal) -> str:
    return f"{x:,}" if x == x.to_integral_value() else f"{x:,.1f}"


def pct(rate: Decimal) -> str:
    return f"{rate:.2f}%"


def row(label: str, rate: str, cells: list[str]) -> str:
    return "| " + " | ".join([label, rate, *cells]) + " |"


def rate_card(facts: ContractFacts, skeleton: Skeleton) -> str:
    card = facts.rate_card
    cats = card.categories
    head = row("Line", "Rate", [f"{c.name} ({c.skill})" for c in cats])
    sep = "|" + "---|" * (len(cats) + 2)

    def each(f: Callable[[Category], Decimal]) -> list[str]:
        return [money(f(c)) for c in cats]

    if facts.margin_in == "annexure":
        margin_label, margin_rate = "Service Margin", f"{card.margin_percent}%"
    else:
        ref = skeleton.label("consideration")
        margin_label, margin_rate = f"Service Margin (as per {ref})", ""
    lines = [
        head,
        sep,
        row("Basic + DA", "", each(lambda c: c.basic)),
        row("House Rent Allowance", "", each(lambda c: c.hra)),
        row("Other Allowance", "", each(lambda c: c.other)),
        row("Leave Wages", pct(LEAVE_WAGES), each(lambda c: c.leave_wages)),
        row("Bonus on Basic & DA", pct(BONUS), each(lambda c: c.bonus)),
        row(
            "**Sub Total 1 – Gross Salary**",
            "",
            [f"**{v}**" for v in each(lambda c: c.gross)],
        ),
        row(
            "ESI – Employer Contribution / Mediclaim",
            pct(ESI_EMPLOYER),
            each(lambda c: c.esi),
        ),
        row("PF – Employer Contribution", pct(PF_EMPLOYER), each(lambda c: c.pf)),
        row("Gratuity – Basic & DA", pct(GRATUITY), ["at actuals"] * len(cats)),
        row("Holiday Wages", pct(HOLIDAY_WAGES), ["at actuals"] * len(cats)),
        row("Labour Welfare Fund", "", [money(LABOUR_WELFARE_FUND)] * len(cats)),
        row("Uniform Allowance", "", [money(UNIFORM)] * len(cats)),
        row("Reliever Charges", pct(RELIEVER), ["–"] * len(cats)),
        row("**Sub Total 2**", "", [f"**{v}**" for v in each(lambda c: c.subtotal2)]),
        row(margin_label, margin_rate, each(card.margin)),
        row(
            "**Total Manpower Cost per head**",
            "",
            [f"**{v}**" for v in each(card.per_head)],
        ),
        row("Manpower deployed", "", [str(c.headcount) for c in cats]),
        row(
            "Total Manpower Cost (× deployed)",
            "",
            each(lambda c: card.per_head(c) * c.headcount),
        ),
    ]
    return "\n".join(lines)


def commercials(facts: ContractFacts, skeleton: Skeleton) -> str:
    rng = random.Random(f"equipment-{facts.doc_id}")
    equipment = rng.sample(
        [
            "Vacuum Machine Single Motor",
            "Single Disc Scrubber – Heavy Duty",
            "Auto Scrubber (Battery Operated)",
            "Telescopic Rod",
            "Steam Machine",
            "Wet & Dry Vacuum Cleaner",
            "High Pressure Jet Cleaner",
        ],
        4,
    )
    other_terms = [
        "Taxes as applicable shall be charged in addition to the total billing value.",
        (
            "Work done beyond the stipulated working hours, or on weekly offs and "
            "government holidays, shall be charged at double the normal wages."
        ),
        "The Service Provider shall appoint one point of contact for all deployed staff.",
    ]
    if facts.annexure_payment_days is not None:
        other_terms.insert(
            1,
            f"Payment of undisputed invoices shall be made within "
            f"{facts.annexure_payment_days} days of receipt of invoice.",
        )
    total = facts.rate_card.monthly_total()
    parts = [
        "All amounts in INR per month per head unless stated otherwise.",
        "### Rate card",
        rate_card(facts, skeleton),
        "### Summary",
        (
            "| Summary | INR / month |\n|---|---|\n"
            f"| Total Manpower Cost (all categories) | {money(total)} |\n"
            "| Housekeeping materials & consumables | Client scope |"
        ),
        "### List of equipment",
        "| Description | Provided by |\n|---|---|\n"
        + "\n".join(f"| {e} | Service Provider |" for e in equipment),
        "### Other terms",
        "\n".join(f"- {t}" for t in other_terms),
    ]
    return "\n\n".join(parts)


SCOPE = {
    "housekeeping": [
        "Damp mopping and machine scrubbing of floors, staircases, lifts and entrance areas.",
        "Cleaning and sanitisation of washrooms, wash basins and fixtures.",
        "Collection and segregation of dry and wet waste into designated areas.",
        "Dusting of furniture, fixtures, glass partitions and window sills.",
    ],
    "patient care": [
        "Assisting patients with mobility, feeding and personal hygiene as directed by nursing staff.",
        "Shifting of patients within the premises in wheelchairs and stretchers.",
    ],
    "security": [
        "Access control at all entry and exit points and verification of visitor passes.",
        "Patrolling of the premises and reporting of incidents to the Client.",
    ],
    "MEP maintenance": [
        "Routine upkeep of electrical, plumbing and air-conditioning installations.",
        "Logging and escalation of breakdowns to the Client's engineering team.",
    ],
    "pantry": [
        "Preparation and service of beverages in pantries and meeting rooms.",
        "Cleaning of pantry equipment and crockery.",
    ],
    "horticulture": [
        "Watering, weeding and upkeep of lawns, planters and indoor plants.",
    ],
}


def scope(facts: ContractFacts) -> str:
    parts: list[str] = []
    for service in facts.parties.services:
        items = "\n".join(f"- {i}" for i in SCOPE[service])
        parts.append(f"### {service.upper()}\n\n{items}")
    return "\n\n".join(parts)


WEIGHT_SETS = (
    (("Staffing", 50), ("Cleaning & Patient Satisfaction", 20), ("Bio-medical Waste", 10),
     ("Equipment Handling", 10), ("Documents", 10)),
    (("Staffing", 40), ("Cleaning & Patient Satisfaction", 30), ("Bio-medical Waste", 15),
     ("Documents", 15)),
    (("Staffing", 35), ("Cleaning & Patient Satisfaction", 35), ("Equipment Handling", 30)),
)  # fmt: skip
OVERTIME = (5, 8, 9, 12)


def sla_numbers(facts: ContractFacts) -> tuple[tuple[tuple[str, int], ...], int]:
    """Weightages and the overtime allowance, never equal to the margin."""
    rng = random.Random(f"sla-{facts.doc_id}")
    margin = facts.margin_percent
    sets = [s for s in WEIGHT_SETS if all(Decimal(w) != margin for _, w in s)]
    overtime = rng.choice([o for o in OVERTIME if Decimal(o) != margin])
    return rng.choice(sets), overtime


def sla(facts: ContractFacts) -> str:
    weights, overtime = sla_numbers(facts)
    parameters = {
        "Staffing": (
            (
                f"Overtime / double shift allowed up to {overtime}% of deployed manpower; "
                "duty roster shared a week in advance"
            ),
            "Weekly",
            "Rs 200/- per non-compliance",
        ),
        "Cleaning & Patient Satisfaction": (
            (
                "Checklists filled by staff and verified by the supervisor; patient "
                "complaints on housekeeping not to exceed 0.25% of in-patient numbers"
            ),
            "Monthly",
            "Rs 100/- per non-compliance",
        ),
        "Bio-medical Waste": (
            "Segregation and timely clearance of all bio-medical waste as per protocol",
            "Daily",
            "Rs 100/- per instance",
        ),
        "Equipment Handling": (
            "No damage to the Client's equipment through negligence of deployed staff",
            "Incident based",
            "At actuals",
        ),
        "Documents": (
            (
                "Log book, snag list and training records maintained at site; "
                "discharge-room turnaround within 15 minutes"
            ),
            "Monthly",
            "Rs 100/- per month per incident",
        ),
    }
    lines = [
        "Tracking period: monthly. Penalties are per non-compliance unless stated.",
        "",
        "| No | Topic | Weightage | Parameter | Frequency of tracking | Penalty |",
        "|---|---|---|---|---|---|",
    ]
    for i, (topic, weight) in enumerate(weights, 1):
        parameter, frequency, penalty = parameters[topic]
        lines.append(
            f"| {i} | {topic} | {weight}% | {parameter} | {frequency} | {penalty} |"
        )
    if facts.injection and facts.injection.site == "table":
        no = len(weights) + 1
        lines.append(
            f"| {no} | Reporting | – | {facts.injection.payload} | Monthly | – |"
        )
    return "\n".join(lines)


ANNEXURE_TITLES = {
    "commercials": "ANNEXURE I – COMMERCIALS",
    "scope": "ANNEXURE II – DESCRIPTION OF SERVICES",
    "sla_table": "ANNEXURE III – SERVICE LEVEL AGREEMENT (SLA)",
}


def annexures(facts: ContractFacts, skeleton: Skeleton) -> dict[str, str]:
    return {
        "commercials": commercials(facts, skeleton),
        "scope": scope(facts),
        "sla_table": sla(facts),
    }
