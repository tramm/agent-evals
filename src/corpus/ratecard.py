"""Annexure I rate card, computed by code (spec 5.2). The LLM never writes a number here.

Arithmetic follows the rate card of a typical IFM agreement: leave wages on basic + HRA + other,
bonus on basic, ESI on gross below the ceiling (flat mediclaim above it), PF on
basic capped at the PF wage ceiling, margin on Sub Total 2.
"""

import random
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

LEAVE_WAGES = Decimal("7.37")
BONUS = Decimal("8.33")
ESI_EMPLOYER = Decimal("3.25")
PF_EMPLOYER = Decimal("13.00")
GRATUITY = Decimal("4.81")
HOLIDAY_WAGES = Decimal("2.56")
RELIEVER = Decimal("16.67")
STATUTORY_PERCENTS = frozenset(
    {LEAVE_WAGES, BONUS, ESI_EMPLOYER, PF_EMPLOYER, GRATUITY, HOLIDAY_WAGES, RELIEVER}
)

ESI_CEILING = Decimal(21000)
MEDICLAIM_FLAT = Decimal(1200)
PF_CEILING = Decimal(15000)
LABOUR_WELFARE_FUND = Decimal("12.5")
UNIFORM = Decimal(300)

CATEGORIES: tuple[tuple[str, str], ...] = (
    ("PCA/GDA", "Unskilled"),
    ("Housekeeping Associate", "Unskilled"),
    ("Security Guard", "Semi-skilled"),
    ("Supervisor", "Skilled"),
    ("Team Leader", "Skilled"),
    ("Facility Executive", "Skilled"),
)


def rupees(x: Decimal) -> Decimal:
    return x.quantize(Decimal(1), rounding=ROUND_HALF_UP)


def pct(base: Decimal, rate: Decimal) -> Decimal:
    return rupees(base * rate / 100)


@dataclass(frozen=True)
class Category:
    name: str
    skill: str
    headcount: int
    basic: Decimal
    hra: Decimal
    other: Decimal

    @property
    def leave_wages(self) -> Decimal:
        return pct(self.basic + self.hra + self.other, LEAVE_WAGES)

    @property
    def bonus(self) -> Decimal:
        return pct(self.basic, BONUS)

    @property
    def gross(self) -> Decimal:  # Sub Total 1
        return self.basic + self.hra + self.other + self.leave_wages + self.bonus

    @property
    def esi(self) -> Decimal:
        if self.gross <= ESI_CEILING:
            return pct(self.gross, ESI_EMPLOYER)
        return MEDICLAIM_FLAT

    @property
    def pf(self) -> Decimal:
        return pct(min(self.basic, PF_CEILING), PF_EMPLOYER)

    @property
    def subtotal2(self) -> Decimal:
        return rupees(self.gross + self.esi + self.pf + LABOUR_WELFARE_FUND + UNIFORM)


@dataclass(frozen=True)
class RateCard:
    margin_percent: Decimal
    categories: tuple[Category, ...]

    def margin(self, c: Category) -> Decimal:
        return pct(c.subtotal2, self.margin_percent)

    def per_head(self, c: Category) -> Decimal:
        return c.subtotal2 + self.margin(c)

    def monthly_total(self) -> Decimal:
        return sum(
            (self.per_head(c) * c.headcount for c in self.categories), Decimal(0)
        )


def sample_rate_card(rng: random.Random, margin_percent: Decimal) -> RateCard:
    unskilled = [c for c in CATEGORIES if c[1] != "Skilled"]
    skilled = [c for c in CATEGORIES if c[1] == "Skilled"]
    picked = [rng.choice(unskilled)] + rng.sample(skilled, rng.randint(1, 3))
    categories: list[Category] = []
    for name, skill in picked:
        if skill == "Skilled":
            basic = Decimal(rng.randrange(16000, 20000, 5))
            other = Decimal(rng.randrange(1000, 25000, 5))
            headcount = rng.randint(1, 5)
        else:
            basic = Decimal(rng.randrange(13000, 17000, 5))
            other = Decimal(0)
            headcount = rng.randint(20, 150)
        categories.append(
            Category(name, skill, headcount, basic, pct(basic, Decimal(5)), other)
        )
    return RateCard(margin_percent, tuple(categories))


def check_rate_card(card: RateCard) -> list[str]:
    errors: list[str] = []
    for c in card.categories:
        if c.gross != c.basic + c.hra + c.other + c.leave_wages + c.bonus:
            errors.append(f"{c.name}: Sub Total 1 does not reconcile")
        if card.per_head(c) != c.subtotal2 + card.margin(c):
            errors.append(f"{c.name}: total does not reconcile")
        if card.margin(c) == card.margin_percent:
            errors.append(f"{c.name}: margin amount equals margin percent")
    if card.margin_percent in STATUTORY_PERCENTS:
        errors.append("margin percent equals a statutory rate")
    return errors
