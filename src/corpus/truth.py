"""Layer 6: the golden answer. A pure function of the sampled facts; never reads LLM output."""

from datetime import date
from decimal import Decimal

from evals.scalars.schema import Cited, NotStated, ScalarTerms

from .facts import ContractFacts, Duration
from .skeleton import Skeleton

ALL_PARTS = frozenset(
    {
        "definitions",
        "tenure",
        "consideration",
        "termination",
        "commercials",
        "amendment",
    }
)
NOT_STATED = NotStated(kind="not_stated")


def expected(
    facts: ContractFacts, skeleton: Skeleton, rendered: frozenset[str] = ALL_PARTS
) -> ScalarTerms:
    """Apply labelling rules (spec 2.2) to the parts actually present in the fixture."""

    def cite[T](value: T | None, part: str) -> Cited[T] | NotStated:
        if value is None or part not in rendered:
            return NOT_STATED
        return Cited[T](value=value, section=skeleton.label(part))

    def days(d: Duration | None) -> int | None:
        return d.in_days() if d else None

    effective: Cited[date] | NotStated = cite(facts.effective_date, "tenure")
    end: Cited[date] | NotStated = cite(facts.end_date, "tenure")
    term: Cited[int] | NotStated = cite(facts.term.in_months(), "tenure")
    renewal = {"auto": True, "not_auto": False, "mutual": False, "silent": None}[
        facts.renewal
    ]
    auto_renewal: Cited[bool] | NotStated = cite(renewal, "tenure")

    invoice_day: Cited[int] | NotStated = cite(facts.invoice_day, "consideration")
    # `xref`: the number is written in Definitions ("Credit Period"), so that is the citation
    payment_part = "definitions" if skeleton.defines_credit_period else "consideration"
    payment: Cited[int] | NotStated = cite(days(facts.payment_days), payment_part)
    if (
        facts.annexure_payment_days is not None
        and facts.precedence == "annexure"
        and "commercials" in rendered
    ):
        payment = cite(facts.annexure_payment_days, "commercials")
    margin_part = "consideration" if facts.margin_in == "clause" else "commercials"
    margin: Cited[Decimal] | NotStated = cite(facts.margin_percent, margin_part)
    notice: Cited[int] | NotStated = cite(days(facts.convenience_notice), "termination")
    cure: Cited[int] | NotStated = cite(days(facts.cure), "termination")

    # rule 9: the amendment wins when it is in the fixture
    a = facts.amendment
    if a and "amendment" in rendered:
        if a.field == "margin_percent" and isinstance(a.new_value, Decimal):
            margin = cite(a.new_value, "amendment")
        elif isinstance(a.new_value, Duration):
            if a.field == "payment_days":
                payment = cite(a.new_value.in_days(), "amendment")
            elif a.field == "convenience_notice":
                notice = cite(a.new_value.in_days(), "amendment")

    return ScalarTerms(
        effective_date=effective,
        end_date=end,
        term_months=term,
        invoice_day_of_month=invoice_day,
        payment_terms_days=payment,
        termination_notice_days=notice,
        material_breach_cure_days=cure,
        auto_renewal=auto_renewal,
        service_margin_percent=margin,
    )
