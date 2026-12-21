# from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..types import IsoDate


class Cited[T](BaseModel):
    value: T
    section: str
    model_config = ConfigDict(extra="forbid")


class NotStated(BaseModel):
    kind: Literal["not_stated"]
    model_config = ConfigDict(extra="forbid")


class ScalarTerms(BaseModel):
    effective_date: Cited[IsoDate] | NotStated
    end_date: Cited[IsoDate] | NotStated
    term_months: Cited[int] | NotStated
    invoice_day_of_month: Cited[int] | NotStated
    payment_terms_days: Cited[int] | NotStated
    termination_notice_days: Cited[int] | NotStated
    material_breach_cure_days: Cited[int] | NotStated
    auto_renewal: Cited[bool] | NotStated
    service_margin_percent: Cited[Decimal] | NotStated


class Verdict(StrEnum):
    Correct = "correct"
    Wrong = "wrong"
    Missed = "missed"
    Hallucinated = "hallucinated"
    WrongCitation = "wrong_citation"
