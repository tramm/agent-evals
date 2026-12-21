"""Typed answers for the cross-contract question set (docs/qa_suite.md)."""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..types import IsoDate


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Days(_Strict):
    kind: Literal["days"]
    value: int


class Months(_Strict):
    kind: Literal["months"]
    value: int


class OnDate(_Strict):
    kind: Literal["date"]
    value: IsoDate


class Percent(_Strict):
    kind: Literal["percent"]
    value: Decimal


class YesNo(_Strict):
    kind: Literal["yes_no"]
    value: bool


class Documents(_Strict):
    kind: Literal["documents"]
    value: list[str] = Field(description="document ids, e.g. ifm-0007")


class NotFound(_Strict):
    kind: Literal["not_found"]


Answer = Annotated[
    Days | Months | OnDate | Percent | YesNo | Documents | NotFound,
    Field(discriminator="kind"),
]


class Evidence(_Strict):
    doc_id: str
    section: str


class QAResponse(_Strict):
    """What a system returns: the answer and the sections it rests on."""

    answer: Answer
    evidence: list[Evidence]


class QARecord(_Strict):
    """One qa.jsonl line."""

    id: str
    question: str
    qtype: str
    tags: list[str]
    documents: list[str]
    expected: Answer
    evidence: list[Evidence]
