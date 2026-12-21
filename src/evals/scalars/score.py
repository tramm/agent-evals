from dataclasses import dataclass
from typing import Any, assert_never

from .schema import Cited, NotStated, ScalarTerms, Verdict


@dataclass
class FieldOutcome[T]:
    verdict: Verdict
    expected: Cited[T] | NotStated
    actual: Cited[T] | NotStated


def is_same_section(actual: str, expected: str) -> bool:
    return " ".join(actual.casefold().split()) == " ".join(expected.casefold().split())


def score_field[T](
    expected: Cited[T] | NotStated, actual: Cited[T] | NotStated
) -> Verdict:
    pair = (expected, actual)
    match pair:
        case (Cited() as e, Cited() as a):
            if a.value == e.value:
                if is_same_section(a.section, e.section):
                    return Verdict.Correct
                else:
                    return Verdict.WrongCitation
            else:
                return Verdict.Wrong
        case (Cited(), NotStated()):
            return Verdict.Missed
        case (NotStated(), Cited()):
            return Verdict.Hallucinated
        case (NotStated(), NotStated()):
            return Verdict.Correct
        case _ as unknown:
            assert_never(unknown)


def score(expected: ScalarTerms, actual: ScalarTerms) -> dict[str, FieldOutcome[Any]]:
    result: dict[str, FieldOutcome[Any]] = {}
    for field in ScalarTerms.model_fields:
        exp_field = vars(expected)[field]
        actual_field = vars(actual)[field]
        verdict = score_field(exp_field, actual_field)
        result[field] = FieldOutcome(verdict, exp_field, actual_field)
    return result
