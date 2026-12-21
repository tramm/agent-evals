import json
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from evals.cases import Case, CaseLoadError, load_cases
from evals.run import RunRecord, report
from evals.scalars.schema import Cited, NotStated, ScalarTerms
from evals.scalars.score import Verdict, score
from evals.systems import run_null

# One scalar case, ifm-0003 from the synthetic corpus (its fixture path points there).
ONE_CASE = Path(__file__).parent / "fixtures" / "scalars" / "golden.jsonl"


@pytest.fixture
def golden_eval() -> dict[str, Any]:
    (case,) = load_cases(ONE_CASE)
    return case.expected.model_dump(mode="json")


def roundtrip[M: BaseModel](m: M) -> M:
    return type(m).model_validate_json(m.model_dump_json())


def test_cited_date_roundtrip() -> None:
    m = Cited[date](value=date(2025, 8, 11), section="3")
    assert roundtrip(m) == m


def test_cited_decimal_roundtrip() -> None:
    m = Cited[Decimal](value=Decimal("6.0"), section="Annexure 1")
    assert roundtrip(m) == m


def test_not_stated_roundtrip() -> None:
    m = NotStated(kind="not_stated")
    assert roundtrip(m) == m


def test_cited_json_is_not_not_stated() -> None:
    with pytest.raises(ValidationError):
        NotStated.model_validate_json('{"value": 45, "section": "3"}')


def test_golden_eval(golden_eval: str):
    golden = ScalarTerms.model_validate(golden_eval)
    same_score = score(golden, golden)
    for field in same_score:
        assert same_score[field].verdict == Verdict.Correct


def test_one_wrong_value(golden_eval: str):

    golden = ScalarTerms.model_validate(golden_eval)
    actual = golden.model_copy(deep=True)
    if isinstance(actual.effective_date, Cited):
        actual.effective_date.value = date(2026, 1, 1)
        print(golden, actual)
        same_score = score(golden, actual)
        num_fields = len(ScalarTerms.model_fields)
        num_wrong = 0
        num_correct = 0
        for field in same_score:
            if same_score[field].verdict == Verdict.Correct:
                num_correct += 1
            if same_score[field].verdict == Verdict.Wrong:
                num_wrong += 1

        assert num_wrong == 1 and num_correct + 1 == num_fields
    else:
        assert False


def test_not_stated(golden_eval: str):

    golden = ScalarTerms.model_validate(golden_eval)
    actuals_json = {}
    for field in ScalarTerms.model_fields:
        actuals_json[field] = {"kind": "not_stated"}
    actual = ScalarTerms.model_validate(actuals_json)
    print(golden, actual)
    same_score = score(golden, actual)
    num_fields = len(ScalarTerms.model_fields)
    num_missed = 0
    num_correct = 0
    for field in same_score:
        if same_score[field].verdict == Verdict.Correct:
            num_correct += 1
        if same_score[field].verdict == Verdict.Missed:
            num_missed += 1

    assert num_correct == 1 and num_missed == num_fields - 1


def test_hallucinated(golden_eval: str):

    golden = ScalarTerms.model_validate(golden_eval)
    actual = golden.model_copy(deep=True)
    actual.material_breach_cure_days = Cited(value=7, section="Annexure -II")
    print(golden, actual)
    same_score = score(golden, actual)
    # num_fields = len(ScalarTerms.model_fields)
    num_hallucinated = 0
    for field in same_score:
        if same_score[field].verdict == Verdict.Hallucinated:
            num_hallucinated += 1
    assert num_hallucinated == 1


def test_wrong_citation(golden_eval: str):

    golden = ScalarTerms.model_validate(golden_eval)
    actual = golden.model_copy(deep=True)
    actual.termination_notice_days = Cited(value=30, section="wrong section")
    print(golden, actual)
    same_score = score(golden, actual)
    # num_fields = len(ScalarTerms.model_fields)
    num_wrong_citation = 0
    for field in same_score:
        if same_score[field].verdict == Verdict.WrongCitation:
            num_wrong_citation += 1
    assert num_wrong_citation == 1


def test_wrong_value(golden_eval: str):

    golden = ScalarTerms.model_validate(golden_eval)
    actual = golden.model_copy(deep=True)
    actual.termination_notice_days = Cited(value=25, section="Termination")
    print(golden, actual)
    same_score = score(golden, actual)
    # num_fields = len(ScalarTerms.model_fields)
    num_wrong_value = 0
    for field in same_score:
        if same_score[field].verdict == Verdict.Wrong:
            num_wrong_value += 1
    assert num_wrong_value == 1


def records_for(
    cases: list[Case], system_id: str, run_case: Callable[[Case], ScalarTerms | None]
) -> list[RunRecord]:
    return [RunRecord(c.id, 1, system_id, run_case(c), 0.0) for c in cases]


def test_reference_scores_one() -> None:
    cases = load_cases(ONE_CASE)
    r = report(cases, records_for(cases, "ref", lambda c: c.expected))
    assert r.incomplete == 0
    assert all(f.accuracy == 1.0 for f in r.fields.values())
    assert r.accuracy == 1.0


def test_null_scores_floor() -> None:
    cases = load_cases(ONE_CASE)
    r = report(cases, records_for(cases, "null", run_null))
    # ifm-0003 has one NotStated field (material_breach_cure_days) out of 9
    assert r.accuracy == pytest.approx(1 / 9)


def test_incomplete_not_scored() -> None:
    cases = load_cases(ONE_CASE)
    r = report(cases, records_for(cases, "none", lambda c: None))
    assert r.incomplete == 1
    assert all(f.scored == 0 for f in r.fields.values())


def write_golden(tmp_path: Path, *lines: dict[str, Any]) -> Path:
    golden = tmp_path / "golden.jsonl"
    golden.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return golden


def golden_line(id: str, fixture: str) -> dict[str, Any]:
    (case,) = load_cases(ONE_CASE)
    return {
        "id": id,
        "fixture": fixture,
        "tags": [],
        "expected": case.expected.model_dump(mode="json"),
    }


def test_load_cases_resolves_fixture_relative_to_golden(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("x")
    (case,) = load_cases(write_golden(tmp_path, golden_line("a", "doc.md")))
    assert case.fixture == (tmp_path / "doc.md").resolve()


def test_load_cases_rejects_duplicate_id(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("x")
    line = golden_line("a", "doc.md")
    with pytest.raises(CaseLoadError, match="duplicate"):
        load_cases(write_golden(tmp_path, line, line))


def test_load_cases_rejects_missing_fixture(tmp_path: Path) -> None:
    with pytest.raises(CaseLoadError, match="missing fixture"):
        load_cases(write_golden(tmp_path, golden_line("a", "nope.md")))


def test_load_cases_rejects_invalid_line(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("x")
    line = golden_line("a", "doc.md") | {"extra": 1}
    with pytest.raises(CaseLoadError, match="invalid"):
        load_cases(write_golden(tmp_path, line))
