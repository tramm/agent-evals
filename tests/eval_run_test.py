from pathlib import Path

import pytest

from evals.analyze import format_report, outcomes, targeted
from evals.cases import Case
from evals.run import RunRecord, load_records, report, run
from evals.scalars.schema import Cited, NotStated, ScalarTerms
from evals.systems import System, run_null

FIELDS = tuple(ScalarTerms.model_fields)


def terms() -> ScalarTerms:
    values: dict[str, object] = {f: NotStated(kind="not_stated") for f in FIELDS}
    values["auto_renewal"] = Cited[bool](value=False, section="Clause 1")
    values["term_months"] = Cited[int](value=12, section="Clause 1")
    return ScalarTerms.model_validate(values)


def case(id: str = "a", tags: tuple[str, ...] = ("negation", "dev")) -> Case:
    return Case(id, Path("x.md"), tags, terms())


def test_run_writes_every_trial_and_rescoring_matches(tmp_path: Path) -> None:
    system = System("stub", {}, lambda c: c.expected)
    cases = [case("a"), case("b")]
    records, path = run(system, cases, 3, workers=2, out_dir=tmp_path)
    assert len(path.read_text().splitlines()) == 6

    def key(r: RunRecord) -> tuple[str, int]:
        return r.case_id, r.trial

    assert sorted(load_records(path), key=key) == sorted(records, key=key)
    assert (
        report(cases, load_records(path)).accuracy
        == report(cases, records).accuracy
        == 1.0
    )


def test_incomplete_output_round_trips(tmp_path: Path) -> None:
    system = System("stub", {}, lambda c: None)
    _, path = run(system, [case()], 1, out_dir=tmp_path)
    assert load_records(path)[0].output is None


def test_finished_records_survive_a_crash(tmp_path: Path) -> None:
    def flaky(c: Case) -> ScalarTerms:
        if c.id == "b":
            raise RuntimeError("boom")
        return c.expected

    with pytest.raises(RuntimeError):
        run(System("stub", {}, flaky), [case("a"), case("b")], 1, out_dir=tmp_path)
    (path,) = (tmp_path / "stub").glob("*.jsonl")
    assert [r.case_id for r in load_records(path)] == ["a"]


def test_targeted_narrows_a_tag_to_its_field() -> None:
    c = case()
    rows = outcomes([c], [RunRecord(c.id, 1, "s", run_null(c), 0.0)])
    assert {o.field for o in targeted(rows, "negation")} == {"auto_renewal"}
    assert len(targeted(rows, "baseline")) == 0  # not carried by this case


def test_report_lists_failures_and_value_accuracy() -> None:
    c = case()
    wrong = c.expected.model_copy(
        update={"term_months": Cited[int](value=12, section="Clause 9")}
    )
    records = [RunRecord(c.id, 1, "s", wrong, 0.0)]
    text = format_report([c], records, report([c], records))
    assert "wrong_citation" in text
    assert "value only:                  1.000" in text


def test_all_runs_accuracy_counts_an_incomplete_run_as_wrong() -> None:
    c = case()
    records = [RunRecord(c.id, 1, "s", c.expected, 0.0), RunRecord(c.id, 2, "s", None, 0.0)]
    summary = report([c], records)
    assert summary.accuracy == 1.0  # completed runs only
    assert summary.accuracy_all_runs == 0.5
    assert "all runs:            0.500" in format_report([c], records, summary)
