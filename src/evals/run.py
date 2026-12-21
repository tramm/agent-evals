import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .analyze import format_report
from .cases import DEFAULT_GOLDEN, Case, load_cases
from .env import labelled, load_env
from .runtime import spend_capped
from .scalars.schema import ScalarTerms, Verdict
from .scalars.score import FieldOutcome, score
from .systems import System, SystemFactory
from .telemetry_setup import install_from_env

RUN_PATH = Path(__file__).parent / "runs"  # src/evals/runs


@dataclass(frozen=True)
class RunRecord:
    case_id: str
    trial: int
    system_id: str
    output: ScalarTerms | None  # None = run did not complete
    elapsed_s: float
    failure: str | None = None  # why it did not complete, where the system says
    tokens: int | None = None  # input + output, where the system reports them
    agent_run_id: str | None = None  # agents-runtime run, its log under runs/evals/
    cached_tokens: int | None = None  # from the run's log (tether runtime)
    model_calls: int | None = None
    model_time_s: float | None = None


@dataclass(frozen=True)
class FieldReport:
    field: str
    counts: dict[Verdict, int]  # every verdict present, zeros included
    scored: int  # sum of counts
    accuracy: float  # counts[CORRECT] / scored


@dataclass(frozen=True)
class Report:
    system_id: str
    cases: int
    trials: int
    records: int  # cases * trials
    incomplete: int  # records with output=None, not scored
    fields: dict[str, FieldReport]

    @property
    def accuracy(self) -> float:  # mean of per-field accuracy
        if not self.fields:
            return 0.0
        return sum(f.accuracy for f in self.fields.values()) / len(self.fields)

    @property
    def accuracy_all_runs(self) -> float:
        """As accuracy, with an incomplete run counted wrong on every field."""
        if not self.fields:
            return 0.0
        per_field = [
            f.counts[Verdict.Correct] / total
            if (total := f.scored + self.incomplete)
            else 0.0
            for f in self.fields.values()
        ]
        return sum(per_field) / len(per_field)


def record_line(record: RunRecord) -> str:
    output = record.output.model_dump(mode="json") if record.output else None
    return json.dumps(asdict(record) | {"output": output})


def load_records(path: Path) -> list[RunRecord]:
    records: list[RunRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        output = ScalarTerms.model_validate(raw["output"]) if raw["output"] else None
        records.append(
            RunRecord(
                raw["case_id"],
                raw["trial"],
                raw["system_id"],
                output,
                raw["elapsed_s"],
                raw.get("failure"),
                raw.get("tokens"),
                raw.get("agent_run_id"),
                raw.get("cached_tokens"),
                raw.get("model_calls"),
                raw.get("model_time_s"),
            )
        )
    return records


def run(
    system: System,
    cases: list[Case],
    num_trials: int,
    workers: int = 1,
    out_dir: Path = RUN_PATH,
) -> tuple[list[RunRecord], Path]:
    """Each record is on disk as soon as its trial ends, so a failed run keeps what it did."""
    folder = out_dir / system.id
    folder.mkdir(parents=True, exist_ok=True)
    # Seconds plus process id: runs started in the same second get their own file.
    path = folder / f"{int(time.time())}-{os.getpid()}.jsonl"
    lock = threading.Lock()
    records: list[RunRecord] = []
    capped = threading.Event()  # a spend cap: no new trials (in-flight ones finish)

    def trial(job: tuple[Case, int]) -> None:
        if capped.is_set():
            return
        case, number = job
        start = time.perf_counter()
        result = system.run(case)
        elapsed = time.perf_counter() - start
        if result is None or isinstance(result, ScalarTerms):
            record = RunRecord(case.id, number, system.id, result, elapsed)
        else:
            record = RunRecord(
                case.id,
                number,
                system.id,
                result.output,
                elapsed,
                result.failure,
                result.tokens,
                result.agent_run_id,
                result.cached_tokens,
                result.model_calls,
                result.model_time_s,
            )
        with lock, open(path, "a", encoding="utf-8") as file:
            file.write(record_line(record) + "\n")
            records.append(record)
        if spend_capped(record.failure):
            capped.set()

    jobs = [(c, t) for c in cases for t in range(1, num_trials + 1)]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(trial, jobs))
    if capped.is_set():
        print(f"stopped: the provider's spend cap was reached; {len(records)} of {len(jobs)} trials "
              f"recorded in {path}. Rerun when access resumes.", file=sys.stderr)
    return records, path


def report(cases: list[Case], runs: list[RunRecord]) -> Report:
    case_dict: dict[str, Case] = {case.id: case for case in cases}
    field_outcomes: dict[str, list[FieldOutcome[Any]]] = {
        field: [] for field in ScalarTerms.model_fields
    }
    incomplete = 0
    for record in runs:
        if record.output is None:
            incomplete += 1
            continue
        run_score = score(case_dict[record.case_id].expected, record.output)
        for field, outcome in run_score.items():
            field_outcomes[field].append(outcome)

    field_reports: dict[str, FieldReport] = {}
    for field, outcomes in field_outcomes.items():
        counts: dict[Verdict, int] = {v: 0 for v in Verdict}
        for outcome in outcomes:
            counts[outcome.verdict] += 1
        scored = len(outcomes)
        accuracy = counts[Verdict.Correct] / scored if scored else 0.0
        field_reports[field] = FieldReport(field, counts, scored, accuracy)

    system_ids = {record.system_id for record in runs}
    return Report(
        system_id=", ".join(sorted(system_ids)),
        cases=len(cases),
        trials=max((record.trial for record in runs), default=0),
        records=len(runs),
        incomplete=incomplete,
        fields=field_reports,
    )


def main() -> None:
    load_env()
    # Retries, rate limits and failed runs show while the run is going.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument("suite", choices=["scalars"])
    parser.add_argument(
        "--system", choices=["reference", "null", "agent", "strands", "langgraph"]
    )
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--golden", type=Path, default=DEFAULT_GOLDEN,
        help="cases file (default: the synthetic corpus, src/evals/synthetic/golden.jsonl)",
    )
    parser.add_argument(
        "--report", type=Path, help="report a saved run; no model calls"
    )
    args = parser.parse_args()
    if bool(args.system) == bool(args.report):
        parser.error("give exactly one of --system and --report")

    cases = load_cases(args.golden)
    if args.report:
        records = load_records(args.report)
    else:
        telemetry = install_from_env()  # EVAL_TELEMETRY=1; else nothing
        try:
            system = SystemFactory().get_system_by_name(args.system)
            assert system is not None
            system = replace(system, id=labelled(system.id))
            records, path = run(system, cases, args.trials, args.workers)
        finally:
            if telemetry:
                telemetry.shutdown()
        print(f"run records: {path}")
    print(format_report(cases, records, report(cases, records)))


if __name__ == "__main__":
    main()
