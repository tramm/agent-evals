"""python -m evals.qa.run --system {gold,full,rag,agent} [--trials N] [--workers N] [--split dev]
python -m evals.qa.run --report runs/qa_rag/<ts>.jsonl
"""

import argparse
import json
import logging
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from ..costs import cost_lines
from ..env import check_retired, labelled, load_env
from ..runtime import spend_capped
from ..telemetry_setup import install_from_env
from .retrieval import load_corpus
from .schema import Evidence, QARecord, QAResponse
from .score import QAVerdict, cited_gold, load_questions, overlap, recall, verdict
from .systems import SYSTEMS, QASystem

SYNTHETIC = Path(__file__).parents[1] / "synthetic"  # src/evals/synthetic
QA_PATH = SYNTHETIC / "qa.jsonl"
CORPUS_GOLDEN = SYNTHETIC / "golden.jsonl"
RUN_PATH = Path(__file__).parents[1] / "runs"  # src/evals/runs


@dataclass(frozen=True)
class QARunRecord:
    case_id: str
    trial: int
    system_id: str
    response: QAResponse | None
    retrieved: list[Evidence]
    elapsed_s: float
    failure: str | None = None
    tokens: int | None = None  # input + output, where the system reports them
    agent_run_id: str | None = None  # agents-runtime run, its log under runs/evals/
    cached_tokens: int | None = None  # from the run's log (tether runtime)
    model_calls: int | None = None
    model_time_s: float | None = None
    tool_calls: dict[str, int] | None = None  # per contract tool (agentic systems)
    cache_write_tokens: int | None = None  # input tokens written to the cache (Anthropic)

    def line(self) -> str:
        return json.dumps(
            {
                "case_id": self.case_id,
                "trial": self.trial,
                "system_id": self.system_id,
                "response": self.response.model_dump(mode="json")
                if self.response
                else None,
                "retrieved": [e.model_dump() for e in self.retrieved],
                "elapsed_s": self.elapsed_s,
                "failure": self.failure,
                "tokens": self.tokens,
                "agent_run_id": self.agent_run_id,
                "cached_tokens": self.cached_tokens,
                "model_calls": self.model_calls,
                "model_time_s": self.model_time_s,
                "tool_calls": self.tool_calls,
                "cache_write_tokens": self.cache_write_tokens,
            }
        )


def load_records(*paths: Path) -> list[QARunRecord]:
    """Records from one or more run files. A later record only fills a gap: it replaces an
    incomplete run of the same system for the same question and trial, never a completed
    one, and never another system's run."""
    merged: dict[tuple[str, str, int], QARunRecord] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = json.loads(line)
            response = (
                QAResponse.model_validate(raw["response"]) if raw["response"] else None
            )
            retrieved = [Evidence.model_validate(e) for e in raw["retrieved"]]
            record = QARunRecord(
                raw["case_id"],
                raw["trial"],
                raw["system_id"],
                response,
                retrieved,
                raw["elapsed_s"],
                raw.get("failure"),
                raw.get("tokens"),
                raw.get("agent_run_id"),
                raw.get("cached_tokens"),
                raw.get("model_calls"),
                raw.get("model_time_s"),
                raw.get("tool_calls"),
                raw.get("cache_write_tokens"),
            )
            key = (record.system_id, record.case_id, record.trial)
            if key not in merged or merged[key].response is None:
                merged[key] = record
    return list(merged.values())


def run(
    system: QASystem,
    cases: list[QARecord],
    trials: int,
    workers: int,
    out_dir: Path = RUN_PATH,
) -> tuple[list[QARunRecord], Path]:
    """Each record is on disk as soon as its trial ends."""
    folder = out_dir / system.id
    folder.mkdir(parents=True, exist_ok=True)
    # Seconds plus process id: runs started in the same second get their own file.
    path = folder / f"{int(time.time())}-{os.getpid()}.jsonl"
    lock = threading.Lock()
    records: list[QARunRecord] = []
    capped = threading.Event()  # a spend cap: no new trials (in-flight ones finish)

    def trial(job: tuple[QARecord, int]) -> None:
        if capped.is_set():
            return
        case, number = job
        start = time.perf_counter()
        result = system.run(case)
        record = QARunRecord(
            case.id,
            number,
            system.id,
            result.response,
            result.retrieved,
            time.perf_counter() - start,
            result.failure,
            result.tokens,
            result.agent_run_id,
            result.cached_tokens,
            result.model_calls,
            result.model_time_s,
            result.tool_calls,
            result.cache_write_tokens,
        )
        with lock, open(path, "a", encoding="utf-8") as file:
            file.write(record.line() + "\n")
            records.append(record)
        if spend_capped(record.failure):
            capped.set()

    jobs = [(c, t) for c in cases for t in range(1, trials + 1)]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(trial, jobs))
    if capped.is_set():
        print(f"stopped: the provider's spend cap was reached; {len(records)} of {len(jobs)} trials "
              f"recorded in {path}. Rerun when access resumes and merge the files with --report.",
              file=sys.stderr)
    return records, path


def mean(values: list[float]) -> str:
    return f"{sum(values) / len(values):.3f}" if values else "  –  "


# One letter per run in the per-question table; "I" is an incomplete run.
MARKS = {v: v.value[0].upper() for v in QAVerdict}


def report(cases: list[QARecord], records: list[QARunRecord]) -> str:
    by_id = {c.id: c for c in cases}
    rows = [(by_id[r.case_id], r) for r in records if r.case_id in by_id]
    done = [(c, r) for c, r in rows if r.response is not None]
    verdicts = {
        (c.id, r.trial): verdict(c.expected, r.response.answer)
        for c, r in done
        if r.response
    }
    systems = sorted({r.system_id for _, r in rows})
    lines = [
        (
            f"system {', '.join(systems)}: {len(cases)} questions, {len(rows)} runs, "
            f"{len(rows) - len(done)} incomplete"
        ),
    ]

    def block(
        title: str, groups: dict[str, list[tuple[QARecord, QARunRecord]]]
    ) -> None:
        # accuracy: completed runs only; all runs: an incomplete run counts as wrong
        lines.append(
            f"\n{title:<22} accuracy  all runs  retrieval  cited   runs  incomplete"
        )
        for name in sorted(groups):
            group = groups[name]
            acc = [
                float(verdicts[(c.id, r.trial)] == QAVerdict.Correct)
                for c, r in group
                if (c.id, r.trial) in verdicts
            ]
            ret = [
                x
                for c, r in group
                if (x := recall(c.evidence, r.retrieved)) is not None
            ]
            cit = [
                float(x)
                for c, r in group
                if r.response
                and (x := cited_gold(c.evidence, r.response.evidence)) is not None
            ]
            every = acc + [0.0] * (len(group) - len(acc))
            lines.append(
                f"  {name:<20} {mean(acc):>8}  {mean(every):>8}  {mean(ret):>9}"
                f"  {mean(cit):>5}  {len(group):>5}  {len(group) - len(acc):>10}"
            )

    block("overall", {"all": rows})
    by_type: dict[str, list[tuple[QARecord, QARunRecord]]] = defaultdict(list)
    by_split: dict[str, list[tuple[QARecord, QARunRecord]]] = defaultdict(list)
    for c, r in rows:
        by_type[c.qtype].append((c, r))
        by_split[c.tags[-1]].append((c, r))
    block("by question type", by_type)
    block("by split", by_split)
    by_trial: dict[str, list[tuple[QARecord, QARunRecord]]] = defaultdict(list)
    for c, r in rows:
        by_trial[f"trial {r.trial}"].append((c, r))
    if len(by_trial) > 1:
        block("by trial", by_trial)

    counts = Counter(verdicts.values())
    lines.append(
        "\nverdicts: " + ", ".join(f"{v.value} {counts[v]}" for v in QAVerdict)
    )
    partial = [
        x
        for c, r in done
        if r.response and (x := overlap(c.expected, r.response.answer)) is not None
    ]
    if partial:
        lines.append(f"list answers, mean overlap with the gold set: {mean(partial)}")

    lines += question_lines(rows, verdicts)

    lines.append("\nfailures:")
    for c, r in done:
        v = verdicts[(c.id, r.trial)]
        if v != QAVerdict.Correct and r.response:
            got = r.response.answer.model_dump(mode="json")
            hit = recall(c.evidence, r.retrieved)
            lines.append(
                f"  {c.id} t{r.trial} [{c.qtype}] {v.value}: expected {c.expected.model_dump(mode='json')} "
                f"| got {got} | retrieval {hit if hit is not None else '–'}"
            )
            lines.append(f"      {c.question}")
    for c, r in rows:
        if r.response is None:
            lines.append(
                f"  {c.id} t{r.trial} incomplete: {r.failure or 'reason not recorded'}"
            )
    lines += cost_lines([r for _, r in rows])
    lines += tool_lines([r for _, r in rows])
    return "\n".join(lines)


def tool_lines(records: list[QARunRecord]) -> list[str]:
    """Mean calls per run of each contract tool, per system (runs that recorded them)."""
    by_system: dict[str, list[dict[str, int]]] = defaultdict(list)
    for r in records:
        if r.tool_calls is not None:
            by_system[r.system_id].append(r.tool_calls)
    if not by_system:
        return []
    tools = ("list_contracts", "search_contracts", "read_section")
    # As wide as the longest system id, so each value sits under its header.
    width = max([24, *(len(s) for s in by_system)])
    label = "tool calls per run"
    lines = [f"\n{label:<{width + 3}}runs  " + "  ".join(f"{t:>16}" for t in tools)]
    for system_id in sorted(by_system):
        runs = by_system[system_id]
        means = [sum(c.get(t, 0) for c in runs) / len(runs) for t in tools]
        lines.append(f"  {system_id:<{width}} {len(runs):>4}  " + "  ".join(f"{m:>16.1f}" for m in means))
    return lines


def question_lines(
    rows: list[tuple[QARecord, QARunRecord]],
    verdicts: dict[tuple[str, int], QAVerdict],
) -> list[str]:
    """How many trials each question got right, and every question not always right."""
    marks: dict[str, dict[int, str]] = defaultdict(dict)
    questions = {c.id: c for c, _ in rows}
    for c, r in rows:
        v = verdicts.get((c.id, r.trial))
        marks[c.id][r.trial] = MARKS[v] if v else "I"
    trials = max((len(t) for t in marks.values()), default=0)
    right = {q: sum(m == "C" for m in t.values()) for q, t in marks.items()}
    hist = Counter(right.values())
    lines = ["\nper question, trials correct   questions"]
    for k in range(trials, -1, -1):
        lines.append(f"  {k}/{trials:<26} {hist[k]:>9}  {'#' * hist[k]}")
    not_always = sorted((q for q in marks if right[q] < len(marks[q])), key=lambda q: (right[q], q))
    if not_always:
        legend = ", ".join(f"{m} {v.value}" for v, m in MARKS.items())
        lines.append(f"\nnot always correct ({legend}, I incomplete):")
        for q in not_always:
            t = marks[q]
            row = " ".join(t[i] for i in sorted(t))
            lines.append(f"  {q} [{questions[q].qtype:<16}] {row}")
    return lines


def main() -> None:
    load_env()
    check_retired()  # a retired eval switch stops the run
    # Retries, rate limits and failed runs show while the run is going.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m evals.qa.run")
    parser.add_argument("--system", choices=sorted(SYSTEMS))
    parser.add_argument(
        "--report",
        type=Path,
        nargs="+",
        help="report saved run files, merged; no model calls",
    )
    parser.add_argument("--questions", type=Path, default=QA_PATH)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--ids", help="comma-separated question ids")
    args = parser.parse_args()
    if bool(args.system) == bool(args.report):
        parser.error("give exactly one of --system and --report")

    cases = load_questions(args.questions)
    if args.split:
        cases = [c for c in cases if args.split in c.tags]
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c.id in wanted]
    if args.report:
        records = load_records(*args.report)
    else:
        telemetry = install_from_env()  # EVAL_TELEMETRY=1; else nothing
        try:
            system = SYSTEMS[args.system](load_corpus(CORPUS_GOLDEN))
            system = replace(system, id=labelled(system.id))
            records, path = run(system, cases, args.trials, args.workers)
        finally:
            if telemetry:
                telemetry.shutdown()
        print(f"run records: {path}")
    print(report(cases, records))


if __name__ == "__main__":
    main()
