"""What the runtime itself costs in an eval run (work plan Part 2, step 3).

    python -m evals.telemetry_report --spans <spans.jsonl> --records <run file> [--metrics <metrics.jsonl>]

Joins each `agent.run` span to its run record on `agent.run.id` = `agent_run_id`.
For each run span, its direct children are the actions: model calls (`chat …`),
tool calls (`execute_tool …`) and approval requests (`request_approval …`). What
the run span spends outside them is the runtime's own overhead: deriving the
state, appending to the log, building requests, the loop. Reported per system:
median and worst overhead, and overhead as a share of the run.

From the metrics file: `agent.derive.duration` and `agent.log.events`. No metric
carries the run id (by design), so these are distributions over all derives.

Reads files only; no model calls.
"""

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

KINDS = {"chat": "model", "execute_tool": "tool", "request_approval": "approval"}


@dataclass(frozen=True)
class RunTimes:
    run_id: str
    run_s: float
    model_s: float
    tool_s: float
    approval_s: float
    other_children_s: float

    @property
    def overhead_s(self) -> float:
        return self.run_s - self.model_s - self.tool_s - self.approval_s - self.other_children_s


def _seconds(span: dict[str, Any]) -> float:
    start = datetime.fromisoformat(span["start_time"])
    end = datetime.fromisoformat(span["end_time"])
    return (end - start).total_seconds()


def run_times(spans: list[dict[str, Any]]) -> dict[str, list[RunTimes]]:
    """Per agent.run.id, one RunTimes per run segment (a run resumed later has several)."""
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        if span.get("parent_id"):
            children[span["parent_id"]].append(span)
    out: dict[str, list[RunTimes]] = defaultdict(list)
    for span in spans:
        if span["name"] != "agent.run":
            continue
        run_id = span.get("attributes", {}).get("agent.run.id")
        if not run_id:
            continue
        by_kind: dict[str, float] = defaultdict(float)
        for child in children.get(span["context"]["span_id"], []):
            by_kind[KINDS.get(child["name"].split(" ", 1)[0], "other")] += _seconds(child)
        out[run_id].append(RunTimes(run_id, _seconds(span), by_kind["model"], by_kind["tool"],
                                    by_kind["approval"], by_kind["other"]))
    return out


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _ms(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    return f"{seconds * 1000:.3f} ms" if seconds < 0.001 else f"{seconds * 1000:.1f} ms"


def _count(value: float) -> str:
    return f"{value:,.0f}"


def runs_table(spans: list[dict[str, Any]], records: list[dict[str, Any]]) -> str:
    times = run_times(spans)
    joined: dict[str, list[RunTimes]] = defaultdict(list)
    unjoined_records = 0
    for record in records:
        run_id = record.get("agent_run_id")
        if not run_id:
            continue
        segments = times.get(run_id)
        if not segments:
            unjoined_records += 1
            continue
        joined[str(record.get("system_id", "?"))].extend(segments)
    record_ids = {r.get("agent_run_id") for r in records}
    unjoined_spans = sum(1 for run_id in times if run_id not in record_ids)

    lines = [
        (
            "| System | Run segments | Run, median | Model calls, median | Tools, median "
            "| Runtime overhead, median | worst | Overhead / run, median |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for system, segments in sorted(joined.items()):
        overhead = [s.overhead_s for s in segments]
        share = [s.overhead_s / s.run_s for s in segments if s.run_s > 0]
        lines.append(
            f"| {system} | {len(segments)} | {_ms(statistics.median(s.run_s for s in segments))} "
            f"| {_ms(statistics.median(s.model_s for s in segments))} "
            f"| {_ms(statistics.median(s.tool_s for s in segments))} "
            f"| {_ms(statistics.median(overhead))} | {_ms(max(overhead))} "
            f"| {statistics.median(share) * 100:.2f}% |"
        )
    lines.append("")
    lines.append(f"Records with a run id but no run span: {unjoined_records}. "
                 f"Run spans with no record: {unjoined_spans}.")
    return "\n".join(lines)


def _last_points(metrics: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """The last export's data point for a histogram (cumulative, so the last is the total)."""
    for export in reversed(metrics):
        for resource in export.get("resource_metrics", []):
            for scope in resource.get("scope_metrics", []):
                for metric in scope.get("metrics", []):
                    if metric.get("name") == name:
                        points = metric.get("data", {}).get("data_points", [])
                        if points:
                            return points[0]
    return None


def _bucket_median(point: dict[str, Any]) -> tuple[float, float]:
    """The bucket holding the median: (lower bound, upper bound)."""
    bounds: list[float] = [float(b) for b in point["explicit_bounds"]]
    counts: list[int] = [int(c) for c in point["bucket_counts"]]
    half = point["count"] / 2
    seen = 0
    for i, count in enumerate(counts):
        seen += count
        if seen >= half:
            low = bounds[i - 1] if i > 0 else 0.0
            high = bounds[i] if i < len(bounds) else float(point["max"])
            return low, high
    return bounds[-1], float(point["max"])


def metrics_table(metrics: list[dict[str, Any]]) -> str:
    lines = ["| Metric | Count | Mean | Median bucket | Min | Max |", "|---|---|---|---|---|---|"]
    for name, fmt in (("agent.derive.duration", _ms), ("agent.log.events", _count)):
        point = _last_points(metrics, name)
        if point is None or not point.get("count"):
            lines.append(f"| `{name}` | 0 | – | – | – | – |")
            continue
        low, high = _bucket_median(point)
        lines.append(
            f"| `{name}` | {point['count']:,} | {fmt(point['sum'] / point['count'])} "
            f"| {fmt(low)} to {fmt(high)} | {fmt(point['min'])} | {fmt(point['max'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.telemetry_report")
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    spans = _jsonl(args.spans)
    records = [r for path in args.records for r in _jsonl(path)]
    print(f"Spans: {args.spans}. Records: {', '.join(str(p) for p in args.records)}.\n")
    print(runs_table(spans, records))
    if args.metrics:
        print()
        print(metrics_table(_jsonl(args.metrics)))


if __name__ == "__main__":
    main()
