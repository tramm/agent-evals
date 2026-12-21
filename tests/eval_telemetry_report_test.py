"""The telemetry report: runtime overhead per run from spans, joined to run records."""

from typing import Any

from evals.telemetry_report import metrics_table, run_times, runs_table


def span(name: str, span_id: str, start: float, end: float, parent: str | None = None, **attributes: Any) -> dict[str, Any]:
    def at(seconds: float) -> str:
        return f"2026-11-30T10:00:{seconds:09.6f}Z"

    return {"name": name, "context": {"span_id": span_id}, "parent_id": parent,
            "start_time": at(start), "end_time": at(end), "attributes": attributes}


SPANS = [
    span("agent.run", "r1", 0.0, 2.0, None, **{"agent.run.id": "1.0_a"}),
    span("chat gpt-5.6-luna", "c1", 0.1, 1.1, "r1"),
    span("execute_tool find_documents", "t1", 1.2, 1.5, "r1"),
    span("chat gpt-5.6-luna", "c2", 1.55, 1.95, "r1"),
    span("agent.run", "r2", 0.0, 1.0, None, **{"agent.run.id": "1.0_orphan"}),
]


def test_overhead_is_the_run_span_outside_its_actions():
    [times] = run_times(SPANS)["1.0_a"]
    assert round(times.model_s, 6) == 1.4
    assert round(times.tool_s, 6) == 0.3
    assert round(times.overhead_s, 6) == 0.3  # 2.0 - 1.4 - 0.3


def test_runs_join_records_and_count_what_did_not_join():
    records = [
        {"system_id": "qa_agent@gpt-5.6-luna", "agent_run_id": "1.0_a"},
        {"system_id": "qa_agent@gpt-5.6-luna", "agent_run_id": "1.0_missing"},
        {"system_id": "qa_rag", "agent_run_id": None},
    ]
    table = runs_table(SPANS, records)
    row = next(line for line in table.splitlines() if line.startswith("| qa_agent"))
    assert "| 1 |" in row and "300.0 ms" in row and "15.00%" in row
    assert "no run span: 1" in table and "with no record: 1" in table


def test_metrics_give_the_median_bucket():
    point = {"count": 4, "sum": 0.0012, "min": 0.0001, "max": 0.0006,
             "explicit_bounds": [0.0001, 0.0002, 0.0005, 0.001], "bucket_counts": [1, 1, 1, 1, 0]}
    export = {"resource_metrics": [{"scope_metrics": [{"scope": {"name": "tether"}, "metrics": [
        {"name": "agent.derive.duration", "data": {"data_points": [point]}}]}]}]}
    table = metrics_table([export])
    row = next(line for line in table.splitlines() if "agent.derive.duration" in line)
    assert "| 4 | 0.300 ms | 0.100 ms to 0.200 ms | 0.100 ms | 0.600 ms |" in row
    assert "`agent.log.events` | 0 |" in table
