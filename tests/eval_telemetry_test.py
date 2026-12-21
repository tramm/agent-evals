"""EVAL_TELEMETRY=1: spans and metrics of the `tether` scope as JSON lines.

The global provider can be set once per process (tests/unit/test_telemetry.py
sets one), so these use the providers `configure` returns and emit under the
library's scope name directly.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace

from evals import telemetry_setup
from evals.telemetry_setup import DERIVE_BUCKETS, SCOPE, configure, install_from_env


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_spans_of_the_agents_scope_only_reach_the_file_on_shutdown(tmp_path: Path):
    telemetry = configure(tmp_path, "t1")  # batching, as the runners use
    tracer = telemetry.tracer_provider.get_tracer(SCOPE)
    with (
        tracer.start_as_current_span("agent.run", attributes={"agent.run.id": "1.0_a"}),
        tracer.start_as_current_span("chat gpt-5.6-luna"),
    ):
        pass
    with telemetry.tracer_provider.get_tracer("strands.telemetry.tracer").start_as_current_span("invoke_agent"):
        pass
    telemetry.shutdown()

    spans = lines(telemetry.spans_path)
    assert sorted(str(s["name"]) for s in spans) == ["agent.run", "chat gpt-5.6-luna"]
    run = next(s for s in spans if s["name"] == "agent.run")
    assert run["attributes"] == {"agent.run.id": "1.0_a"}


def test_metrics_keep_the_agents_scope_with_millisecond_buckets(tmp_path: Path):
    telemetry = configure(tmp_path, "t2")
    telemetry.meter_provider.get_meter(SCOPE).create_histogram("agent.derive.duration", unit="s").record(0.0003)
    telemetry.meter_provider.get_meter("strands").create_counter("strands.calls").add(1)
    telemetry.shutdown()

    [export] = lines(telemetry.metrics_path)
    scopes: list[dict[str, Any]] = [s for r in export["resource_metrics"] for s in r["scope_metrics"]]
    assert [s["scope"]["name"] for s in scopes] == [SCOPE]
    metric: dict[str, Any] = scopes[0]["metrics"][0]
    assert len(scopes[0]["metrics"]) == 1 and metric["name"] == "agent.derive.duration"
    point: dict[str, Any] = metric["data"]["data_points"][0]
    assert tuple(point["explicit_bounds"]) == DERIVE_BUCKETS
    assert point["count"] == 1 and point["bucket_counts"][2] == 1  # 0.2 ms < 0.3 ms <= 0.5 ms


def test_shutdown_twice_is_safe(tmp_path: Path):
    telemetry = configure(tmp_path, "t3")
    telemetry.shutdown()
    telemetry.shutdown()


def test_without_the_flag_nothing_is_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("EVAL_TELEMETRY", raising=False)
    monkeypatch.setenv("EVAL_LOGS_DIR", str(tmp_path))
    before = trace.get_tracer_provider()
    assert install_from_env() is None
    assert trace.get_tracer_provider() is before
    assert not (tmp_path / "telemetry").exists()


def test_with_the_flag_files_go_under_the_eval_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("EVAL_TELEMETRY", "1")
    monkeypatch.setenv("EVAL_LOGS_DIR", str(tmp_path))
    installed: list[object] = []
    at_exit: list[object] = []
    # Do not replace this test process's global providers; record the calls instead.
    monkeypatch.setattr(telemetry_setup.trace, "set_tracer_provider", installed.append)
    monkeypatch.setattr(telemetry_setup.metrics, "set_meter_provider", installed.append)
    monkeypatch.setattr(telemetry_setup.atexit, "register", at_exit.append)  # the SDK registers its own too
    telemetry = install_from_env()
    assert telemetry is not None
    try:
        assert telemetry.spans_path.parent == tmp_path / "telemetry"
        assert installed == [telemetry.tracer_provider, telemetry.meter_provider]
        assert telemetry.shutdown in at_exit
    finally:
        telemetry.shutdown()
