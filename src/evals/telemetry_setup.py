"""Telemetry for an eval run: EVAL_TELEMETRY=1 exports this runtime's spans and
metrics as JSON lines, one file each, under `<eval logs>/telemetry/`
(`runs/evals/telemetry/`, or `$EVAL_LOGS_DIR/telemetry/`).

The library only emits through the OpenTelemetry API (https://github.com/tramm/tether, docs/telemetry.md); this
is the application side that installs an SDK. Only the `tether` scope is kept:
Strands picks up the global tracer provider by itself, and framework telemetry
is not part of this measurement.

Histogram views set bucket boundaries that fit what is measured: the SDK's
defaults are whole seconds, where every `agent.derive.duration` (milliseconds)
would land in the first bucket.

Without the flag nothing is installed and nothing changes.
"""

import atexit
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Literal

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    MetricExporter,
    MetricExportResult,
    MetricsData,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from .runtime import eval_logs

SCOPE = "tether"  # the library's tracer and meter name (src/tether/telemetry.py)

# Seconds: 0.1 ms to 5 s.
DERIVE_BUCKETS = (
    0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
)
# Events replayed per derive.
EVENT_BUCKETS = (5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000)

Processor = Literal["batch", "simple"]


class JsonLinesSpanExporter(SpanExporter):
    """One span per line, `tether` scope only."""

    def __init__(self, out: IO[str]) -> None:
        self.out = out

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            scope = span.instrumentation_scope
            if scope is not None and scope.name == SCOPE:
                self.out.write(span.to_json(indent=None) + "\n")
        self.out.flush()
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self.out.flush()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        self.out.flush()
        return True


class JsonLinesMetricExporter(MetricExporter):
    """One export per line, `tether` scope only, cumulative."""

    def __init__(self, out: IO[str]) -> None:
        super().__init__()
        self.out = out

    def export(self, metrics_data: MetricsData, timeout_millis: float = 10_000, **kwargs: Any) -> MetricExportResult:
        data = json.loads(metrics_data.to_json(indent=None))
        for resource in data.get("resource_metrics", []):
            resource["scope_metrics"] = [
                s for s in resource.get("scope_metrics", []) if s.get("scope", {}).get("name") == SCOPE
            ]
        self.out.write(json.dumps(data) + "\n")
        self.out.flush()
        return MetricExportResult.SUCCESS

    def force_flush(self, timeout_millis: float = 10_000) -> bool:
        self.out.flush()
        return True

    def shutdown(self, timeout_millis: float = 30_000, **kwargs: Any) -> None:
        self.out.flush()


@dataclass
class Telemetry:
    """The providers for one eval process and the files they write."""

    tracer_provider: TracerProvider
    meter_provider: MeterProvider
    spans_path: Path
    metrics_path: Path
    _files: list[IO[str]] = field(default_factory=list[IO[str]])
    _closed: bool = False

    def shutdown(self) -> None:
        """Flush and close; safe to call twice (finally and atexit)."""
        if self._closed:
            return
        self._closed = True
        self.tracer_provider.shutdown()
        self.meter_provider.shutdown()
        for f in self._files:
            f.close()


def configure(directory: Path, stamp: str, processor: Processor = "batch") -> Telemetry:
    """Providers writing `spans-<stamp>.jsonl` and `metrics-<stamp>.jsonl` in
    `directory`. Not installed globally; `install_from_env` does that."""
    directory.mkdir(parents=True, exist_ok=True)
    spans_path = directory / f"spans-{stamp}.jsonl"
    metrics_path = directory / f"metrics-{stamp}.jsonl"
    spans_file = open(spans_path, "a")  # noqa: SIM115 - closed by Telemetry.shutdown
    metrics_file = open(metrics_path, "a")  # noqa: SIM115 - closed by Telemetry.shutdown
    resource = Resource.create({"service.name": "agents-evals"})

    tracer_provider = TracerProvider(resource=resource)
    exporter = JsonLinesSpanExporter(spans_file)
    tracer_provider.add_span_processor(
        BatchSpanProcessor(exporter) if processor == "batch" else SimpleSpanProcessor(exporter)
    )
    reader = PeriodicExportingMetricReader(
        JsonLinesMetricExporter(metrics_file), export_interval_millis=60_000
    )
    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[reader],
        views=[
            View(instrument_name="agent.derive.duration",
                 aggregation=ExplicitBucketHistogramAggregation(DERIVE_BUCKETS)),
            View(instrument_name="agent.log.events",
                 aggregation=ExplicitBucketHistogramAggregation(EVENT_BUCKETS)),
        ],
    )
    return Telemetry(tracer_provider, meter_provider, spans_path, metrics_path, [spans_file, metrics_file])


def install_from_env(processor: Processor = "batch") -> Telemetry | None:
    """With EVAL_TELEMETRY=1, install providers globally for this process and
    flush them at exit; otherwise do nothing and return None."""
    if os.environ.get("EVAL_TELEMETRY") != "1":
        return None
    telemetry = configure(eval_logs() / "telemetry", f"{int(time.time())}-{os.getpid()}", processor)
    trace.set_tracer_provider(telemetry.tracer_provider)
    metrics.set_meter_provider(telemetry.meter_provider)
    atexit.register(telemetry.shutdown)
    print(f"telemetry: {telemetry.spans_path} and {telemetry.metrics_path}")
    return telemetry
