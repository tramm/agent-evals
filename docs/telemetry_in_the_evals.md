# Telemetry in the evals

_Measured 30 Nov 2026. How the harness turns on the tether runtime's telemetry, and
what one run measured. The runtime's spans, metrics and logging are described in the
tether repository ([tether](https://github.com/tramm/tether), `docs/telemetry.md`)._

**In the evals.** `EVAL_TELEMETRY=1` on either runner (`evals.run`, `evals.qa.run`)
installs the SDK (`src/evals/telemetry_setup.py`) and writes this library's spans
and metrics as JSON lines to `<eval logs>/telemetry/` (`runs/evals/telemetry/`,
or `$EVAL_LOGS_DIR/telemetry/`). Only the `tether` scope is kept. Histogram views
give `agent.derive.duration` millisecond buckets and `agent.log.events` count
buckets; the SDK's defaults are whole seconds. The providers are shut down in a
`finally` and at exit, so the last trial's spans are flushed. Without the flag
nothing is installed.

**What the runtime costs.** One QA run of `agent` on `gpt-5.6-luna`: 51 questions,
1 trial, accuracy 0.882, 0 incomplete. `python -m evals.telemetry_report` joins
each `agent.run` span to its run record and takes the time the span spends
outside its model, tool and approval spans:

| Run, median | Model calls, median | Tools, median | Runtime overhead, median | worst | Overhead / run |
|---|---|---|---|---|---|
| 5.55 s | 5.53 s | 18.2 ms | 6.1 ms | 17.0 ms | 0.10% |

Measured on an Apple M4 Pro under macOS, where `fsync` does not force data to the
device as it does on Linux; every append fsyncs, so the overhead figure is not
portable and would be higher on a Linux machine with durable writes.

`derive` over the same run: 514 derives, mean 0.103 ms, max 0.415 ms, on logs of
1 to 41 events (median bucket 10 to 20). Files: `docs/telemetry/` (spans,
metrics, `report_2026-11-30.md`); run records:
`src/evals/runs/qa_agent@gpt-5.6-luna/1796036051-26221.jsonl`.
