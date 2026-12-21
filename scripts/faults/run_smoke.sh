#!/usr/bin/env bash
# Every fault-injection case on all three runtimes, printed as one table.
# Run from the repo root:
#
#   scripts/faults/run_smoke.sh                  # all cases, 20 repetitions of case 6
#   scripts/faults/run_smoke.sh --cases 1,3      # some cases
#   scripts/faults/run_smoke.sh --reps 5         # fewer repetitions of case 6
#
# Each phase is a separate process; a kill is SIGKILL (exit 137). Work files go to
# runs/faults/ (git-ignored); raw results to runs/faults/results.json.
# Scripted models only: no model API is called. See docs/fault_injection.md.
#
# PY overrides the interpreter, e.g. PY=.venv/bin/python scripts/faults/run_smoke.sh
set -eu

PY=${PY:-uv run --with langgraph-checkpoint-sqlite python}
$PY scripts/faults/run_cases.py "$@"
