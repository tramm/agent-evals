#!/usr/bin/env bash
# What telemetry a SIGKILLed process leaves, on this runtime (work plan Part 2,
# step 5). Run from the repo root: scripts/faults/killed_telemetry.sh
#
# Two kill points x two span processors (TELEMETRY=batch, as the evals use, and
# TELEMETRY=simple, which exports each span as it ends). Lists the spans each
# phase's file holds. Scripted model, no API calls. Work files: runs/faults/telemetry/.
set -u
export PYTHONPATH=src:tests/support
PY=${PY:-uv run python}
show() { # show <work dir> <phase>
    local f
    for f in "$1"/telemetry/spans-"$2"-*.jsonl; do
        [ -e "$f" ] || { echo "    (no spans file)"; continue; }
        echo "    $(basename "$f"): $(wc -l < "$f" | tr -d ' ') spans: $(python3 -c "import json,sys;print([json.loads(l)['name'] for l in open(sys.argv[1]) if l.strip()])" "$f")"
    done
}
for mode in batch simple; do
    w=runs/faults/telemetry/$mode-after_model; rm -rf "$w"
    echo "## TELEMETRY=$mode, killed in start, after the model asks for send_notice (KILL=after_model)"
    WORK=$w TELEMETRY=$mode KILL=after_model $PY scripts/faults/rt_smoke.py start >/dev/null 2>&1; echo "  exit=$?"
    show "$w" start
    echo "  then resumed in a new process:"
    WORK=$w TELEMETRY=$mode $PY scripts/faults/rt_smoke.py resume >/dev/null 2>&1; echo "  exit=$?"
    show "$w" resume

    w=runs/faults/telemetry/$mode-after_effect; rm -rf "$w"
    echo "## TELEMETRY=$mode, killed in approve, mid-tool after the notice went out (KILL=after_effect)"
    WORK=$w TELEMETRY=$mode $PY scripts/faults/rt_smoke.py start >/dev/null 2>&1; echo "  start exit=$?"
    show "$w" start
    WORK=$w TELEMETRY=$mode KILL=after_effect $PY scripts/faults/rt_smoke.py approve >/dev/null 2>&1; echo "  approve exit=$?"
    show "$w" approve
    echo
done
