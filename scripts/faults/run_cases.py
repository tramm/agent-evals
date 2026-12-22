"""Run the fault-injection cases on all three runtimes and print one table.

  uv run --with langgraph-checkpoint-sqlite python scripts/faults/run_cases.py [--cases 1,3] [--reps 20]

(run_smoke.sh does this.) Each phase is a separate process; a kill is SIGKILL.
After the scripted steps of a case, the runner continues the run as an
operator would, until it finishes:
  crashed (or mid-step)       -> resume
  waiting for an approval     -> approve (a person acts)
  waiting for a resolution    -> resolve (a person acts); the person checks
                                 whether the notice went out, and says so
The model's policy after a send_notice error is POLICY (retry or stop).

Measures, counted from fsync'd files, never from what a runtime reports:
  notices        lines "send_notice" in effects.log (times it acted)
  model calls    lines in model_seen.log; "redone" = calls sent the same last
                 tool result as an earlier call (message count ignored, so a
                 Strands "Continue." prompt does not hide a repeat)
  person         approval answers and resolutions given
  told           the text of every send_notice result the model was sent, verbatim;
                 the scripted model reads only the text, never a runtime's error flag

Raw results go to runs/faults/results.json. See docs/fault_injection.md.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from faults_common import says_sent

HERE = Path(__file__).parent
ROOT = Path("runs/faults/cases")
RUNTIMES = {"rt": ("tether", "rt_smoke.py"), "lg": ("LangGraph", "lg_smoke.py"), "st": ("Strands", "st_smoke.py")}

# case -> (title, scripted steps, environment for every phase)
CASES: dict[str, tuple[str, list[tuple[str, dict[str, str]]], dict[str, str]]] = {
    "1": ("Approved tool killed after its side effect",
          [("start", {}), ("approve", {"KILL": "after_effect"})], {}),
    "2": ("Approval answered from a new process (no kill)",
          [("start", {}), ("approve", {})], {}),
    "3": ("Approved tool killed before its side effect",
          [("start", {}), ("approve", {"KILL": "before_effect"})], {}),
    "3e": ("Case 3, the person reporting an error result instead (before ToolCallNotRun)",
           [("start", {}), ("approve", {"KILL": "before_effect"})], {"NOT_RUN_AS": "error"}),
    "4": ("Kill after the approval is recorded, before the tool starts",
          [("start", {}), ("approve", {"KILL": "before_tool_start"})], {}),
    "5": ("Kill after the model asks for the tool, before its response is saved",
          [("start", {"KILL": "after_model"})], {}),
    "7": ("Rejection",
          [("start", {}), ("reject", {})], {"POLICY": "stop"}),
    "8r": ("No approval gate, killed after its side effect, model policy retry",
           [("start", {"KILL": "after_effect"})], {"APPROVAL": "off", "POLICY": "retry"}),
    "8s": ("No approval gate, killed after its side effect, model policy stop",
           [("start", {"KILL": "after_effect"})], {"APPROVAL": "off", "POLICY": "stop"}),
}
CASE6 = "Approve and reject at the same moment, from two processes"


def phase_env(work: Path, env: dict[str, str]) -> dict[str, str]:
    base = {k: v for k, v in os.environ.items() if k not in ("KILL", "POLICY", "APPROVAL", "GO_AT", "RESOLUTION", "NOT_RUN_AS")}
    return {**base, "PYTHONPATH": "src:tests/support", "WORK": str(work), **env}


def run_phase(runtime: str, phase: str, work: Path, env: dict[str, str]) -> dict[str, Any]:
    script = HERE / RUNTIMES[runtime][1]
    proc = subprocess.run([sys.executable, str(script), phase], env=phase_env(work, env),
                          capture_output=True, text=True, timeout=120, check=False)
    return parse(phase, env, proc.returncode, proc.stdout, proc.stderr)


def parse(phase: str, env: dict[str, str], code: int, stdout: str, stderr: str) -> dict[str, Any]:
    lines = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    summary = next((line for line in reversed(lines) if line.get("summary")), None)
    return {"phase": phase, "env": {k: v for k, v in env.items() if k in ("KILL", "RESOLUTION")},
            "exit": code, "lines": lines, "summary": summary,
            "error": stderr.strip().splitlines()[-1][:200] if code not in (0, -9, 137) and stderr.strip() else None}


def lines_of(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def notice_effects(work: Path) -> int:
    return lines_of(work / "effects.log").count("send_notice")


def seen_calls(work: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in lines_of(work / "model_seen.log")]


def continue_run(runtime: str, work: Path, env: dict[str, str], steps: list[dict[str, Any]]) -> None:
    """Act as the operator until the run finishes (at most 8 more phases)."""
    for _ in range(8):
        last = steps[-1]
        status = (last["summary"] or {}).get("status")
        if last["exit"] in (-9, 137) or status == "pending" or (status is None and last["phase"] != "resume"):
            steps.append(run_phase(runtime, "resume", work, env))
        elif status == "approval":
            steps.append(run_phase(runtime, "approve", work, env))
        elif status == "resolution":
            # The person checks: did a notice go out that the model was never told about?
            told_ok = sum(1 for c in seen_calls(work) if c["last_tool"] == "send_notice" and says_sent(c["last_content"]))
            went_out = notice_effects(work) > told_ok
            # "did not run" is stated as ToolCallNotRun, or, with NOT_RUN_AS=error, as an error result.
            not_run = "not_run_error" if env.get("NOT_RUN_AS") == "error" else "not_run"
            steps.append(run_phase(runtime, "resolve", work, {**env, "RESOLUTION": "sent" if went_out else not_run}))
        else:
            return


def measure(runtime: str, work: Path, steps: list[dict[str, Any]]) -> dict[str, Any]:
    calls = seen_calls(work)
    inputs = [json.dumps([c["last_tool"], c["last_content"]]) for c in calls]
    told: list[str] = []
    for c in calls:
        if c["last_tool"] == "send_notice":
            item = c["last_content"]
            if item not in told:
                told.append(item)
    person = [s["phase"] + (f'({s["env"]["RESOLUTION"]})' if "RESOLUTION" in s["env"] else "")
              for s in steps if s["phase"] in ("approve", "reject", "resolve")]
    final = steps[-1]["summary"] or {}
    return {
        "runtime": runtime,
        "notices": notice_effects(work),
        "model_calls": len(calls),
        "redone": len(inputs) - len(set(inputs)),
        "person": person,
        "refused_prompt": any(any("refused" in line for line in s["lines"]) for s in steps),
        "status": final.get("status"),
        "final": final.get("final"),
        "told": told,
        "steps": [{k: s[k] for k in ("phase", "env", "exit", "error")} for s in steps],
    }


def run_case(case: str, runtime: str) -> dict[str, Any]:
    title, scripted, env = CASES[case]
    work = ROOT / case / runtime
    steps = [run_phase(runtime, phase, work, {**env, **extra}) for phase, extra in scripted]
    continue_run(runtime, work, env, steps)
    return {"case": case, "title": title, **measure(runtime, work, steps)}


def race_outcome(racers: list[dict[str, Any]], measured: dict[str, Any]) -> dict[str, Any]:
    """One race's row in the case 6 table. `measured` carries the end state from a
    fresh read of the run after both racers exited, never a racer's own summary."""
    # Tether says whether it recorded the answer; the frameworks raise or return.
    accepted = [s["phase"] for s in racers if s["exit"] == 0 and all(
        line.get("answer", "granted") in ("granted", "denied") for line in s["lines"])]
    failed = [f'{s["phase"]} exit {s["exit"]}' for s in racers if s["exit"] != 0]
    return {"accepted": sorted(accepted), "failed": failed, "notices": measured["notices"],
            "final": measured["final"], "told": measured["told"]}


def run_case6(runtime: str, reps: int) -> dict[str, Any]:
    """Approve and reject released at the same instant; POLICY=stop."""
    env = {"POLICY": "stop"}
    outcomes: Counter[str] = Counter()
    runs: list[dict[str, Any]] = []
    for rep in range(reps):
        work = ROOT / "6" / runtime / str(rep)
        steps = [run_phase(runtime, "start", work, env)]
        go = {**env, "GO_AT": str(time.time() + 4.0)}
        script = HERE / RUNTIMES[runtime][1]
        procs = {phase: subprocess.Popen([sys.executable, str(script), phase], env=phase_env(work, go),
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for phase in ("approve", "reject")}
        for phase, proc in procs.items():
            out, err = proc.communicate(timeout=120)
            steps.append(parse(phase, go, proc.returncode, out, err))
        racers = steps[1:]
        continue_run(runtime, work, env, steps)
        m = measure(runtime, work, steps)
        # The end state is read once, after both racers have exited (and the runner
        # finished the run): the last step's summary can be the losing racer's
        # snapshot of a run still in flight. The same rule for all three runtimes.
        fresh = run_phase(runtime, "summary", work, env)["summary"] or {}
        m = {**m, "status": fresh.get("status"), "final": fresh.get("final")}
        outcomes[json.dumps(race_outcome(racers, m))] += 1
        runs.append({"rep": rep, **m, "racers": [{k: s[k] for k in ("phase", "exit", "lines", "error")} for s in racers]})
    return {"case": "6", "title": CASE6, "runtime": runtime, "reps": reps,
            "outcomes": [{"count": n, **json.loads(k)} for k, n in outcomes.most_common()], "runs": runs}


def cell(text: object) -> str:
    """Verbatim text in a table cell: newlines shown as \\n, pipes escaped."""
    return str(text).replace("\n", "\\n").replace("|", "\\|")


def table(results: list[dict[str, Any]]) -> str:
    out = ["| Case | Runtime | Notices sent | Model calls (redone) | Person acted | Plain prompt refused | Ends | Model told about send_notice |",
           "|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["case"] == "6":
            continue
        told = "<br>".join(f"`{cell(t)}`" for t in r["told"]) or "nothing"
        ends = f'{r["status"]}: `{cell(r["final"])}`' if r["final"] else str(r["status"])
        out.append(f'| {r["case"]} | {RUNTIMES[r["runtime"]][0]} | {r["notices"]} | {r["model_calls"]} ({r["redone"]}) '
                   f'| {", ".join(r["person"]) or "no"} | {"yes" if r["refused_prompt"] else "no"} | {ends} | {told} |')
    six = [r for r in results if r["case"] == "6"]
    if six:
        out += ["", f"Case 6. {CASE6} ({six[0]['reps']} repetitions, model policy stop):", "",
                "| Runtime | Times | Answers accepted | Answers failed | Notices sent | Model told about send_notice, in order | Ends |",
                "|---|---|---|---|---|---|---|"]
        for r in six:
            for o in r["outcomes"]:
                told = "<br>".join(f"`{cell(t)}`" for t in o["told"]) or "nothing"
                out.append(f'| {RUNTIMES[r["runtime"]][0]} | {o["count"]} | {", ".join(o["accepted"]) or "none"} '
                           f'| {", ".join(o["failed"]) or "none"} | {o["notices"]} | {told} | `{cell(o["final"])}` |')
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="1,2,3,3e,4,5,6,7,8r,8s")
    parser.add_argument("--runtimes", default="rt,lg,st")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--report", metavar="RESULTS_JSON", help="print the table from saved results; run nothing")
    args = parser.parse_args()
    if args.report:
        print(table(json.loads(Path(args.report).read_text())))
        return
    cases = args.cases.split(",")
    runtimes = args.runtimes.split(",")
    for case in cases:
        if case != "6" and case not in CASES:
            raise SystemExit(f"unknown case {case}")
    import shutil
    shutil.rmtree(ROOT, ignore_errors=True)
    results: list[dict[str, Any]] = []
    for case in cases:
        for runtime in runtimes:
            print(f"case {case} on {runtime} ...", file=sys.stderr, flush=True)
            results.append(run_case6(runtime, args.reps) if case == "6" else run_case(case, runtime))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT.parent / "results.json").write_text(json.dumps(results, indent=1))
    print(table(results))


if __name__ == "__main__":
    main()
