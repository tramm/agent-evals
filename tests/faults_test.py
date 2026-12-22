"""The fault-case table: case 6's end state comes from a fresh read of the run, never
from a racer's own summary (scripts/faults/run_cases.py)."""

from typing import Any

import run_cases  # scripts/faults, on the test path (pyproject.toml)


def racer(phase: str, answer: str, final: str | None) -> dict[str, Any]:
    summary = {"summary": True, "status": "finished" if final else "pending", "final": final}
    return {"phase": phase, "exit": 0, "lines": [{"answer": answer}, summary], "summary": summary, "error": None}


def test_case6_row_takes_the_end_state_from_the_fresh_read():
    winner = racer("approve", "granted", "Notice sent.")
    loser = racer("reject", "not_waiting", None)  # its snapshot of a run still in flight
    # The fresh read, after both racers exited, sees the finished run.
    measured = {"notices": 1, "told": ['"sent"'], "final": "Notice sent.", "status": "finished"}
    outcome = run_cases.race_outcome([winner, loser], measured)
    assert outcome["final"] == "Notice sent."

    results = [{"case": "6", "runtime": "rt", "reps": 1, "outcomes": [{"count": 1, **outcome}]}]
    table = run_cases.table(results)
    row = next(line for line in table.splitlines() if line.startswith("| tether | 1 |"))
    assert "`Notice sent.`" in row and "None" not in row
    # The rejected answer was refused, not accepted: only the winner counts.
    assert outcome["accepted"] == ["approve"]
