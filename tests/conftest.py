"""Fixtures for every harness test.

The eval tests drive the tether runtime as one of the systems under test, so the two
things the runtime's own suite guards against are guarded here too: retries never
sleep, and nothing writes run logs into the working tree.
"""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def sleeps() -> Iterator[list[float]]:
    """Retry never sleeps in the suite; tests can read the requested delays."""
    requested: list[float] = []
    with patch("tether.retry.sleep", requested.append):
        yield requested


@pytest.fixture(autouse=True)
def eval_logs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Eval trials on the runtime log under EVAL_LOGS_DIR; keep them in a per-test
    folder. A test that needs its own folder sets the variable again."""
    path = tmp_path / "eval_logs"
    monkeypatch.setenv("EVAL_LOGS_DIR", str(path))
    return path
