"""Read KEY=VALUE lines from the repo's git-ignored .env into os.environ, overriding.

Overriding matters: a long-lived shell can hold a rotated (invalidated) key, and a new key
written to .env should win.
"""

import os
from pathlib import Path

ENV_FILE = Path(__file__).parents[2] / ".env"


DEFAULT_MODEL = "gpt-5.6"


def eval_model() -> str:
    """The model every system answers with: EVAL_MODEL, else the baselines' model.
    Read at call time, so a value from .env (loaded in main) applies."""
    return os.environ.get("EVAL_MODEL") or DEFAULT_MODEL


# Eval-only switches that put an earlier condition back, to check a finding on
# another model. Off by default; a run with one on gets "+<label>" in its system id, so
# it never mixes with runs of the final configuration.
SWITCHES = {
    "EVAL_DATE_EXAMPLE": ("on", "date-example"),  # "e.g. 2025-02-16" in the date description
    "EVAL_FORCED_TOOL": ("off", "no-forcing"),  # the model treated as rejecting a forced tool
    "EVAL_AGENT_TURNS": (None, "turns"),  # the runtime agent's turn limit (any value)
}


# Switches no longer offered. Setting one stops the run rather than being ignored,
# since the run would be labelled as the final configuration.
RETIRED = {
    "EVAL_SCHEMA_TITLES": "retired 17 Dec; its runs are saved under src/evals/runs/qa_agent@claude-haiku-5-5+titles/",
}


def check_retired() -> None:
    for name, why in RETIRED.items():
        if os.environ.get(name):
            raise SystemExit(f"{name}: {why}")


def switch_labels() -> str:
    parts: list[str] = []
    for name, (on, label) in SWITCHES.items():
        value = os.environ.get(name)
        if value and (on is None or value == on):
            parts.append(f"+{label}{value if on is None else ''}")
    return "".join(parts)


def labelled(system_id: str) -> str:
    """The system id, with "@<model>" when not the default model, so runs on
    another model get their own folder and never mix with the baselines, and
    "+<switch>" for each eval-only switch that is on."""
    model = eval_model()
    base = system_id if model == DEFAULT_MODEL else f"{system_id}@{model}"
    return base + switch_labels()


def load_env(path: Path = ENV_FILE) -> list[str]:
    """Returns the names of the variables set (never their values)."""
    if not path.is_file():
        return []
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if sep and key and not key.startswith("#"):
            os.environ[key] = value.strip().strip("\"'")
            names.append(key)
    return names
