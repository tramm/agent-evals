"""One eval trial on the tether runtime (the event-sourced state machine).

Every trial is a run with its own log, written under the repo's
`runs/evals/<name>/` or `$EVAL_LOGS_DIR/<name>/` (git-ignored; finished runs
are filed in its `done/`). The trial's result
carries the run id, so a failed or surprising answer can be traced to its
log, and measures read from that log: tokens, cached tokens, model calls and
time spent in model calls.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from tether import Agent, AgentConfig, AgentOutcome, AgentResponse, Model, ToolRegistry
from tether.errors import SPEND_CAP_CODES, AgentError, RepositoryError
from tether.event_repo import EventRepository, FileEventRepository
from tether.events import ModelCallFinished, ModelCallStarted

# The repo's runs/evals, wherever the eval is started from. Run logs are git-ignored, so
# logs written in a worktree go when it is removed: set EVAL_LOGS_DIR to keep them.
EVAL_LOGS = Path(__file__).resolve().parents[2] / "runs" / "evals"


def spend_capped(failure: str | None) -> bool:
    """Whether a trial failed on a provider's spend cap. Every later trial would fail
    the same way, so the runners stop starting new ones. Matched on the failure text,
    which carries the code for all three systems: the runtime's error_info, and the
    SDK error's message for the frameworks."""
    return bool(failure) and any(code in failure for code in SPEND_CAP_CODES)


def eval_logs() -> Path:
    """EVAL_LOGS_DIR, else EVAL_LOGS. Read at call time, so a value from .env applies."""
    return Path(os.environ.get("EVAL_LOGS_DIR") or EVAL_LOGS)


@dataclass(frozen=True)
class Measures:
    """What a run used, from its log. None when the log could not be read."""

    tokens: int | None = None  # input + output, as the provider reported them
    cached_tokens: int | None = None  # input tokens served from the provider's cache
    model_calls: int | None = None  # model calls that finished (failed ones included)
    model_time_s: float | None = None  # sum of started -> finished per model call
    cache_write_tokens: int | None = None  # input tokens written to the cache (Anthropic); None if not reported


@dataclass(frozen=True)
class AgentRun:
    response: AgentResponse
    run_id: str
    measures: Measures

    @property
    def tokens(self) -> int | None:
        return self.measures.tokens

    @property
    def completed(self) -> bool:
        return self.response.outcome == AgentOutcome.COMPLETED

    @property
    def failure(self) -> str | None:
        """Why the run did not complete: outcome, reason and error details."""
        if self.completed:
            return None
        parts = [self.response.outcome.name]
        if self.response.text:
            parts.append(self.response.text)
        if self.response.error_info:
            parts.append(str(self.response.error_info))
        return ": ".join(parts)[:500]


def agent_repository(name: str) -> FileEventRepository:
    folder = eval_logs() / name
    folder.mkdir(parents=True, exist_ok=True)
    return FileEventRepository(str(folder))


def run_agent(
    name: str,
    model: Model,
    registry: ToolRegistry,
    config: AgentConfig,
    goal: str,
    system_prompt: str,
) -> AgentRun:
    """Run one named agent to the end on its own run log."""
    agent = Agent(model, registry, config, name=name, repo=agent_repository(name))
    response = agent.execute(goal, system_prompt)
    return AgentRun(response, response.id, measure(agent.event_repo, response.id))


def measure(repo: EventRepository, run_id: str) -> Measures:
    """Token use and model time, read from the run's log lines."""
    try:
        entries = repo.get_run_record(run_id).entries
    except (AgentError, RepositoryError):
        return Measures()
    tokens = cached = calls = 0
    written: int | None = None  # only adapters that report cache writes set it
    model_time = 0.0
    started_at = None
    for entry in entries:
        event = entry.event
        if isinstance(event, ModelCallStarted):
            started_at = entry.at
        elif isinstance(event, ModelCallFinished):
            usage = event.response.usage or {}
            tokens += int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
            cached += int(usage.get("cached_tokens", 0) or 0)
            if "cache_write_tokens" in usage:
                written = (written or 0) + int(usage["cache_write_tokens"] or 0)
            calls += 1
            if started_at and entry.at:
                model_time += (entry.at - started_at).total_seconds()
            started_at = None
    return Measures(tokens, cached, calls, round(model_time, 3), written)
