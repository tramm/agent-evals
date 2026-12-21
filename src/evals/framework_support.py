"""Shared plumbing for the Strands and LangGraph systems, so neither framework is judged on
how its SDK converts a pydantic model into a tool schema.

Found 2026-11-10: Strands 1.64.0 drops the types of `X | Y` union fields (every ScalarTerms
field arrives as a bare title) and leaves dangling `$defs` references for discriminated unions
(QAResponse.answer); LangChain 1.3 also leaves dangling references in the `discriminator`
mapping. Both systems therefore get one canonical schema (`tool_schema`) and validate the
submission with pydantic themselves, as the tether runtime's terminal tool does.
"""

import threading
import time
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from .runtime import Measures


def drop_titles(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema without any `title` keyword. Keys of `properties` and `$defs` are
    names, not keywords, so a property called "title" is kept. A copy of the
    runtime's own (tool_registry.drop_titles), so the frameworks get tool schemas
    exactly as the runtime sends them, without the harness importing the runtime here."""

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(v) for v in cast(list[Any], node)]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for key, value in cast(dict[str, Any], node).items():
            if key == "title":
                continue
            if key in ("properties", "$defs") and isinstance(value, dict):
                out[key] = {k: walk(v) for k, v in cast(dict[str, Any], value).items()}
            else:
                out[key] = walk(value)
        return out

    return walk(schema)


def strands_measures(agent: Any) -> Measures:
    """Tokens, cached tokens, model calls and model time from a Strands agent's metrics.
    Read from the agent, not its result, so a run that raised still reports them.
    One event-loop cycle is one model call."""
    metrics = agent.event_loop_metrics
    usage = metrics.accumulated_usage
    latency_s = float(metrics.accumulated_metrics.get("latencyMs", 0)) / 1000
    if not latency_s:
        # Strands' OpenAI provider reports no latency; a cycle is one model call plus
        # its (local, millisecond) tool calls, so the cycles' sum stands in for it.
        latency_s = float(sum(metrics.cycle_durations))
    written = usage.get("cacheWriteInputTokens")  # Anthropic provider only
    return Measures(
        tokens=int(usage.get("totalTokens", 0)),
        cached_tokens=int(usage.get("cacheReadInputTokens", 0)),
        model_calls=int(metrics.cycle_count),
        model_time_s=latency_s,
        cache_write_tokens=None if written is None else int(written),
    )


def langgraph_meter() -> Any:
    """A LangChain callback that counts and times every chat-model call (failed ones
    included, as the tether runtime counts them), with tokens and cached tokens.
    Pass it in the run's config; it reports even when the graph raises."""
    from langchain_core.callbacks import BaseCallbackHandler

    class Meter(BaseCallbackHandler):
        def __init__(self) -> None:
            self.started: dict[Any, float] = {}
            self.calls = 0
            self.seconds = 0.0
            self.tokens = 0
            self.cached = 0
            self.written: int | None = None  # cache writes, where the provider reports them

        def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any, **_: Any) -> None:
            self.started[run_id] = time.perf_counter()

        def _finish(self, run_id: Any) -> None:
            self.calls += 1
            if (start := self.started.pop(run_id, None)) is not None:
                self.seconds += time.perf_counter() - start

        def on_llm_end(self, response: Any, *, run_id: Any, **_: Any) -> None:
            self._finish(run_id)
            for generations in response.generations:
                for generation in generations:
                    usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                    if usage:
                        self.tokens += int(usage.get("total_tokens", 0))
                        details: dict[str, Any] = dict(usage.get("input_token_details") or {})
                        self.cached += int(details.get("cache_read") or 0)
                        # LangChain moves cache writes into per-TTL keys and then sets
                        # cache_creation to 0, so count those when present.
                        by_ttl = [details.get(k) for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")]
                        if "cache_creation" in details or any(v is not None for v in by_ttl):
                            per_ttl = sum(int(v or 0) for v in by_ttl)
                            written = per_ttl or int(details.get("cache_creation") or 0)
                            self.written = (self.written or 0) + written

        def on_llm_error(self, error: BaseException, *, run_id: Any, **_: Any) -> None:
            self._finish(run_id)

        def measures(self) -> Measures:
            return Measures(self.tokens, self.cached, self.calls, self.seconds, self.written)

    return Meter()


def tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema with every $ref inlined, `discriminator` removed and no
    property titles."""
    raw = model.model_json_schema()
    defs: dict[str, Any] = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            node = cast(dict[str, Any], node)
            if "$ref" in node:
                target = resolve(defs[str(node["$ref"]).rsplit("/", 1)[-1]])
                rest = {k: v for k, v in node.items() if k != "$ref"}
                return {**target, **resolve(rest)}
            return {k: resolve(v) for k, v in node.items() if k != "discriminator"}
        if isinstance(node, list):
            return [resolve(v) for v in cast(list[Any], node)]
        return node

    # No property titles, as the tether runtime sends its tools (drop_titles): they
    # cost tokens, and Luna sent them as keys ("Answer" for "answer"). The root title
    # stays: LangChain names its structured-output tool after it.
    schema = drop_titles(resolve(raw))
    schema["title"] = model.__name__
    return schema


class Submission[T: BaseModel]:
    """Captures the first valid submission; tells the model what was wrong otherwise."""

    def __init__(self, model: type[T]) -> None:
        self.model = model
        self.value: T | None = None
        self.attempts = 0
        self._lock = threading.Lock()

    def accept(self, data: dict[str, Any]) -> str | None:
        """None when accepted, else the validation error to show the model."""
        with self._lock:
            self.attempts += 1
            try:
                self.value = self.model.model_validate(data)
                return None
            except ValidationError as error:
                return f"Invalid submission, fix and resubmit: {error}"[:2000]


def strands_submit_tool(
    submission: Submission[Any], name: str, description: str, on_accept: Any
) -> Any:
    """A Strands tool whose input schema is ours, not one the SDK derives."""
    from strands.tools.tools import PythonAgentTool

    def handler(tool_use: Any, **_: Any) -> dict[str, Any]:
        error = submission.accept(dict(tool_use["input"]))
        if error is None:
            on_accept()
        return {
            "toolUseId": tool_use["toolUseId"],
            "status": "error" if error else "success",
            "content": [{"text": error or "Submitted."}],
        }

    spec = {
        "name": name,
        "description": description,
        "inputSchema": {"json": tool_schema(submission.model)},
    }
    return PythonAgentTool(name, spec, handler)  # pyright: ignore[reportArgumentType]


def validate_response[T: BaseModel](model: type[T], data: object) -> T | None:
    """LangGraph returns the raw dict for a JSON-schema response format; validate it here."""
    if data is None:
        return None
    try:
        return model.model_validate(data)
    except ValidationError:
        return None
