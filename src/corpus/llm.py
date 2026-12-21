"""One cached Messages API call. The cache makes regeneration free and reproducible."""

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"
EFFORT = "medium"
CACHE_DIR = Path(__file__).parent / "cache" / "llm"
ENV_FILE = Path(__file__).parents[2] / ".env"


class GenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Generation:
    text: str
    cached: bool


class CallCounter:
    """Uncached API calls made by this process (M2 budget: <= 12 per document)."""

    def __init__(self) -> None:
        self.n = 0
        self._lock = threading.Lock()

    def bump(self) -> None:
        with self._lock:
            self.n += 1


CALLS = CallCounter()


def load_env(path: Path = ENV_FILE) -> None:
    """Read KEY=VALUE lines into os.environ without overriding what is already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())


def cache_key(system: str, prompt: str) -> str:
    payload = json.dumps(
        {"model": MODEL, "effort": EFFORT, "system": system, "prompt": prompt},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def generate(system: str, prompt: str, cache_dir: Path = CACHE_DIR) -> Generation:
    path = cache_dir / f"{cache_key(system, prompt)}.json"
    if path.is_file():
        return Generation(
            json.loads(path.read_text(encoding="utf-8"))["text"], cached=True
        )

    load_env()
    CALLS.bump()
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": EFFORT},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    request_id = getattr(response, "_request_id", None)
    if response.stop_reason != "end_turn":
        raise GenerationError(
            f"stop_reason={response.stop_reason} (request {request_id})"
        )
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise GenerationError(f"empty response (request {request_id})")

    cache_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "model": response.model,
        "request_id": request_id,
        "system": system,
        "prompt": prompt,
        "text": text,
        "usage": {
            "input": response.usage.input_tokens,
            "output": response.usage.output_tokens,
        },
    }
    path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return Generation(text, cached=False)
