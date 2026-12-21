"""Which API every system answers through: EVAL_PROVIDER (openai, the default, or
anthropic) with EVAL_MODEL (src/evals/env.py).

One place builds the model for each of the three systems, so they get the same
settings: the model, the per-call output cap, timeout and retries, and, on
Anthropic, the same automatic prompt caching (a top-level cache_control) and no
thinking or sampling settings (the model's defaults). The adapter: https://github.com/tramm/tether, docs/anthropic_adapter.md.
"""

import os
from typing import Any, Literal

from tether import (
    AnthropicModel,
    AnthropicProvider,
    ClientConfig,
    CompletionsModel,
    Model,
    OpenAIProvider,
)

from .env import eval_model

Provider = Literal["openai", "anthropic"]

TIMEOUT_S = 300
FRAMEWORK_RETRIES = 3  # the runtime's ClientConfig.max_retries default is also 3
ANTHROPIC_CACHE = {"type": "ephemeral"}


def eval_provider() -> Provider:
    """EVAL_PROVIDER, else openai. Read at call time, so a value from .env applies."""
    value = os.environ.get("EVAL_PROVIDER") or "openai"
    if value not in ("openai", "anthropic"):
        raise SystemExit(f"EVAL_PROVIDER={value}: openai or anthropic")
    return value


def eval_thinking() -> dict[str, Any] | None:
    """EVAL_THINKING (anthropic only): disabled, between_tools or adaptive; unset
    leaves the model's default."""
    value = os.environ.get("EVAL_THINKING") or None
    if value not in (None, "disabled", "between_tools", "adaptive"):
        raise SystemExit(f"EVAL_THINKING={value}: disabled, between_tools or adaptive")
    return None if value is None else {"type": value}


def runtime_model(timeout_s: int = TIMEOUT_S) -> Model[Any]:
    """The model for systems on the tether runtime. EVAL_FORCED_TOOL=off treats the
    model as rejecting a forced tool choice (the adapter sends auto; step 11)."""
    forced = False if os.environ.get("EVAL_FORCED_TOOL") == "off" else None
    config = ClientConfig(
        model=eval_model(), timeout_s=timeout_s, thinking=eval_thinking(), forced_tool_choice=forced
    )
    if eval_provider() == "anthropic":
        return AnthropicModel(config, AnthropicProvider(config))
    return CompletionsModel(config, OpenAIProvider(config))


def strands_model(max_tokens: int) -> Any:
    if eval_provider() == "anthropic":
        from strands.models.anthropic import AnthropicModel as StrandsAnthropicModel

        params: dict[str, Any] = {"cache_control": ANTHROPIC_CACHE}  # merged into the request's top level
        if (thinking := eval_thinking()) is not None:
            params["thinking"] = thinking
        return StrandsAnthropicModel(
            client_args={"timeout": TIMEOUT_S, "max_retries": FRAMEWORK_RETRIES},
            model_id=eval_model(),
            max_tokens=max_tokens,
            params=params,
        )
    from strands.models.openai import OpenAIModel

    return OpenAIModel(
        client_args={"timeout": TIMEOUT_S, "max_retries": FRAMEWORK_RETRIES},
        model_id=eval_model(),
        params={"reasoning_effort": "none", "max_completion_tokens": max_tokens},
    )


def langchain_model(max_tokens: int) -> Any:
    if eval_provider() == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=eval_model(),  # pyright: ignore[reportCallIssue]  (pydantic alias)
            timeout=TIMEOUT_S,
            max_retries=FRAMEWORK_RETRIES,
            max_tokens=max_tokens,  # pyright: ignore[reportCallIssue]  (pydantic alias)
            model_kwargs={"cache_control": ANTHROPIC_CACHE},  # merged into the request
            thinking=eval_thinking(),  # None: the model's default, as for the other two
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=eval_model(),
        timeout=TIMEOUT_S,
        max_retries=FRAMEWORK_RETRIES,
        reasoning_effort="none",
        max_completion_tokens=max_tokens,
    )


def api_errors() -> tuple[type[Exception], ...]:
    """The SDK errors a framework run can raise, for either provider."""
    import anthropic
    import openai

    return (openai.APIError, anthropic.APIError)
