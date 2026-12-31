"""Anthropic Messages API provider (official ``anthropic`` SDK).

Notes on the current API surface this provider targets:

* Sampling knobs (``temperature``, ``top_p``, ``top_k``) are rejected by current Claude
  models, and thinking is always on for ``claude-opus-5-5``. Depth is controlled with
  ``output_config={"effort": ...}`` instead.
* Refusals arrive as HTTP 200 with ``stop_reason == "refusal"``; they are recorded as
  refusals rather than scored as text.
* Server-side refusal fallbacks are opt-in on the API and **on by default here**. When a
  fallback model answers, ``served_by`` / ``fallback_ran`` record it so the report can flag
  the row: a different model produced that answer.
* In a multi-turn case the earlier answers go back as text only. The API accepts an assistant
  message without its thinking blocks outside a tool loop; it recommends sending them, so a
  model here sees less of its own earlier reasoning than it would in an app that does.
"""

from __future__ import annotations

import threading
import time
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator, model_validator

from ..errors import ProviderError
from .base import Completion, Provider, ProviderParams, Request

try:  # the SDK is an optional extra: ``pip install "llm-eval-lab[anthropic]"``
    import anthropic
except ImportError:  # pragma: no cover - exercised only without the extra installed
    anthropic = None  # type: ignore[assignment]

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

#: Models with no server-side fallback: the ``fallbacks`` parameter is omitted for them.
MODELS_WITHOUT_SERVER_FALLBACK: frozenset[str] = frozenset({"claude-haiku-5-5"})

_REJECTED_PARAMS = {
    "temperature": "is rejected by current Claude models; control depth with `effort`",
    "top_p": "is rejected by current Claude models; control depth with `effort`",
    "top_k": "is rejected by current Claude models; control depth with `effort`",
    "thinking": "is not needed: thinking is adaptive/always-on; use `effort` instead",
}


class AnthropicParams(ProviderParams):
    """``params`` block for ``provider: anthropic``."""

    NON_SEMANTIC: ClassVar[frozenset[str]] = frozenset({"timeout_s", "max_retries"})

    max_tokens: int = Field(default=16000, ge=1)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    fallbacks: Literal["default", "off"] = "default"
    timeout_s: float | None = Field(default=None, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)

    @model_validator(mode="before")
    @classmethod
    def _reject_sampling_params(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key, reason in _REJECTED_PARAMS.items():
                if key in data:
                    raise ValueError(f"`{key}` {reason}")
        return data

    @field_validator("fallbacks", mode="before")
    @classmethod
    def _yaml_booleans(cls, value: Any) -> Any:
        # YAML 1.1 parses a bare `off` / `on` as booleans.
        if value is False:
            return "off"
        if value is True:
            return "default"
        return value


class AnthropicProvider(Provider):
    """Calls Claude through ``client.messages.create`` / ``client.beta.messages.create``."""

    kind = "anthropic"
    Params = AnthropicParams

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        params: AnthropicParams | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        super().__init__(model, params)
        self._client = client
        self._client_lock = threading.Lock()

    @property
    def uses_fallbacks(self) -> bool:
        return self.params.fallbacks == "default" and (
            self.model not in MODELS_WITHOUT_SERVER_FALLBACK
        )

    @property
    def client(self) -> Any:
        with self._client_lock:  # one shared, thread-safe SDK client per provider
            if self._client is None:
                self._client = self._make_client()
        return self._client

    def _make_client(self) -> Any:
        if anthropic is None:
            raise ProviderError(
                "the anthropic SDK is not installed; run `uv sync --extra anthropic` "
                'or `pip install "llm-eval-lab[anthropic]"`',
                kind="config",
            )
        kwargs: dict[str, Any] = {"max_retries": self.params.max_retries}
        if self.params.timeout_s is not None:
            kwargs["timeout"] = self.params.timeout_s
        # Credentials resolve from the environment (ANTHROPIC_API_KEY, ...); never hardcoded.
        return anthropic.Anthropic(**kwargs)

    def build_kwargs(self, request: Request) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.params.max_tokens,
            "messages": request.messages(),
            "output_config": {"effort": self.params.effort},
        }
        if request.system:
            kwargs["system"] = request.system
        return kwargs

    def complete(self, request: Request) -> Completion:
        kwargs = self.build_kwargs(request)
        start = time.perf_counter()
        response = self._create(kwargs)
        latency = time.perf_counter() - start
        return parse_response(response, requested_model=self.model, latency_s=latency)

    def _send(self, kwargs: dict[str, Any]) -> Any:
        if self.uses_fallbacks:
            return self.client.beta.messages.create(
                **kwargs, betas=[FALLBACK_BETA], fallbacks="default"
            )
        return self.client.messages.create(**kwargs)

    def _create(self, kwargs: dict[str, Any]) -> Any:
        """Send the request, mapping SDK errors (most specific first) to ProviderError.

        The SDK already retries connection errors, 408/409/429 and 5xx (``max_retries``),
        so there is deliberately no second retry loop here.
        """
        if anthropic is None:  # pragma: no cover - injected client without the SDK installed
            return self._send(kwargs)
        try:
            return self._send(kwargs)
        except anthropic.RateLimitError as exc:
            raise ProviderError(
                f"rate limited (429) after SDK retries: {exc.message}",
                kind="rate_limit",
                retryable=True,
            ) from exc
        except anthropic.APIStatusError as exc:
            server_side = exc.status_code >= 500
            raise ProviderError(
                f"HTTP {exc.status_code}: {exc.message}",
                kind="server" if server_side else "client",
                retryable=server_side,
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(
                f"connection error: {exc}", kind="connection", retryable=True
            ) from exc


def parse_response(response: Any, *, requested_model: str, latency_s: float) -> Completion:
    """Normalize an SDK ``Message`` / ``BetaMessage`` into a :class:`Completion`."""
    text = "".join(
        block.text for block in (response.content or []) if getattr(block, "type", None) == "text"
    )
    usage = response.usage
    iterations = getattr(usage, "iterations", None) or []
    fallback_ran = any(getattr(entry, "type", None) == "fallback_message" for entry in iterations)
    refusal = response.stop_reason == "refusal"
    category = None
    if refusal:
        details = getattr(response, "stop_details", None)
        if details is not None:
            category = getattr(details, "category", None)
    return Completion(
        text="" if refusal else text,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        latency_s=latency_s,
        stop_reason=response.stop_reason,
        refusal=refusal,
        refusal_category=category,
        served_by=getattr(response, "model", None) or requested_model,
        fallback_ran=fallback_ran,
    )
