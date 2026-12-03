"""Provider for any server speaking the OpenAI chat-completions wire format.

Works with Ollama, LM Studio, vLLM, llama.cpp's server, and hosted OpenAI-compatible
gateways. It is a plain ``httpx`` POST to ``{base_url}/v1/chat/completions`` with no SDK
dependency.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, ClassVar

import httpx
from pydantic import Field, field_validator

from ..errors import ProviderError
from .base import Completion, Provider, ProviderParams, Request, estimate_tokens

_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class OpenAICompatibleParams(ProviderParams):
    """``params`` block for ``provider: openai_compatible``."""

    NON_SEMANTIC: ClassVar[frozenset[str]] = frozenset(
        {"api_key_env", "timeout_s", "max_retries", "retry_backoff_s", "max_retry_wait_s"}
    )

    base_url: str = "http://localhost:11434"
    api_key_env: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    seed: int | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_s: float = Field(default=1.0, ge=0)
    #: Upper bound on a server-requested wait (``Retry-After``) between retries.
    max_retry_wait_s: float = Field(default=60.0, ge=0)

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        value = value.rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        # Accept both "http://host:port" and "http://host:port/v1".
        return value.removesuffix("/v1")


class OpenAICompatibleProvider(Provider):
    """POSTs to ``{base_url}/v1/chat/completions``."""

    kind = "openai_compatible"
    Params = OpenAICompatibleParams

    def __init__(
        self,
        model: str,
        params: OpenAICompatibleParams | None = None,
        *,
        client: httpx.Client | None = None,
        sleep: Any = time.sleep,
    ) -> None:
        super().__init__(model, params)
        self._client = client
        self._client_lock = threading.Lock()
        self._sleep = sleep

    @property
    def url(self) -> str:
        return f"{self.params.base_url}/v1/chat/completions"

    @property
    def client(self) -> httpx.Client:
        with self._client_lock:  # httpx.Client is thread-safe; share one connection pool
            if self._client is None:
                self._client = httpx.Client(timeout=self.params.timeout_s)
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.params.api_key_env:
            key = os.environ.get(self.params.api_key_env)
            if not key:
                raise ProviderError(
                    f"environment variable {self.params.api_key_env} is not set", kind="config"
                )
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def build_body(self, request: Request) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False}
        for key in ("temperature", "top_p", "max_tokens", "seed"):
            value = getattr(self.params, key)
            if value is not None:
                body[key] = value
        body.update(self.params.extra_body)
        return body

    def complete(self, request: Request) -> Completion:
        body = self.build_body(request)
        headers = self._headers()
        attempts = self.params.max_retries + 1
        start = time.perf_counter()
        for attempt in range(attempts):
            last = attempt == attempts - 1
            wait: float | None = None
            try:
                response = self.client.post(self.url, json=body, headers=headers)
            except httpx.TransportError as exc:
                if last:
                    raise ProviderError(
                        f"connection error to {self.url}: {exc}", kind="connection", retryable=True
                    ) from exc
            else:
                if response.status_code < 400:
                    latency = time.perf_counter() - start
                    return self._parse(response, request, latency)
                if response.status_code not in _RETRYABLE_STATUS or last:
                    raise _status_error(response)
                wait = retry_after_s(response)
            if wait is None:
                wait = self.params.retry_backoff_s * (2**attempt)
            self._sleep(min(wait, self.params.max_retry_wait_s))
        raise AssertionError("unreachable")  # pragma: no cover

    def _parse(self, response: httpx.Response, request: Request, latency: float) -> Completion:
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"unexpected response shape from {self.url}: {response.text[:200]!r}",
                kind="bad_response",
            ) from exc
        text = message.get("content") or ""
        refusal_text = message.get("refusal")
        usage = data.get("usage") or {}
        prompt_text = (request.system or "") + request.prompt
        return Completion(
            text="" if refusal_text else text,
            input_tokens=int(usage.get("prompt_tokens") or estimate_tokens(prompt_text)),
            output_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
            latency_s=latency,
            stop_reason="refusal" if refusal_text else choice.get("finish_reason"),
            refusal=bool(refusal_text),
            served_by=data.get("model") or self.model,
        )


def retry_after_s(response: httpx.Response) -> float | None:
    """Seconds the server asked us to wait (``Retry-After``, delta-seconds form only)."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None  # HTTP-date form: fall back to exponential backoff
    return max(seconds, 0.0)


def _status_error(response: httpx.Response) -> ProviderError:
    status = response.status_code
    kind = "rate_limit" if status == 429 else "server" if status >= 500 else "client"
    return ProviderError(
        f"HTTP {status} from {response.request.url}: {response.text[:200]}",
        kind=kind,
        retryable=status in _RETRYABLE_STATUS,
    )
