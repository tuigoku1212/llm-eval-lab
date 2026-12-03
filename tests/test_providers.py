from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import pytest

from llm_eval_lab.config import ModelSpec
from llm_eval_lab.errors import ProviderError
from llm_eval_lab.providers import (
    AnthropicProvider,
    FakeProvider,
    OpenAICompatibleProvider,
    build_provider,
)
from llm_eval_lab.providers.anthropic_provider import FALLBACK_BETA, AnthropicParams
from llm_eval_lab.providers.base import Request
from llm_eval_lab.providers.fake import FakeParams
from llm_eval_lab.providers.openai_compatible import OpenAICompatibleParams

from .helpers import FakeAnthropicClient, anthropic_response

# ---------------------------------------------------------------------------- openai_compatible


def _openai_ok(content: str = "Answer: 4", **extra: Any) -> dict[str, Any]:
    message = {"role": "assistant", "content": content, **extra}
    return {
        "model": "llama3.2:latest",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 21, "completion_tokens": 4},
    }


def _openai(handler: Any, **params: Any) -> OpenAICompatibleProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    defaults = {"base_url": "http://localhost:11434", "retry_backoff_s": 0}
    return OpenAICompatibleProvider(
        "llama3.2", OpenAICompatibleParams(**{**defaults, **params}), client=client
    )


def test_openai_compatible_request_shape_and_parsing() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_openai_ok())

    provider = _openai(handler, temperature=0, seed=7, extra_body={"keep_alive": "5m"})
    completion = provider.complete(Request(prompt="2+2?", system="Be brief."))

    assert str(seen[0].url) == "http://localhost:11434/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body == {
        "model": "llama3.2",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "2+2?"},
        ],
        "stream": False,
        "temperature": 0,
        "seed": 7,
        "keep_alive": "5m",
    }
    assert "authorization" not in seen[0].headers
    assert completion.text == "Answer: 4"
    assert (completion.input_tokens, completion.output_tokens) == (21, 4)
    assert completion.stop_reason == "stop"
    assert completion.served_by == "llama3.2:latest"
    assert not completion.refusal


def test_openai_compatible_bearer_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_openai_ok())

    monkeypatch.setenv("TEST_GATEWAY_KEY", "test-token")
    _openai(handler, api_key_env="TEST_GATEWAY_KEY").complete(Request("q"))
    assert seen[0].headers["authorization"] == "Bearer test-token"

    monkeypatch.delenv("TEST_GATEWAY_KEY")
    with pytest.raises(ProviderError, match="TEST_GATEWAY_KEY is not set"):
        _openai(handler, api_key_env="TEST_GATEWAY_KEY").complete(Request("q"))


def test_openai_compatible_retries_transient_errors() -> None:
    statuses = iter([503, 429, 200])
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, json=_openai_ok() if status == 200 else {"error": "busy"})

    provider = _openai(handler, max_retries=2, retry_backoff_s=0.5)
    provider._sleep = sleeps.append
    assert provider.complete(Request("q")).text == "Answer: 4"
    assert sleeps == [0.5, 1.0]


def test_openai_compatible_honours_retry_after() -> None:
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "3"}, json={"error": "slow down"}),
            httpx.Response(429, headers={"Retry-After": "600"}, json={"error": "slow down"}),
            httpx.Response(503, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
            httpx.Response(200, json=_openai_ok()),
        ]
    )
    sleeps: list[float] = []
    provider = _openai(lambda request: next(responses), max_retries=3, retry_backoff_s=0.5)
    provider._sleep = sleeps.append
    assert provider.complete(Request("q")).text == "Answer: 4"
    # server-requested wait, then capped at max_retry_wait_s, then HTTP-date -> backoff
    assert sleeps == [3.0, 60.0, 2.0]


@pytest.mark.parametrize(
    ("status", "kind", "retryable", "calls"),
    [(400, "client", False, 1), (500, "server", True, 3), (429, "rate_limit", True, 3)],
)
def test_openai_compatible_status_errors(
    status: int, kind: str, retryable: bool, calls: int
) -> None:
    count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        return httpx.Response(status, text="nope")

    with pytest.raises(ProviderError) as info:
        _openai(handler, max_retries=2).complete(Request("q"))
    assert (info.value.kind, info.value.retryable, count) == (kind, retryable, calls)
    assert f"HTTP {status}" in str(info.value)


def test_openai_compatible_connection_error_and_bad_shape() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderError) as info:
        _openai(refuse, max_retries=1).complete(Request("q"))
    assert info.value.kind == "connection"

    with pytest.raises(ProviderError) as info:
        _openai(lambda r: httpx.Response(200, json={"oops": True})).complete(Request("q"))
    assert info.value.kind == "bad_response"


def test_openai_compatible_refusal_field_and_missing_usage() -> None:
    payload = _openai_ok(content=None, refusal="I can't help with that.")
    del payload["usage"]
    completion = _openai(lambda r: httpx.Response(200, json=payload)).complete(Request("q"))
    assert completion.refusal
    assert completion.stop_reason == "refusal"
    assert completion.text == ""
    assert completion.input_tokens > 0  # estimated when the server omits usage


# ---------------------------------------------------------------------------- anthropic


def test_anthropic_default_request_uses_beta_fallbacks_and_effort() -> None:
    client = FakeAnthropicClient(anthropic_response("Answer: 42"))
    provider = AnthropicProvider("claude-opus-5-5", client=client)
    completion = provider.complete(Request(prompt="6*7?", system="Be brief."))

    endpoint, kwargs = client.calls[0]
    assert endpoint == "beta.messages"
    assert kwargs == {
        "model": "claude-opus-5-5",
        "max_tokens": 16000,
        "messages": [{"role": "user", "content": "6*7?"}],
        "output_config": {"effort": "medium"},
        "system": "Be brief.",
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }
    for forbidden in ("temperature", "top_p", "top_k", "thinking"):
        assert forbidden not in kwargs
    assert completion.text == "Answer: 42"  # thinking blocks are skipped
    assert (completion.input_tokens, completion.output_tokens) == (120, 30)
    assert completion.served_by == "claude-opus-5-5"
    assert not completion.fallback_ran
    assert not completion.refusal


def test_anthropic_fallbacks_off_uses_plain_messages_create() -> None:
    client = FakeAnthropicClient()
    params = AnthropicParams(fallbacks="off", effort="high", max_tokens=2048)
    AnthropicProvider("claude-opus-5-5", params, client=client).complete(Request("q"))
    endpoint, kwargs = client.calls[0]
    assert endpoint == "messages"
    assert "fallbacks" not in kwargs
    assert "betas" not in kwargs
    assert "system" not in kwargs
    assert kwargs["output_config"] == {"effort": "high"}
    assert kwargs["max_tokens"] == 2048


def test_anthropic_skips_fallbacks_for_models_without_server_fallback() -> None:
    client = FakeAnthropicClient(anthropic_response(model="claude-haiku-5-5"))
    AnthropicProvider("claude-haiku-5-5", client=client).complete(Request("q"))
    assert client.calls[0][0] == "messages"


def test_anthropic_refusal_is_recorded_not_scored() -> None:
    client = FakeAnthropicClient(anthropic_response(stop_reason="refusal", category="bio"))
    completion = AnthropicProvider(client=client).complete(Request("q"))
    assert completion.refusal
    assert completion.refusal_category == "bio"
    assert completion.stop_reason == "refusal"
    assert completion.text == ""


def test_anthropic_refusal_without_category() -> None:
    response = anthropic_response(stop_reason="refusal")
    response.stop_details = None
    completion = AnthropicProvider(client=FakeAnthropicClient(response)).complete(Request("q"))
    assert completion.refusal
    assert completion.refusal_category is None


def test_anthropic_detects_fallback_served_response() -> None:
    iterations = [
        SimpleNamespace(type="message", input_tokens=100, output_tokens=0),
        SimpleNamespace(type="fallback_message", input_tokens=100, output_tokens=40),
    ]
    response = anthropic_response("ok", model="claude-opus-5", iterations=iterations)
    completion = AnthropicProvider(client=FakeAnthropicClient(response)).complete(Request("q"))
    assert completion.fallback_ran
    assert completion.served_by == "claude-opus-5"
    assert completion.text == "ok"


def _http_response(status: int) -> httpx2.Response:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return httpx2.Response(status, request=request)


@pytest.mark.parametrize(
    ("error", "kind", "retryable"),
    [
        (anthropic.RateLimitError("slow down", response=_http_response(429), body=None),
         "rate_limit", True),
        (anthropic.InternalServerError("boom", response=_http_response(500), body=None),
         "server", True),
        (anthropic.BadRequestError("bad", response=_http_response(400), body=None),
         "client", False),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")),
         "connection", True),
        (anthropic.APITimeoutError(request=httpx2.Request("POST", "https://x")),
         "connection", True),
    ],
)  # fmt: skip
def test_anthropic_error_mapping(error: Exception, kind: str, retryable: bool) -> None:
    provider = AnthropicProvider(client=FakeAnthropicClient(error))
    with pytest.raises(ProviderError) as info:
        provider.complete(Request("q"))
    assert (info.value.kind, info.value.retryable) == (kind, retryable)
    assert info.value.__cause__ is error
    assert len(provider.client.calls) == 1  # no second retry loop on top of the SDK


def test_anthropic_builds_real_client_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []

    class Recorder:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", Recorder)
    provider = AnthropicProvider(params=AnthropicParams(max_retries=4, timeout_s=30))
    assert created == []
    assert isinstance(provider.client, Recorder)
    assert created == [{"max_retries": 4, "timeout": 30.0}]
    _ = AnthropicProvider().client
    assert created[-1] == {"max_retries": 2}  # no timeout passed unless configured


def test_build_provider_injects_dependencies() -> None:
    client = FakeAnthropicClient()
    spec = ModelSpec(provider="anthropic", model="claude-sonnet-5-5", params={"effort": "low"})
    provider = build_provider(spec, client=client)
    assert isinstance(provider, AnthropicProvider)
    assert provider.params.effort == "low"
    assert provider.client is client


# ---------------------------------------------------------------------------- fake


def test_fake_provider_is_deterministic_and_respects_accuracy() -> None:
    hints = {"expected": 408, "scorer": "numeric_tolerance"}
    good = FakeProvider("f", FakeParams(accuracy=1.0))
    bad = FakeProvider("f", FakeParams(accuracy=0.0))
    first = good.complete(Request("17*24?", hints=hints))
    assert first == good.complete(Request("17*24?", hints=hints))
    assert first.text.endswith("Answer: 408")
    assert "408" not in bad.complete(Request("17*24?", hints=hints)).text
    assert first.latency_s > 0


def test_fake_provider_json_answers_and_refusals() -> None:
    expected = {"medication": "metformin", "route": "oral"}
    hints = {"expected": expected, "scorer": "json_fields"}
    text = FakeProvider("f").complete(Request("note", hints=hints)).text
    assert text.startswith("```json")
    refusing = FakeProvider("f", FakeParams(refusal_rate=1.0)).complete(Request("q", hints=hints))
    assert refusing.refusal
    assert refusing.stop_reason == "refusal"
    fallback = FakeProvider("f", FakeParams(fallback_rate=1.0)).complete(Request("q", hints=hints))
    assert fallback.fallback_ran
    assert fallback.served_by == "f-fallback"
