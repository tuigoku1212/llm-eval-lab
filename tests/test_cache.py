from __future__ import annotations

from pathlib import Path

from llm_eval_lab.cache import ResponseCache, cached_complete
from llm_eval_lab.providers import AnthropicProvider, FakeProvider, OpenAICompatibleProvider
from llm_eval_lab.providers.anthropic_provider import AnthropicParams
from llm_eval_lab.providers.base import Completion, Provider, Request
from llm_eval_lab.providers.openai_compatible import OpenAICompatibleParams


class CountingProvider(Provider):
    kind = "counting"

    def __init__(self, model: str = "m") -> None:
        super().__init__(model)
        self.calls = 0

    def complete(self, request: Request) -> Completion:
        self.calls += 1
        return Completion(text=f"reply #{self.calls}", input_tokens=3, output_tokens=2)


def _key(provider: Provider, request: Request) -> str:
    return ResponseCache.make_key(provider.cache_identity(), request)


def test_key_is_stable_and_sensitive_to_inputs() -> None:
    p = AnthropicProvider("claude-opus-5-5")
    req = Request(prompt="hi", system="sys")
    assert _key(p, req) == _key(AnthropicProvider("claude-opus-5-5"), Request("hi", "sys"))
    variants = [
        _key(AnthropicProvider("claude-sonnet-5-5"), req),
        _key(AnthropicProvider("claude-opus-5-5", AnthropicParams(effort="high")), req),
        _key(p, Request(prompt="hi!", system="sys")),
        _key(p, Request(prompt="hi", system=None)),
        _key(OpenAICompatibleProvider("claude-opus-5-5"), req),
    ]
    assert _key(p, req) not in variants
    assert len(set(variants)) == len(variants)


def test_key_ignores_non_semantic_params() -> None:
    req = Request(prompt="hi")
    base = OpenAICompatibleProvider("m", OpenAICompatibleParams(temperature=0))
    tweaked = OpenAICompatibleProvider(
        "m", OpenAICompatibleParams(temperature=0, timeout_s=5, max_retries=0, api_key_env="K")
    )
    assert _key(base, req) == _key(tweaked, req)
    hotter = OpenAICompatibleProvider("m", OpenAICompatibleParams(temperature=0.7))
    assert _key(base, req) != _key(hotter, req)


def test_put_get_roundtrip_and_layout(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    completion = Completion(text="ok", input_tokens=5, output_tokens=1, served_by="x")
    cache.put("ab" + "0" * 62, completion)
    assert (tmp_path / "ab" / ("ab" + "0" * 62 + ".json")).is_file()
    assert cache.get("ab" + "0" * 62) == completion
    assert cache.get("cd" + "0" * 62) is None
    assert (cache.hits, cache.misses) == (1, 1)
    assert len(cache) == 1
    assert not list(tmp_path.rglob(".tmp-*"))


def test_corrupt_entry_is_a_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    key = "ef" + "1" * 62
    cache.path_for(key).parent.mkdir(parents=True)
    cache.path_for(key).write_text("{not json")
    assert cache.get(key) is None


def test_cached_complete_calls_provider_once(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    provider = CountingProvider()
    first, hit1 = cached_complete(provider, Request("q"), cache)
    second, hit2 = cached_complete(provider, Request("q"), cache)
    assert (hit1, hit2) == (False, True)
    assert first == second
    assert provider.calls == 1
    _, hit3 = cached_complete(provider, Request("q"), None)
    assert not hit3
    assert provider.calls == 2


def test_fake_provider_keys_on_hints(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    fake = FakeProvider("fake")
    a, _ = cached_complete(fake, Request("q", hints={"expected": 1, "scorer": "exact"}), cache)
    b, hit = cached_complete(fake, Request("q", hints={"expected": 2, "scorer": "exact"}), cache)
    assert not hit
    assert (a.text, b.text) == ("1", "2")
