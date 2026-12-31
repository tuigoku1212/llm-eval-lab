"""Provider registry.

Add a provider by subclassing :class:`Provider` and registering it in ``PROVIDERS``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .anthropic_provider import AnthropicProvider
from .base import Completion, Provider, ProviderParams, Request, Turn
from .fake import FakeProvider
from .openai_compatible import OpenAICompatibleProvider

if TYPE_CHECKING:
    from ..config import ModelSpec

PROVIDERS: dict[str, type[Provider]] = {
    cls.kind: cls for cls in (AnthropicProvider, OpenAICompatibleProvider, FakeProvider)
}


def get_provider_class(kind: str) -> type[Provider]:
    try:
        return PROVIDERS[kind]
    except KeyError:
        known = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"unknown provider {kind!r}; available: {known}") from None


def build_provider(spec: ModelSpec, **deps: Any) -> Provider:
    """Instantiate the provider for a model spec. ``deps`` (e.g. ``client=``) are injected."""
    cls = get_provider_class(spec.provider)
    params = cls.Params.model_validate(spec.params)
    return cls(spec.model, params, **deps)  # type: ignore[call-arg]


__all__ = [
    "PROVIDERS",
    "AnthropicProvider",
    "Completion",
    "FakeProvider",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderParams",
    "Request",
    "Turn",
    "build_provider",
    "get_provider_class",
]
