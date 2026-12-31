"""Provider interface: one synchronous ``complete`` call per request.

A request is a system prompt, the earlier turns of the conversation (if any) and the user's
latest message.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict


class ProviderParams(BaseModel):
    """Base class for each provider's validated ``params`` block."""

    model_config = ConfigDict(extra="forbid")

    #: Params that never change the model's output (timeouts, retry policy, ...).
    #: They are excluded from the response-cache key.
    NON_SEMANTIC: ClassVar[frozenset[str]] = frozenset()


@dataclass(frozen=True)
class Turn:
    """One finished exchange: what the user said and the text the model answered."""

    user: str
    assistant: str


@dataclass(frozen=True)
class Request:
    """A single prompt sent to a model, after zero or more earlier turns.

    ``history`` replays earlier turns as plain text, the same way for every provider: what
    the model said, not the hidden reasoning some APIs can take back.

    ``hints`` carries out-of-band information (expected answer, scorer type, request role).
    Real providers ignore it and it is never sent over the wire or used in the cache key;
    the deterministic ``fake`` provider uses it to simulate plausible answers.
    """

    prompt: str
    system: str | None = None
    hints: Mapping[str, Any] = field(default_factory=dict)
    history: tuple[Turn, ...] = ()

    def messages(self) -> list[dict[str, str]]:
        """The conversation as alternating user / assistant messages, ending with the user."""
        messages: list[dict[str, str]] = []
        for turn in self.history:
            messages.append({"role": "user", "content": turn.user})
            messages.append({"role": "assistant", "content": turn.assistant})
        messages.append({"role": "user", "content": self.prompt})
        return messages

    def full_text(self) -> str:
        """Everything the model reads, joined: used only to estimate token counts."""
        return (self.system or "") + "".join(m["content"] for m in self.messages())


@dataclass
class Completion:
    """Normalized provider response."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str | None = None
    refusal: bool = False
    refusal_category: str | None = None
    served_by: str | None = None
    fallback_ran: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Completion:
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)


class Provider(ABC):
    """Base class for model providers.

    Subclasses set ``kind`` (the name used in run configs) and ``Params`` (a pydantic
    model validating the ``params`` block), and implement :meth:`complete`.
    """

    kind: ClassVar[str]
    Params: ClassVar[type[ProviderParams]] = ProviderParams

    def __init__(self, model: str, params: ProviderParams | None = None) -> None:
        self.model = model
        self.params = params if params is not None else self.Params()

    @abstractmethod
    def complete(self, request: Request) -> Completion:
        """Send one request and return the normalized completion.

        Implementations raise :class:`~llm_eval_lab.errors.ProviderError` for failures
        that remain after their own retry policy.
        """

    def cache_identity(self) -> dict[str, Any]:
        """Everything about this provider that can change the output (used as cache key)."""
        semantic = self.params.model_dump(mode="json", exclude=set(self.Params.NON_SEMANTIC))
        return {"provider": self.kind, "model": self.model, "params": semantic}

    def cache_key_extra(self, request: Request) -> dict[str, Any]:
        """Extra request data that affects output beyond (system, prompt). Usually none."""
        return {}


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for providers that report none."""
    return max(1, (len(text) + 3) // 4) if text else 0
