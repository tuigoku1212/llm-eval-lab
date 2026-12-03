"""Test helpers: case/task builders and a fake Anthropic client (no network, ever)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from llm_eval_lab.tasks import Case, Task, parse_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_case(**kwargs: Any) -> Case:
    kwargs.setdefault("input", "question")
    return Case.model_validate(kwargs)


def make_task(scorer: dict[str, Any], cases: list[dict[str, Any]], **extra: Any) -> Task:
    return parse_task({"name": extra.pop("name", "t"), "scorer": scorer, "cases": cases, **extra})


# ---------------------------------------------------------------------------- fake Anthropic


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def anthropic_response(
    text: str = "Answer: 42",
    *,
    model: str = "claude-opus-5-5",
    stop_reason: str = "end_turn",
    category: str | None = None,
    input_tokens: int = 120,
    output_tokens: int = 30,
    iterations: list[Any] | None = None,
) -> SimpleNamespace:
    """Shape-compatible stand-in for ``anthropic.types.Message`` / ``BetaMessage``."""
    content = [SimpleNamespace(type="thinking", thinking="")]
    if stop_reason != "refusal":
        content.append(text_block(text))
    return SimpleNamespace(
        content=content,
        model=model,
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if stop_reason == "refusal" else None,
        usage=SimpleNamespace(
            input_tokens=input_tokens, output_tokens=output_tokens, iterations=iterations
        ),
    )


class _Endpoint:
    def __init__(self, owner: FakeAnthropicClient, name: str) -> None:
        self._owner, self._name = owner, name

    def create(self, **kwargs: Any) -> Any:
        self._owner.calls.append((self._name, kwargs))
        outcome = self._owner.responses.pop(0) if self._owner.responses else anthropic_response()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeAnthropicClient:
    """Records calls to ``messages.create`` and ``beta.messages.create``."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.messages = _Endpoint(self, "messages")
        self.beta = SimpleNamespace(messages=_Endpoint(self, "beta.messages"))
