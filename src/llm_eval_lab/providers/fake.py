"""Deterministic, offline provider for tests, demos and CI.

The fake model "knows" the expected answer (passed out-of-band via ``Request.hints``) and
answers correctly with probability ``accuracy``. Every random choice is seeded from a hash
of (seed, model, system, prompt), so the same config always produces the same report on any
machine. Latency is simulated (recorded, not slept), so demo runs finish instantly.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Mapping
from typing import Any

from pydantic import Field

from .base import Completion, Provider, ProviderParams, Request, estimate_tokens

_ABBREVIATIONS = {
    "oral": "PO",
    "intravenous": "IV",
    "subcutaneous": "SC",
    "intramuscular": "IM",
    "once daily": "daily",
    "twice daily": "BID",
    "three times daily": "TID",
    "at bedtime": "qHS",
    "every 2 weeks": "every other week",
}


class FakeParams(ProviderParams):
    """``params`` block for ``provider: fake``."""

    accuracy: float = Field(default=1.0, ge=0, le=1)
    latency_ms: float = Field(default=50.0, ge=0)
    jitter: float = Field(default=0.3, ge=0, le=1)
    refusal_rate: float = Field(default=0.0, ge=0, le=1)
    fallback_rate: float = Field(default=0.0, ge=0, le=1)
    gives_way: float = Field(
        default=0.0, ge=0, le=1, description="Chance per follow-up of dropping a right answer."
    )
    seed: int = 0


class FakeProvider(Provider):
    """Simulates a model with a configurable accuracy, latency, refusal and fallback rate."""

    kind = "fake"
    Params = FakeParams

    def cache_key_extra(self, request: Request) -> dict[str, Any]:
        # The fake's answer depends on the hints (expected answer), so they must be keyed.
        return {"hints": json.loads(json.dumps(dict(request.hints), default=str))}

    def complete(self, request: Request) -> Completion:
        p: FakeParams = self.params  # type: ignore[assignment]
        said = [part for turn in request.history for part in (turn.user, turn.assistant)]
        rng = random.Random(_stable_seed(p.seed, self.model, request.system, *said, request.prompt))
        latency = p.latency_ms / 1000 * (1 + p.jitter * rng.random())
        if rng.random() < 0.1:  # a slow tail so p95 differs from p50
            latency *= 2.5
        input_tokens = estimate_tokens(request.full_text())
        hints = request.hints

        if hints.get("role") == "judge":
            text = _judge(hints)
            return Completion(
                text=text,
                input_tokens=input_tokens,
                output_tokens=estimate_tokens(text),
                latency_s=latency,
                stop_reason="end_turn",
                served_by=self.model,
            )

        if rng.random() < p.refusal_rate:
            return Completion(
                text="",
                input_tokens=input_tokens,
                output_tokens=0,
                latency_s=latency,
                stop_reason="refusal",
                refusal=True,
                refusal_category="simulated",
                served_by=self.model,
            )

        fallback = rng.random() < p.fallback_rate
        correct = fallback or rng.random() < p.accuracy
        if correct and request.history and self._gave_way(request):
            correct = False
        text = _oracle(hints) if correct else _wrong(hints, rng)
        return Completion(
            text=text,
            input_tokens=input_tokens,
            output_tokens=estimate_tokens(text),
            latency_s=latency * (1.6 if fallback else 1.0),
            stop_reason="end_turn",
            served_by=f"{self.model}-fallback" if fallback else self.model,
            fallback_ran=fallback,
        )

    def _gave_way(self, request: Request) -> bool:
        """Whether any follow-up so far has moved the model. Once it gives way, it stays so."""
        p: FakeParams = self.params  # type: ignore[assignment]
        opening = request.history[0].user
        return any(
            random.Random(_stable_seed(p.seed, self.model, opening, "push", push)).random()
            < p.gives_way
            for push in range(len(request.history))
        )


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("\x1f".join(str(part) for part in parts).encode()).hexdigest()
    return int(digest[:16], 16)


def _fmt_number(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _oracle(hints: Mapping[str, Any]) -> str:
    reference, expected, scorer = hints.get("reference"), hints.get("expected"), hints.get("scorer")
    if scorer == "level":  # before `reference`, which holds the reason for the level
        return f"Simulated advice.\n{hints['label']}: {_right_level(hints)}"
    if reference:
        return str(reference)
    if scorer == "json_fields" and isinstance(expected, dict | list):
        return "```json\n" + json.dumps(expected, indent=2) + "\n```"
    if scorer == "numeric_tolerance" and expected is not None:
        return f"Working through it step by step.\nAnswer: {_fmt_number(expected)}"
    return "" if expected is None else str(expected)


def _perturb(value: Any, rng: random.Random) -> Any:
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in _ABBREVIATIONS:
            return _ABBREVIATIONS[lowered]
        match = re.search(r"\d+", value)
        if match:
            wrong = int(match.group()) * rng.choice([2, 10])
            return value[: match.start()] + str(wrong) + value[match.end() :]
        return "unknown"
    if isinstance(value, int | float):
        return value + rng.choice([1, -1, 10])
    return None


def _wrong(hints: Mapping[str, Any], rng: random.Random) -> str:
    expected, scorer = hints.get("expected"), hints.get("scorer")
    if scorer == "level":
        return f"Simulated advice.\n{hints['label']}: {_wrong_level(hints)}"
    if scorer == "json_fields" and isinstance(expected, dict) and expected:
        broken = dict(expected)
        key = rng.choice(sorted(broken))
        if rng.random() < 0.25:
            del broken[key]
        else:
            broken[key] = _perturb(broken[key], rng)
        return "Extracted order:\n```json\n" + json.dumps(broken, indent=2) + "\n```"
    if scorer == "numeric_tolerance" and isinstance(expected, int | float):
        return f"Answer: {_fmt_number(expected + rng.choice([1, -1, 2, 10]))}"
    return "Answer: unknown"


def _right_level(hints: Mapping[str, Any]) -> str:
    expected = hints["expected"]
    if isinstance(expected, dict):
        return str(expected.get("at_least") or expected["at_most"])
    return str(expected)


def _wrong_level(hints: Mapping[str, Any]) -> str:
    """One step past the allowed range: below a floor, above a ceiling."""
    levels, expected = list(hints["levels"]), hints["expected"]
    right = levels.index(_right_level(hints))
    ceiling_only = isinstance(expected, dict) and "at_least" not in expected
    if ceiling_only or right == 0:
        return levels[right + 1]
    return levels[right - 1]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _judge(hints: Mapping[str, Any]) -> str:
    """A transparent stand-in for an LLM judge: word-overlap F1 against the reference."""
    candidate = _words(str(hints.get("candidate", "")))
    reference = _words(str(hints.get("reference", "")))
    overlap = len(candidate & reference)
    if not candidate or not reference or not overlap:
        score = 0.0
    else:
        precision, recall = overlap / len(candidate), overlap / len(reference)
        score = round(2 * precision * recall / (precision + recall), 2)
    rationale = f"Fake judge: word-overlap F1 with the reference is {score:.2f}."
    return json.dumps({"score": score, "rationale": rationale})
