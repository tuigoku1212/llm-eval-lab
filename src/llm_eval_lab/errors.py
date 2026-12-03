"""Exception types shared across the package."""

from __future__ import annotations

from pydantic import ValidationError


class LLMEvalError(Exception):
    """Base class for all llm-eval-lab errors."""


class ConfigError(LLMEvalError):
    """A run config or task file is missing, malformed, or fails validation."""


class ProviderError(LLMEvalError):
    """A provider call failed after the provider's own retry policy was exhausted.

    ``kind`` is a short machine-readable label (``rate_limit``, ``server``, ``client``,
    ``connection``, ``bad_response``) and ``retryable`` records whether a later re-run
    could plausibly succeed. Both end up in the result row so failures stay diagnosable.
    """

    def __init__(self, message: str, *, kind: str = "error", retryable: bool = False) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


def format_validation_error(err: ValidationError, source: str) -> str:
    """Render a pydantic ``ValidationError`` as a compact, human-friendly message."""
    lines = [f"{source}: {err.error_count()} validation error(s)"]
    for item in err.errors(include_url=False):
        loc = ".".join(str(part) for part in item["loc"]) or "<root>"
        msg = item["msg"].removeprefix("Value error, ")
        lines.append(f"  - {loc}: {msg}")
    return "\n".join(lines)
