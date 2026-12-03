"""``json_fields``: parse model output as JSON and compare selected fields (partial credit)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from ..jsonutil import JSONExtractionError, extract_json
from .base import Scorer, ScorerContext, ScoreResult, ScorerOptions, register_scorer, truncate

if TYPE_CHECKING:
    from ..tasks import Case

_MISSING = object()


class JsonFieldsOptions(ScorerOptions):
    fields: list[str] | None = Field(
        default=None,
        description="Dotted paths to compare (e.g. `dose` or `order.dose`). "
        "Defaults to every top-level key of `expected`.",
    )
    ignore_case: bool = True
    normalize_whitespace: bool = True
    numeric_tol: float = Field(default=1e-9, ge=0)


def get_path(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return _MISSING
    return current


@register_scorer
class JsonFieldsScorer(Scorer):
    name = "json_fields"
    description = (
        "Parse output as JSON (```json fences and surrounding prose tolerated) and compare "
        "selected fields to `expected`; score = fraction of fields that match."
    )
    Options: ClassVar[type[ScorerOptions]] = JsonFieldsOptions

    def _fields(self, case: Case) -> list[str]:
        opts: JsonFieldsOptions = self.options  # type: ignore[assignment]
        return list(opts.fields) if opts.fields else list(case.expected)

    def check_case(self, case: Case) -> None:
        if not isinstance(case.expected, dict) or not case.expected:
            raise ValueError("`json_fields` needs `expected` to be a non-empty mapping")
        missing = [f for f in self._fields(case) if get_path(case.expected, f) is _MISSING]
        if missing:
            raise ValueError(f"`expected` lacks field(s): {', '.join(missing)}")

    def _normalize(self, value: Any) -> Any:
        opts: JsonFieldsOptions = self.options  # type: ignore[assignment]
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, int | float):
            return float(value)
        if isinstance(value, str):
            text = " ".join(value.split()) if opts.normalize_whitespace else value
            text = text.strip().rstrip(".")
            try:
                return float(text)
            except ValueError:
                return text.casefold() if opts.ignore_case else text
        if isinstance(value, list):
            return [self._normalize(v) for v in value]
        if isinstance(value, dict):
            return {str(k): self._normalize(v) for k, v in value.items()}
        return value

    def _equal(self, expected: Any, actual: Any) -> bool:
        a, b = self._normalize(expected), self._normalize(actual)
        if isinstance(a, float) and isinstance(b, float):
            opts: JsonFieldsOptions = self.options  # type: ignore[assignment]
            return math.isclose(a, b, rel_tol=0.0, abs_tol=opts.numeric_tol)
        return a == b

    def score(self, output: str, case: Case, ctx: ScorerContext | None = None) -> ScoreResult:
        fields = self._fields(case)
        try:
            parsed = extract_json(output)
        except JSONExtractionError:
            return self.result(0.0, "output is not valid JSON", fields=dict.fromkeys(fields, False))
        if not isinstance(parsed, dict):
            return self.result(0.0, f"expected a JSON object, got {type(parsed).__name__}")

        outcome: dict[str, bool] = {}
        problems: list[str] = []
        for path in fields:
            expected = get_path(case.expected, path)
            actual = get_path(parsed, path)
            if actual is _MISSING:
                outcome[path] = False
                problems.append(f"{path}: missing")
            elif self._equal(expected, actual):
                outcome[path] = True
            else:
                outcome[path] = False
                problems.append(
                    f"{path}: expected {truncate(expected, 40)!r}, got {truncate(actual, 40)!r}"
                )
        value = sum(outcome.values()) / len(fields)
        return self.result(value, "; ".join(problems), fields=outcome)
