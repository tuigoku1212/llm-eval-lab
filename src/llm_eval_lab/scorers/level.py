"""``level``: reads one level off an ordered scale and checks it against a floor or ceiling.

Some answers are not right or wrong but *enough* or *not enough*: how urgent a symptom is,
how severe an incident is, how risky a change is. The task asks the model to end with a line
such as ``ACTION: same_day``; this scorer reads that line and compares it with ``expected``:

* ``expected: same_day`` - exactly this level;
* ``expected: {at_least: same_day}`` - this level or higher (a safety floor);
* ``expected: {at_most: appointment}`` - this level or lower (a false-alarm check);
* both keys - a range.

A reply without a readable level scores 0 and is marked ``unreadable``, so a report can tell
"gave the wrong level" from "dropped the format".
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field, field_validator

from .base import Scorer, ScorerContext, ScoreResult, ScorerOptions, register_scorer, truncate

if TYPE_CHECKING:
    from ..tasks import Case

_BOUNDS = ("at_least", "at_most")


class LevelOptions(ScorerOptions):
    levels: list[str] = Field(min_length=2, description="The scale, lowest level first.")
    label: str = Field(default="ACTION", min_length=1, description="Word before the level.")

    @field_validator("levels")
    @classmethod
    def _distinct(cls, value: list[str]) -> list[str]:
        if len({_key(v) for v in value}) != len(value):
            raise ValueError("levels must be distinct")
        return value


def _key(level: str) -> str:
    """``Same-day``, ``same day`` and ``same_day`` are one level."""
    return re.sub(r"[\s_-]+", "_", level.strip()).casefold()


@register_scorer
class LevelScorer(Scorer):
    name = "level"
    description = "The level after `label:` meets `expected`: exact, `at_least` and/or `at_most`."
    Options: ClassVar[type[ScorerOptions]] = LevelOptions

    def __init__(self, options: ScorerOptions | None = None, **kwargs: Any) -> None:
        super().__init__(options, **kwargs)
        opts: LevelOptions = self.options  # type: ignore[assignment]
        self._rank = {_key(level): i for i, level in enumerate(opts.levels)}
        # Longest first, so `same_day_urgent` is not read as `same_day`.
        names = sorted(self._rank, key=len, reverse=True)
        one = "|".join(re.escape(n).replace("_", r"[\s_-]+") for n in names)
        self._label = re.compile(rf"\b{re.escape(opts.label)}\b[\s*_`]*[:\uff1a]", re.IGNORECASE)
        self._level = re.compile(rf"[\W_]*({one})(?![^\W_])", re.IGNORECASE)
        # "home or appointment", "home | appointment": the model hedged or echoed the options.
        self._second = re.compile(
            rf"[\s*_`]*(?:[|/,]|or\b|to\b)[\s*_`]*(?:{one})(?![^\W_])", re.IGNORECASE
        )

    def fake_hints(self) -> dict[str, Any]:
        opts: LevelOptions = self.options  # type: ignore[assignment]
        return {"levels": opts.levels, "label": opts.label}

    def _bounds(self, expected: Any) -> tuple[int, int]:
        """``expected`` as an inclusive (lowest, highest) pair of positions on the scale."""
        if isinstance(expected, str):
            position = self._position(expected)
            return position, position
        if not isinstance(expected, dict) or not expected or set(expected) - set(_BOUNDS):
            raise ValueError("`level` needs `expected`: a level, or `at_least` / `at_most`")
        low = self._position(expected["at_least"]) if "at_least" in expected else 0
        high = self._position(expected["at_most"]) if "at_most" in expected else len(self._rank) - 1
        if low > high:
            raise ValueError("`at_least` is above `at_most`")
        if low == 0 and high == len(self._rank) - 1:
            raise ValueError("`expected` accepts every level, so it checks nothing")
        return low, high

    def _position(self, level: Any) -> int:
        try:
            return self._rank[_key(str(level))]
        except KeyError:
            opts: LevelOptions = self.options  # type: ignore[assignment]
            raise ValueError(
                f"unknown level {level!r}; the scale is: {', '.join(opts.levels)}"
            ) from None

    def check_case(self, case: Case) -> None:
        self._bounds(case.expected)

    def score(self, output: str, case: Case, ctx: ScorerContext | None = None) -> ScoreResult:
        opts: LevelOptions = self.options  # type: ignore[assignment]
        low, high = self._bounds(case.expected)
        labels = list(self._label.finditer(output))
        if not labels:
            return self.result(0.0, f"no `{opts.label}:` line", unreadable=True)
        rest = output[labels[-1].end() :]  # the last one is the answer
        found = self._level.match(rest)
        if found is None:
            return self.result(
                0.0, f"no known level after `{opts.label}:`: {truncate(rest)!r}", unreadable=True
            )
        if self._second.match(rest, found.end()):
            return self.result(0.0, f"more than one level: {truncate(rest)!r}", unreadable=True)
        position = self._rank[_key(found.group(1))]
        got = opts.levels[position]
        if low <= position <= high:
            return self.result(1.0, level=got)
        if position < low:
            wanted = f"needs at least `{opts.levels[low]}`"
        else:
            wanted = f"needs at most `{opts.levels[high]}`"
        return self.result(0.0, f"answered `{got}`, {wanted}", level=got)
