"""Deterministic text scorers: ``exact``, ``contains``, ``regex``, ``numeric_tolerance``."""

from __future__ import annotations

import math
import re
import string
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field, field_validator

from .base import Scorer, ScorerContext, ScoreResult, ScorerOptions, register_scorer, truncate

if TYPE_CHECKING:
    from ..tasks import Case


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


# ---------------------------------------------------------------------------- exact


class ExactOptions(ScorerOptions):
    ignore_case: bool = False
    strip: bool = True
    collapse_whitespace: bool = True
    strip_punctuation: bool = Field(
        default=False, description="Strip leading/trailing punctuation before comparing."
    )


@register_scorer
class ExactScorer(Scorer):
    name = "exact"
    description = "Output equals `expected` (or any item of a list) after optional normalization."
    Options: ClassVar[type[ScorerOptions]] = ExactOptions

    def _norm(self, text: str) -> str:
        opts: ExactOptions = self.options  # type: ignore[assignment]
        if opts.collapse_whitespace:
            text = " ".join(text.split())
        if opts.strip:
            text = text.strip()
        if opts.strip_punctuation:
            text = text.strip(string.punctuation + " ")
        if opts.ignore_case:
            text = text.casefold()
        return text

    def check_case(self, case: Case) -> None:
        if case.expected is None:
            raise ValueError("`exact` needs `expected`")

    def score(self, output: str, case: Case, ctx: ScorerContext | None = None) -> ScoreResult:
        got = self._norm(output)
        accepted = [self._norm(v) for v in _as_list(case.expected)]
        if got in accepted:
            return self.result(1.0)
        return self.result(0.0, f"expected {truncate(accepted[0])!r}, got {truncate(got)!r}")


# ---------------------------------------------------------------------------- contains


class ContainsOptions(ScorerOptions):
    ignore_case: bool = True
    match: Literal["all", "any"] = Field(
        default="all",
        description="all: every expected substring must appear (partial credit); any: one.",
    )


@register_scorer
class ContainsScorer(Scorer):
    name = "contains"
    description = "Output contains the expected substring(s); `match: all` gives partial credit."
    Options: ClassVar[type[ScorerOptions]] = ContainsOptions

    def check_case(self, case: Case) -> None:
        if case.expected is None or _as_list(case.expected) == []:
            raise ValueError("`contains` needs `expected` (a string or list of strings)")

    def score(self, output: str, case: Case, ctx: ScorerContext | None = None) -> ScoreResult:
        opts: ContainsOptions = self.options  # type: ignore[assignment]
        needles = _as_list(case.expected)
        haystack = output.casefold() if opts.ignore_case else output
        found = [n for n in needles if (n.casefold() if opts.ignore_case else n) in haystack]
        missing = [n for n in needles if n not in found]
        any_mode = opts.match == "any"
        value = float(bool(found)) if any_mode else len(found) / len(needles)
        detail = "" if not missing or value == 1.0 else f"missing: {', '.join(map(repr, missing))}"
        return self.result(value, detail)


# ---------------------------------------------------------------------------- regex


class RegexOptions(ScorerOptions):
    pattern: str | None = Field(
        default=None, description="Task-wide pattern; otherwise each case's `expected` is used."
    )
    ignore_case: bool = False
    multiline: bool = True
    dotall: bool = False
    fullmatch: bool = False

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as err:
                raise ValueError(f"invalid regex {value!r}: {err}") from None
        return value


@register_scorer
class RegexScorer(Scorer):
    name = "regex"
    description = "Output matches a regular expression (`pattern` option or the case `expected`)."
    Options: ClassVar[type[ScorerOptions]] = RegexOptions

    def _pattern(self, case: Case) -> re.Pattern[str]:
        opts: RegexOptions = self.options  # type: ignore[assignment]
        flags = 0
        if opts.ignore_case:
            flags |= re.IGNORECASE
        if opts.multiline:
            flags |= re.MULTILINE
        if opts.dotall:
            flags |= re.DOTALL
        return re.compile(opts.pattern or str(case.expected), flags)

    def check_case(self, case: Case) -> None:
        opts: RegexOptions = self.options  # type: ignore[assignment]
        if opts.pattern is None and not isinstance(case.expected, str):
            raise ValueError("`regex` needs a `pattern` option or a string `expected`")
        try:
            self._pattern(case)
        except re.error as err:
            raise ValueError(f"invalid regex {case.expected!r}: {err}") from None

    def score(self, output: str, case: Case, ctx: ScorerContext | None = None) -> ScoreResult:
        opts: RegexOptions = self.options  # type: ignore[assignment]
        pattern = self._pattern(case)
        text = output.strip()
        matched = pattern.fullmatch(text) if opts.fullmatch else pattern.search(text)
        if matched:
            return self.result(1.0)
        return self.result(0.0, f"no match for /{pattern.pattern}/")


# ---------------------------------------------------------------------------- numeric


_NUMBER_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|(?<![\w.])[-+]?\.\d+"
)


def extract_numbers(text: str) -> list[float]:
    """All numbers in ``text`` (thousands separators allowed), in order of appearance."""
    return [float(m.group().replace(",", "")) for m in _NUMBER_RE.finditer(text)]


class NumericOptions(ScorerOptions):
    abs_tol: float = Field(default=1e-6, ge=0)
    rel_tol: float = Field(default=0.0, ge=0)
    extract: Literal["last", "first"] = Field(
        default="last", description="Which number in the output is the answer."
    )


@register_scorer
class NumericToleranceScorer(Scorer):
    name = "numeric_tolerance"
    description = "First/last number in the output is within abs_tol/rel_tol of `expected`."
    Options: ClassVar[type[ScorerOptions]] = NumericOptions

    @staticmethod
    def _expected(case: Case) -> float:
        value = case.expected
        if isinstance(value, bool) or value is None:
            raise ValueError("`numeric_tolerance` needs a numeric `expected`")
        try:
            return float(str(value).replace(",", ""))
        except ValueError:
            raise ValueError(
                f"`numeric_tolerance` expected must be a number, got {value!r}"
            ) from None

    def check_case(self, case: Case) -> None:
        self._expected(case)

    def score(self, output: str, case: Case, ctx: ScorerContext | None = None) -> ScoreResult:
        opts: NumericOptions = self.options  # type: ignore[assignment]
        expected = self._expected(case)
        numbers = extract_numbers(output)
        if not numbers:
            return self.result(0.0, "no number found in output")
        got = numbers[-1] if opts.extract == "last" else numbers[0]
        if math.isclose(got, expected, rel_tol=opts.rel_tol, abs_tol=opts.abs_tol):
            return self.result(1.0, extracted=got)
        return self.result(0.0, f"expected {expected:g}, got {got:g}", extracted=got)
