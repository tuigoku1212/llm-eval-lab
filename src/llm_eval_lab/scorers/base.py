"""Scorer interface and registry.

A scorer turns (model output, case) into a :class:`ScoreResult` with a score in [0, 1].
Adding one takes a class with a ``name``, an ``Options`` model and a ``score`` method::

    @register_scorer
    class StartsWith(Scorer):
        name = "starts_with"
        description = "Output starts with `expected`."

        def score(self, output, case, ctx=None):
            return self.result(float(output.strip().startswith(str(case.expected))))
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

if TYPE_CHECKING:
    from ..config import ModelSpec
    from ..providers.base import Completion, Request
    from ..tasks import Case


class ScorerOptions(BaseModel):
    """Options shared by all scorers. Subclass to add scorer-specific options."""

    model_config = ConfigDict(extra="forbid")

    pass_threshold: float = Field(
        default=1.0, ge=0, le=1, description="A case passes when score >= pass_threshold."
    )


@dataclass
class ScoreResult:
    score: float
    passed: bool
    detail: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScorerContext:
    """Services available to scorers that need to call a model (e.g. ``llm_judge``)."""

    complete: Callable[[ModelSpec, Request], Completion] | None = None


class Scorer(ABC):
    name: ClassVar[str]
    description: ClassVar[str] = ""
    Options: ClassVar[type[ScorerOptions]] = ScorerOptions

    def __init__(self, options: ScorerOptions | None = None, **kwargs: Any) -> None:
        self.options = options if options is not None else self.Options(**kwargs)

    def check_case(self, case: Case) -> None:  # noqa: B027 - optional hook
        """Validate that a case is scorable by this scorer; raise ``ValueError`` if not."""

    def fake_hints(self) -> dict[str, Any]:
        """Extra hints the offline ``fake`` provider needs to answer in this scorer's format."""
        return {}

    @abstractmethod
    def score(self, output: str, case: Case, ctx: ScorerContext | None = None) -> ScoreResult:
        """Score one model output against one case."""

    def result(self, score: float, detail: str = "", **meta: Any) -> ScoreResult:
        score = min(1.0, max(0.0, float(score)))
        passed = score + 1e-9 >= self.options.pass_threshold
        return ScoreResult(score=score, passed=passed, detail=detail, meta=meta)


_REGISTRY: dict[str, type[Scorer]] = {}


def register_scorer(cls: type[Scorer]) -> type[Scorer]:
    """Class decorator that makes a scorer available by its ``name`` in task files."""
    if not getattr(cls, "name", None):
        raise TypeError(f"{cls.__name__} must define a non-empty `name`")
    _REGISTRY[cls.name] = cls
    return cls


def get_scorer_class(name: str) -> type[Scorer]:
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown scorer {name!r}; available: {known}") from None


def available_scorers() -> list[type[Scorer]]:
    return [_REGISTRY[name] for name in sorted(_REGISTRY)]


def build_scorer(name: str, options: dict[str, Any] | None = None) -> Scorer:
    """Instantiate a scorer, turning option errors into a readable ``ValueError``."""
    cls = get_scorer_class(name)
    try:
        opts = cls.Options.model_validate(options or {})
    except ValidationError as err:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'options'}: "
            f"{e['msg'].removeprefix('Value error, ')}"
            for e in err.errors(include_url=False)
        )
        raise ValueError(f"scorer {name!r}: {problems}") from None
    return cls(opts)


def truncate(text: str, limit: int = 80) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
