"""Scorer registry. Importing this package registers the built-in scorers."""

from __future__ import annotations

from . import json_fields, level, llm_judge, text  # noqa: F401 - imported for registration side effects
from .base import (
    Scorer,
    ScorerContext,
    ScoreResult,
    ScorerOptions,
    available_scorers,
    build_scorer,
    get_scorer_class,
    register_scorer,
)

__all__ = [
    "ScoreResult",
    "Scorer",
    "ScorerContext",
    "ScorerOptions",
    "available_scorers",
    "build_scorer",
    "get_scorer_class",
    "register_scorer",
]
