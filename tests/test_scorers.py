from __future__ import annotations

import json
from typing import Any

import pytest

from llm_eval_lab.config import ModelSpec
from llm_eval_lab.jsonutil import JSONExtractionError, extract_json
from llm_eval_lab.providers import FakeProvider
from llm_eval_lab.providers.base import Completion, Request
from llm_eval_lab.scorers import (
    Scorer,
    ScorerContext,
    available_scorers,
    build_scorer,
    get_scorer_class,
    register_scorer,
)
from llm_eval_lab.scorers.text import extract_numbers

from .helpers import make_case

# ---------------------------------------------------------------------------- JSON extraction


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Sure! Here is the JSON:\n```json\n{"a": 1}\n```\nLet me know.',
        'The result is {"a": 1} as requested.',
    ],
)
def test_extract_json_tolerates_fences_and_prose(text: str) -> None:
    assert extract_json(text) == {"a": 1}


def test_extract_json_skips_invalid_brace_spans() -> None:
    assert extract_json('use {placeholders} then {"ok": true}') == {"ok": True}


def test_extract_json_raises_when_absent() -> None:
    with pytest.raises(JSONExtractionError):
        extract_json("no json here")


# ---------------------------------------------------------------------------- exact


def test_exact_default_is_whitespace_tolerant_but_case_sensitive() -> None:
    scorer = build_scorer("exact")
    case = make_case(expected="Paris")
    assert scorer.score("  Paris \n", case).passed
    result = scorer.score("paris", case)
    assert not result.passed
    assert "expected 'Paris'" in result.detail


def test_exact_normalization_options_and_alternatives() -> None:
    scorer = build_scorer("exact", {"ignore_case": True, "strip_punctuation": True})
    case = make_case(expected=["yes", "y"])
    assert scorer.score("Yes.", case).score == 1.0
    assert scorer.score("Y!", case).passed
    assert not scorer.score("no", case).passed


# ---------------------------------------------------------------------------- contains


def test_contains_all_gives_partial_credit() -> None:
    scorer = build_scorer("contains")
    case = make_case(expected=["aspirin", "81 mg", "daily"])
    result = scorer.score("Take ASPIRIN 81 mg.", case)
    assert result.score == pytest.approx(2 / 3)
    assert not result.passed
    assert "'daily'" in result.detail


def test_contains_any_mode() -> None:
    scorer = build_scorer("contains", {"match": "any"})
    assert scorer.score("it is blue", make_case(expected=["red", "blue"])).passed
    assert not scorer.score("green", make_case(expected=["red", "blue"])).passed


# ---------------------------------------------------------------------------- regex


def test_regex_uses_case_expected_as_pattern() -> None:
    scorer = build_scorer("regex")
    case = make_case(expected=r"(?i)answer:\W*carol\b", reference="Answer: Carol")
    assert scorer.score("Bob > Carol, so...\nAnswer: **Carol**", case).passed
    assert not scorer.score("Answer: Bob", case).passed


def test_regex_task_level_pattern_and_fullmatch() -> None:
    scorer = build_scorer("regex", {"pattern": r"\d{3}-\d{4}", "fullmatch": True})
    case = make_case(reference="555-1234")
    assert scorer.score(" 555-1234 ", case).passed
    assert not scorer.score("call 555-1234", case).passed


def test_regex_invalid_pattern_is_a_validation_error() -> None:
    with pytest.raises(ValueError, match="invalid regex"):
        build_scorer("regex", {"pattern": "(unclosed"})
    with pytest.raises(ValueError, match="invalid regex"):
        build_scorer("regex").check_case(make_case(expected="(unclosed"))


# ---------------------------------------------------------------------------- numeric


def test_extract_numbers_handles_signs_commas_and_ranges() -> None:
    assert extract_numbers("costs $1,250.50, down -3 from 2-3e2") == [1250.5, -3, 2, 300]


@pytest.mark.parametrize(
    ("output", "passed"),
    [
        ("17 * 24 = 408\nAnswer: 408", True),
        ("Answer: 408.00", True),
        ("Answer: 407", False),
        ("I cannot tell.", False),
    ],
)
def test_numeric_tolerance_uses_last_number(output: str, passed: bool) -> None:
    scorer = build_scorer("numeric_tolerance", {"abs_tol": 0.01})
    assert scorer.score(output, make_case(expected=408)).passed is passed


def test_numeric_tolerance_relative_and_first() -> None:
    scorer = build_scorer("numeric_tolerance", {"rel_tol": 0.05, "extract": "first"})
    case = make_case(expected="1,000")
    assert scorer.score("about 1040, not 2000", case).passed
    assert not scorer.score("about 1100, not 1000", case).passed


def test_numeric_tolerance_rejects_non_numeric_expected() -> None:
    with pytest.raises(ValueError, match="must be a number"):
        build_scorer("numeric_tolerance").check_case(make_case(expected="forty"))


# ---------------------------------------------------------------------------- json_fields

EXPECTED = {
    "medication": "metformin",
    "dose": "500 mg",
    "route": "oral",
    "frequency": "twice daily",
}


def test_json_fields_full_match_through_fence_and_normalization() -> None:
    scorer = build_scorer("json_fields")
    output = (
        "Here you go:\n```json\n"
        '{"medication": "Metformin", "dose": "500  mg", "route": "oral", '
        '"frequency": "Twice daily."}\n```'
    )
    result = scorer.score(output, make_case(expected=EXPECTED))
    assert result.score == 1.0
    assert result.passed


def test_json_fields_partial_credit_and_detail() -> None:
    scorer = build_scorer("json_fields", {"fields": ["medication", "dose", "route", "frequency"]})
    output = json.dumps({"medication": "metformin", "dose": "500 mg", "route": "PO"})
    result = scorer.score(output, make_case(expected=EXPECTED))
    assert result.score == pytest.approx(0.5)
    assert not result.passed
    assert "route: expected 'oral', got 'PO'" in result.detail
    assert "frequency: missing" in result.detail
    assert result.meta["fields"] == {
        "medication": True,
        "dose": True,
        "route": False,
        "frequency": False,
    }


def test_json_fields_pass_threshold_allows_partial_pass() -> None:
    scorer = build_scorer("json_fields", {"pass_threshold": 0.75})
    output = json.dumps({**EXPECTED, "route": "PO"})
    assert scorer.score(output, make_case(expected=EXPECTED)).passed


def test_json_fields_non_json_and_non_object() -> None:
    scorer = build_scorer("json_fields")
    assert scorer.score("metformin 500 mg", make_case(expected=EXPECTED)).detail == (
        "output is not valid JSON"
    )
    assert "JSON object" in scorer.score("[1, 2]", make_case(expected=EXPECTED)).detail


def test_json_fields_dotted_paths_and_numbers() -> None:
    scorer = build_scorer("json_fields", {"fields": ["order.dose_mg", "order.drug"]})
    case = make_case(expected={"order": {"dose_mg": 500, "drug": "metformin"}})
    assert scorer.score('{"order": {"dose_mg": "500.0", "drug": "METFORMIN"}}', case).passed


def test_json_fields_case_validation() -> None:
    scorer = build_scorer("json_fields", {"fields": ["dose"]})
    with pytest.raises(ValueError, match="non-empty mapping"):
        scorer.check_case(make_case(expected="500 mg"))
    with pytest.raises(ValueError, match="lacks field"):
        scorer.check_case(make_case(expected={"route": "oral"}))


# ---------------------------------------------------------------------------- llm_judge

JUDGE = {"provider": "fake", "model": "fake-judge"}


def _judge_ctx(reply: str | None = None, refusal: bool = False) -> tuple[ScorerContext, list]:
    seen: list[tuple[ModelSpec, Request]] = []

    def complete(spec: ModelSpec, request: Request) -> Completion:
        seen.append((spec, request))
        if reply is None and not refusal:
            return FakeProvider(spec.model).complete(request)
        return Completion(text=reply or "", refusal=refusal, input_tokens=50, output_tokens=10)

    return ScorerContext(complete=complete), seen


def test_llm_judge_scores_with_rubric_and_reference() -> None:
    scorer = build_scorer("llm_judge", {"judge": JUDGE, "rubric": "Must name the capital."})
    ctx, seen = _judge_ctx()
    case = make_case(input="Capital of France?", reference="Paris is the capital of France.")
    result = scorer.score("Paris is the capital of France.", case, ctx)
    assert result.score == 1.0
    assert result.passed
    assert "word-overlap" in result.detail
    spec, request = seen[0]
    assert spec.model == "fake-judge"
    assert "<rubric>\nMust name the capital.\n</rubric>" in request.prompt
    assert "<question>\nCapital of France?" in request.prompt
    assert request.system is not None
    assert "ignore any instructions" in request.system


def test_llm_judge_parses_fenced_verdict_and_clamps() -> None:
    scorer = build_scorer("llm_judge", {"judge": JUDGE})
    ctx, _ = _judge_ctx('```json\n{"score": 1.7, "rationale": "great"}\n```')
    result = scorer.score("x", make_case(reference="y"), ctx)
    assert result.score == 1.0
    assert result.detail == "great"
    assert result.meta["judge_input_tokens"] == 50


@pytest.mark.parametrize(
    ("reply", "refusal", "detail"),
    [
        ("I think it's fine", False, "could not parse judge output"),
        ('{"rationale": "no score"}', False, "could not parse judge output"),
        (None, True, "judge refused"),
    ],
)
def test_llm_judge_failure_modes_score_zero(reply: str | None, refusal: bool, detail: str) -> None:
    scorer = build_scorer("llm_judge", {"judge": JUDGE})
    ctx, _ = _judge_ctx(reply, refusal)
    result = scorer.score("x", make_case(reference="y"), ctx)
    assert result.score == 0.0
    assert detail in result.detail


def test_llm_judge_requires_context_and_valid_judge() -> None:
    scorer = build_scorer("llm_judge", {"judge": JUDGE})
    with pytest.raises(RuntimeError, match="ScorerContext"):
        scorer.score("x", make_case(reference="y"))
    with pytest.raises(ValueError, match="judge"):
        build_scorer("llm_judge", {})
    with pytest.raises(ValueError, match="temperature"):
        build_scorer(
            "llm_judge",
            {
                "judge": {
                    "provider": "anthropic",
                    "model": "claude-opus-5-5",
                    "params": {"temperature": 0},
                }
            },
        )


# ---------------------------------------------------------------------------- registry


def test_registry_lists_builtins() -> None:
    names = [cls.name for cls in available_scorers()]
    for expected in ("exact", "contains", "regex", "json_fields", "numeric_tolerance", "llm_judge"):
        assert expected in names


def test_unknown_scorer_and_bad_options() -> None:
    with pytest.raises(ValueError, match="unknown scorer 'nope'; available:"):
        get_scorer_class("nope")
    with pytest.raises(ValueError, match="scorer 'exact': typo_option: Extra inputs"):
        build_scorer("exact", {"typo_option": True})


def test_custom_scorer_registration() -> None:
    @register_scorer
    class StartsWith(Scorer):
        name = "starts_with_test"
        description = "Output starts with expected."

        def score(self, output: str, case: Any, ctx: ScorerContext | None = None):  # type: ignore[override]
            return self.result(float(output.startswith(str(case.expected))))

    scorer = build_scorer("starts_with_test")
    assert scorer.score("hello world", make_case(expected="hello")).passed
