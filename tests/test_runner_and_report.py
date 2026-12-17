from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_eval_lab.config import ModelSpec, PromptVariant, parse_run_config
from llm_eval_lab.errors import ConfigError, ProviderError
from llm_eval_lab.providers import AnthropicProvider, Provider, build_provider
from llm_eval_lab.providers.base import Completion, Request
from llm_eval_lab.report import (
    aggregate,
    cost_per_solved,
    load_run,
    md_table,
    percentile,
    render_leaderboard,
    render_markdown,
    summarize,
    tag_breakdown,
    write_report,
)
from llm_eval_lab.runner import (
    Evaluator,
    ResultRow,
    RunMeta,
    TaskInfo,
    build_request,
    run_eval,
)

from .helpers import FakeAnthropicClient, anthropic_response, make_task

# ---------------------------------------------------------------------------- statistics


def test_percentile_interpolates() -> None:
    assert percentile([], 50) is None
    assert percentile([3.0], 95) == 3.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_md_table_escapes_pipes_and_newlines() -> None:
    table = md_table(["a", "b"], [("x|y", "line1\nline2")], "lr")
    assert table.splitlines() == ["| a | b |", "|---|--:|", "| x\\|y | line1 line2 |"]


def test_cost_per_solved_needs_a_price_and_a_solved_case() -> None:
    assert cost_per_solved(0.12, 4) == pytest.approx(0.03)
    assert cost_per_solved(0.12, 0) is None  # money spent, nothing solved: no rate
    assert cost_per_solved(None, 4) is None  # no price for the model
    assert cost_per_solved(0.0, 4) == 0.0  # zero price, e.g. a local model
    assert cost_per_solved(0.0, 0) is None


def _scored_row(case_id: str, passed: bool, cost_usd: float | None) -> ResultRow:
    return ResultRow(
        run_id="r",
        model="m",
        provider="fake",
        model_id="m",
        variant="default",
        task="t",
        case_id=case_id,
        prompt="p",
        scorer="exact",
        score=float(passed),
        passed=passed,
        cost_usd=cost_usd,
    )


def _leaderboard_cells(table: str) -> dict[str, str]:
    header, _, row = table.splitlines()

    def split(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip("|").split("|")]

    return dict(zip(split(header), split(row), strict=True))


@pytest.mark.parametrize(
    ("costs", "passes", "value", "cell"),
    [
        pytest.param([0.01, 0.01, 0.01], [True, True, False], 0.015, "$0.0150", id="priced"),
        pytest.param([4e-5, 4e-5, 4e-5], [True, True, False], 6e-5, "$0.000060", id="sub-cent"),
        pytest.param([0.02, 0.02], [False, False], None, "none solved", id="none-solved"),
        pytest.param([None, None], [True, False], None, "n/a", id="no-price"),
        pytest.param([0.0, 0.0], [True, False], 0.0, "free", id="free"),
        pytest.param([0.0, 0.0], [False, False], None, "none solved", id="free-none-solved"),
        pytest.param([None, None], [False, False], None, "none solved", id="no-price-none-solved"),
    ],
)
def test_leaderboard_cost_per_solved_case(
    costs: list[float | None], passes: list[bool], value: float | None, cell: str
) -> None:
    rows = [
        _scored_row(f"c{i}", passed, cost)
        for i, (cost, passed) in enumerate(zip(costs, passes, strict=True))
    ]
    entry = {"rank": 1, "name": "m", **aggregate(rows)}
    assert entry["cost_per_solved_usd"] == (value if value is None else pytest.approx(value))

    cells = _leaderboard_cells(render_leaderboard({"leaderboard": [entry]}))
    assert cells["Cost per solved case"] == cell
    # The existing cost column keeps its meaning: the total, whatever was solved.
    priced = [c for c in costs if c is not None]
    assert cells["Est. cost"] == (f"${sum(priced):.4f}" if priced else "n/a")


# ---------------------------------------------------------------------------- request building


def test_build_request_applies_prompt_variants() -> None:
    task = make_task(
        {"type": "exact"},
        [{"input": "2+2", "expected": "4"}],
        system="Base.",
        prompt_template="Q: {input}",
    )
    case = task.cases[0]
    plain = build_request(task, case, PromptVariant(name="default"))
    assert (plain.system, plain.prompt) == ("Base.", "Q: 2+2")
    appended = build_request(task, case, PromptVariant(name="v", system_append="Be terse."))
    assert appended.system == "Base.\n\nBe terse."
    replaced = build_request(
        task, case, PromptVariant(name="v", system="New.", template="<q>{input}</q>")
    )
    assert (replaced.system, replaced.prompt) == ("New.", "<q>2+2</q>")
    assert plain.hints == {"expected": "4", "reference": None, "scorer": "exact"}


# ---------------------------------------------------------------------------- evaluator

TASK = make_task(
    {"type": "numeric_tolerance"},
    [
        {"id": "a", "input": "1+1", "expected": 2},
        {"id": "b", "input": "2+2", "expected": 4},
        {"id": "c", "input": "3+3", "expected": 6},
    ],
    name="math",
)


class ScriptedProvider(Provider):
    """Returns scripted completions per prompt (or raises)."""

    kind = "scripted"

    def __init__(self, model: str, script: dict[str, Any]) -> None:
        super().__init__(model)
        self.script = script

    def complete(self, request: Request) -> Completion:
        outcome = self.script[request.prompt]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _config(models: list[dict[str, Any]], **extra: Any):
    return parse_run_config({"models": models, "tasks": ["unused"], **extra})


def test_evaluator_scores_refusals_fallbacks_and_errors() -> None:
    script = {
        "1+1": Completion(text="Answer: 2", input_tokens=1_000_000, output_tokens=0),
        "2+2": Completion(text="", refusal=True, refusal_category="bio", stop_reason="refusal"),
        "3+3": ProviderError("HTTP 503", kind="server", retryable=True),
    }
    config = _config(
        [{"provider": "fake", "model": "m"}], pricing={"m": {"input": 2.0, "output": 8.0}}
    )
    evaluator = Evaluator(
        config,
        [TASK],
        use_cache=False,
        provider_factory=lambda spec: ScriptedProvider(spec.model, script),
    )
    rows = {r.case_id: r for r in evaluator.run("rid")}
    assert rows["a"].passed
    assert rows["a"].score_meta == {"extracted": 2.0}
    assert rows["a"].cost_usd == pytest.approx(2.0)
    assert rows["b"].refusal
    assert not rows["b"].passed
    assert rows["b"].detail == "model refused (bio); not scored"
    assert rows["c"].error == "HTTP 503"
    assert rows["c"].error_kind == "server"


def test_evaluator_with_anthropic_provider_flags_fallbacks() -> None:
    fallback_usage = [type("It", (), {"type": "fallback_message"})()]
    client = FakeAnthropicClient(
        anthropic_response("Answer: 2", model="claude-opus-5-5"),
        anthropic_response("Answer: 4", model="claude-opus-5", iterations=fallback_usage),
        anthropic_response(stop_reason="refusal", category="cyber"),
    )
    config = _config([{"provider": "anthropic", "model": "claude-opus-5-5"}], concurrency=1)

    def factory(spec: ModelSpec) -> Provider:
        return build_provider(spec, client=client)

    evaluator = Evaluator(config, [TASK], use_cache=False, provider_factory=factory)
    rows = {r.case_id: r for r in evaluator.run("rid")}
    assert all(call[0] == "beta.messages" for call in client.calls)
    assert rows["b"].fallback_ran
    assert rows["b"].served_by == "claude-opus-5"
    assert rows["b"].passed
    assert rows["c"].refusal
    assert rows["c"].refusal_category == "cyber"
    # Opus 5.5 is in the default price table: 120 in / 30 out at $4 / $20 per 1M.
    assert rows["a"].cost_usd == pytest.approx((120 * 4 + 30 * 20) / 1e6)


def test_evaluator_runs_every_prompt_variant() -> None:
    config = _config(
        [{"provider": "fake", "model": "m"}],
        prompts=[{"name": "base"}, {"name": "terse", "system_append": "Be terse."}],
    )
    rows = Evaluator(config, [TASK], use_cache=False).run("rid")
    assert len(rows) == 6
    assert {r.variant for r in rows} == {"base", "terse"}
    assert all(r.passed for r in rows)


# ---------------------------------------------------------------------------- end to end


@pytest.fixture
def demo_run(repo_root: Path, tmp_path: Path):
    return run_eval(
        repo_root / "configs" / "demo.yaml",
        base_dir=repo_root,
        output_dir=tmp_path / "runs",
        cache_dir=tmp_path / "cache",
    )


def test_demo_run_end_to_end(demo_run) -> None:
    run_dir = demo_run.run_dir
    for name in ("run.json", "results.jsonl", "summary.json", "report.md"):
        assert (run_dir / name).is_file()

    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert len(rows) == 3 * summary["scope"]["cases"]
    per_tag = summary["per_tag"]
    assert per_tag["vietnamese"]["cases"] == 10
    assert [e["name"] for e in per_tag["vietnamese"]["entries"]] == [
        "fake-large",
        "fake-medium",
        "fake-small",
    ]
    summary = json.loads((run_dir / "summary.json").read_text())
    board = summary["leaderboard"]
    assert [e["name"] for e in board] == ["fake-large", "fake-medium", "fake-small"]
    assert [e["rank"] for e in board] == [1, 2, 3]
    assert board[0]["pass_rate"] >= board[1]["pass_rate"] >= board[2]["pass_rate"]
    assert all(e["cost_usd"] > 0 for e in board)
    for e in board:
        assert e["cost_per_solved_usd"] == pytest.approx(e["cost_usd"] / e["passed"])
    assert all(e["p95_latency_s"] >= e["p50_latency_s"] for e in board)
    assert summary["totals"]["refusals"] >= 1
    assert summary["totals"]["fallbacks"] >= 1
    assert set(summary["per_task"]) == {"clinical-extraction-synthetic", "reasoning-mini"}

    report = (run_dir / "report.md").read_text()
    for heading in (
        "# Eval report: demo",
        "## Leaderboard",
        "| Cost per solved case |",
        "## Per-task breakdown",
        "## Per-tag breakdown",
        "## Refusals and fallbacks",
        "## Failures",
        "```diff",
        "fake-large-fallback",
    ):
        assert heading in report


def test_demo_rerun_is_served_from_cache_with_identical_scores(
    demo_run, repo_root: Path, tmp_path: Path
) -> None:
    again = run_eval(
        repo_root / "configs" / "demo.yaml",
        base_dir=repo_root,
        output_dir=tmp_path / "runs",
        cache_dir=tmp_path / "cache",
    )
    assert again.run_dir != demo_run.run_dir
    assert all(r.cached for r in again.rows)
    assert again.summary["totals"]["spend_usd"] == 0
    assert [(r.case_id, r.score) for r in again.rows] == [
        (r.case_id, r.score) for r in demo_run.rows
    ]

    fresh = run_eval(
        repo_root / "configs" / "demo.yaml",
        base_dir=repo_root,
        output_dir=tmp_path / "runs",
        cache_dir=tmp_path / "cache",
        use_cache=False,
    )
    assert not any(r.cached for r in fresh.rows)


def test_report_regenerates_from_run_dir(demo_run) -> None:
    run_dir = demo_run.run_dir
    (run_dir / "report.md").unlink()
    path, summary = write_report(run_dir, max_failures=1)
    text = path.read_text()
    assert "Showing 1 of" in text
    assert summary == json.loads((run_dir / "summary.json").read_text())


def test_report_multi_variant_names_and_no_failures() -> None:
    config = _config(
        [{"provider": "fake", "model": "m"}],
        prompts=[{"name": "base"}, {"name": "alt", "template": "Now: {input}"}],
    )
    evaluator = Evaluator(config, [TASK], use_cache=False)
    rows = evaluator.run("rid")
    meta = RunMeta(
        run_id="rid",
        name="t",
        created_at="2026-01-01T00:00:00+00:00",
        models=config.models,
        prompts=config.prompts,
        tasks=[TaskInfo(name="math", cases=3, path="x")],
        pricing={},
        use_cache=False,
        concurrency=1,
    )
    summary = summarize(meta, rows)
    assert {e["name"] for e in summary["leaderboard"]} == {"m [base]", "m [alt]"}
    text = render_markdown(meta, rows, summary)
    assert "No failures." in text
    assert "## Refusals and fallbacks" not in text
    assert "n/a" in text  # unpriced model


def test_report_cost_per_solved_for_free_and_unpriced_models() -> None:
    config = _config(
        [{"provider": "fake", "model": "local"}, {"provider": "fake", "model": "mystery"}],
        pricing={"local": {"input": 0, "output": 0}},
    )
    rows = Evaluator(config, [TASK], use_cache=False).run("rid")
    meta = RunMeta(
        run_id="rid",
        name="t",
        created_at="2026-01-01T00:00:00+00:00",
        models=config.models,
        prompts=config.prompts,
        tasks=[TaskInfo(name="math", cases=3, path="x")],
        pricing={},
        use_cache=False,
        concurrency=1,
    )
    summary = summarize(meta, rows)
    board = {e["name"]: e for e in summary["leaderboard"]}
    assert board["local"]["passed"] == board["mystery"]["passed"] == 3
    # Zero price is a known cost of $0; a missing price is unknown. JSON keeps them apart.
    assert (board["local"]["cost_usd"], board["local"]["cost_per_solved_usd"]) == (0.0, 0.0)
    assert (board["mystery"]["cost_usd"], board["mystery"]["cost_per_solved_usd"]) == (None, None)
    assert summary["per_task"]["math"][0]["cost_per_solved_usd"] is not None

    text = render_markdown(meta, rows, summary)
    assert "| $0.0000 | free | - |" in text
    assert "| n/a | n/a | - |" in text
    assert "*free* at a zero price" in text


def test_load_run_rejects_non_run_dir(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not a run directory"):
        load_run(tmp_path)


def test_run_eval_with_relative_task_paths(tmp_path: Path) -> None:
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "t.yaml").write_text(
        yaml.safe_dump(
            {"name": "t", "scorer": {"type": "exact"}, "cases": [{"input": "q", "expected": "q"}]}
        )
    )
    (tmp_path / "cfg.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "tiny",
                "models": [{"provider": "fake", "model": "echo"}],
                "tasks": ["tasks/*.yaml"],
            }
        )
    )
    outcome = run_eval(tmp_path / "cfg.yaml", base_dir=tmp_path)
    assert outcome.run_dir.parent == tmp_path / "runs"
    assert (tmp_path / ".cache" / "llm-eval").is_dir()
    assert outcome.summary["leaderboard"][0]["pass_rate"] == 1.0


def test_anthropic_provider_is_default_model() -> None:
    assert AnthropicProvider().model == "claude-opus-5-5"


def test_llm_judge_runs_through_evaluator_and_cache(tmp_path: Path) -> None:
    task = make_task(
        {
            "type": "llm_judge",
            "judge": {"provider": "fake", "model": "fake-judge"},
            "rubric": "Must mention the capital.",
        },
        [{"id": "q1", "input": "Capital of France?", "reference": "Paris is the capital."}],
        name="judged",
    )
    config = _config([{"provider": "fake", "model": "m"}])
    first = Evaluator(config, [task], use_cache=True, cache_dir=tmp_path).run("r1")
    assert first[0].passed
    assert first[0].score_meta["judge"] == "fake-judge"
    second = Evaluator(config, [task], use_cache=True, cache_dir=tmp_path)
    rows = second.run("r2")
    assert rows[0].cached
    assert second.cache is not None
    assert second.cache.hits == 2  # candidate answer and judge verdict


def test_tag_breakdown_skips_tags_on_every_case() -> None:
    def row(model: str, case_id: str, tags: list[str], passed: bool) -> ResultRow:
        return ResultRow(
            run_id="r",
            model=model,
            provider="fake",
            model_id=model,
            variant="baseline",
            task="t",
            case_id=case_id,
            tags=tags,
            prompt="p",
            scorer="exact",
            score=float(passed),
            passed=passed,
        )

    rows = [
        row("a", "c1", ["all", "vi"], True),
        row("a", "c2", ["all"], False),
        row("b", "c1", ["all", "vi"], False),
        row("b", "c2", ["all"], True),
    ]
    by_contestant = {("a", "baseline"): rows[:2], ("b", "baseline"): rows[2:]}
    leaderboard = [
        {"name": "a", "model": "a", "variant": "baseline"},
        {"name": "b", "model": "b", "variant": "baseline"},
    ]
    out = tag_breakdown(rows, leaderboard, by_contestant)
    assert list(out) == ["vi"]
    assert out["vi"]["cases"] == 1
    assert [(e["name"], e["pass_rate"]) for e in out["vi"]["entries"]] == [("a", 1.0), ("b", 0.0)]
