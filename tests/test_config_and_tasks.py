from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_eval_lab.config import load_run_config, parse_run_config
from llm_eval_lab.errors import ConfigError
from llm_eval_lab.tasks import load_task, load_tasks, parse_task

from .helpers import make_task

FAKE = {"provider": "fake", "model": "m"}


def _config(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"models": [FAKE], "tasks": ["tasks/*.yaml"]}
    data.update(overrides)
    return data


# ---------------------------------------------------------------------------- run configs


@pytest.mark.parametrize("name", ["demo.yaml", "anthropic.yaml", "ollama.yaml"])
def test_shipped_configs_validate(repo_root: Path, name: str) -> None:
    config = load_run_config(repo_root / "configs" / name)
    tasks = load_tasks(config.resolve_task_paths(repo_root))
    assert {t.name for t in tasks} == {"clinical-extraction-synthetic", "reasoning-mini"}


def test_demo_config_needs_no_api_key(repo_root: Path) -> None:
    config = load_run_config(repo_root / "configs" / "demo.yaml")
    assert {m.provider for m in config.models} == {"fake"}


def test_params_are_filled_with_provider_defaults() -> None:
    config = parse_run_config(
        _config(models=[{"provider": "anthropic", "model": "claude-opus-5-5"}])
    )
    params = config.models[0].params
    assert params["effort"] == "medium"
    assert params["max_tokens"] == 16000
    assert params["fallbacks"] == "default"
    assert config.models[0].name == "claude-opus-5-5"


@pytest.mark.parametrize("knob", ["temperature", "top_p", "top_k", "thinking"])
def test_anthropic_rejects_sampling_knobs_with_clear_message(knob: str) -> None:
    bad = {"provider": "anthropic", "model": "claude-opus-5-5", "params": {knob: 0.2}}
    with pytest.raises(ConfigError) as info:
        parse_run_config(_config(models=[bad]), "cfg.yaml")
    message = str(info.value)
    assert message.startswith("cfg.yaml: 1 validation error(s)")
    assert f"models.0: params: `{knob}`" in message
    assert "effort" in message


def test_yaml_bare_off_disables_fallbacks() -> None:
    data = yaml.safe_load(
        "models:\n"
        "  - {provider: anthropic, model: claude-opus-5-5, params: {fallbacks: off}}\n"
        "tasks: [x]\n"
    )
    assert parse_run_config(data).models[0].params["fallbacks"] == "off"


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"models": [{"provider": "nope", "model": "m"}]}, "unknown provider 'nope'"),
        ({"models": []}, "models: List should have at least 1 item"),
        ({"models": [FAKE, FAKE]}, "duplicate model label(s): m"),
        ({"prompts": [{"name": "a"}, {"name": "a"}]}, "duplicate prompt variant name(s): a"),
        ({"prompts": [{"name": "v", "template": "no placeholder"}]}, "{input}"),
        ({"concurrency": 0}, "concurrency: Input should be greater than or equal to 1"),
        ({"surprise": 1}, "surprise: Extra inputs are not permitted"),
        (
            {"models": [{"provider": "fake", "model": "m", "params": {"accuracy": 2}}]},
            "params.accuracy: Input should be less than or equal to 1",
        ),
        (
            {
                "models": [
                    {
                        "provider": "openai_compatible",
                        "model": "m",
                        "params": {"base_url": "localhost:11434"},
                    }
                ]
            },
            "base_url must start with http",
        ),
    ],
)
def test_run_config_validation_errors(overrides: dict[str, Any], fragment: str) -> None:
    with pytest.raises(ConfigError) as info:
        parse_run_config(_config(**overrides))
    assert fragment in str(info.value)


def test_openai_base_url_accepts_v1_suffix() -> None:
    spec = {"provider": "openai_compatible", "model": "m", "params": {"base_url": "http://h/v1/"}}
    assert parse_run_config(_config(models=[spec])).models[0].params["base_url"] == "http://h"


def test_load_run_config_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="file not found"):
        load_run_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_run_config(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just a string")
    with pytest.raises(ConfigError, match="expected a mapping"):
        load_run_config(scalar)


def test_task_globs_resolve_and_report_misses(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("x: 1")
    (tmp_path / "b.yaml").write_text("x: 1")
    config = parse_run_config(_config(tasks=["*.yaml", "a.yaml"]))
    assert [p.name for p in config.resolve_task_paths(tmp_path)] == ["a.yaml", "b.yaml"]
    with pytest.raises(ConfigError, match="matched no files"):
        parse_run_config(_config(tasks=["nothing-*.yaml"])).resolve_task_paths(tmp_path)


# ---------------------------------------------------------------------------- tasks


def test_shipped_task_packs(repo_root: Path) -> None:
    clinical = load_task(repo_root / "tasks" / "clinical-extraction-synthetic.yaml")
    assert 40 <= len(clinical.cases) <= 60
    assert clinical.scorer.type == "json_fields"
    raw = (repo_root / "tasks" / "clinical-extraction-synthetic.yaml").read_text()
    assert "SYNTHETIC DATA" in raw
    ids = [case.id for case in clinical.cases]
    assert len(ids) == len(set(ids))
    for case in clinical.cases:
        vietnamese = "vietnamese" in case.tags
        marker = "[GHI CHÚ GIẢ LẬP]" if vietnamese else "[SYNTHETIC NOTE]"
        assert case.input.startswith(marker), case.id
        assert "synthetic" in case.tags
        assert set(case.expected) == {"medication", "dose", "route", "frequency"}

    reasoning = load_task(repo_root / "tasks" / "reasoning-mini.yaml")
    assert reasoning.scorer.type == "numeric_tolerance"
    assert {reasoning.scorer_config_for(c).type for c in reasoning.cases} == {
        "numeric_tolerance",
        "regex",
    }


def test_case_ids_are_generated_and_prompt_template_applied() -> None:
    task = make_task(
        {"type": "exact"},
        [{"input": "a", "expected": "A"}, {"input": "b {x}", "expected": "B"}],
        prompt_template='Q: {input}\nReply as {"answer": ...}',
    )
    assert [c.id for c in task.cases] == ["case-01", "case-02"]
    assert task.render_prompt(task.cases[1]) == 'Q: b {x}\nReply as {"answer": ...}'


@pytest.mark.parametrize(
    ("data", "fragment"),
    [
        (
            {"cases": [{"input": "q"}]},
            "each case needs `expected` or `reference`",
        ),
        (
            {"scorer": {"type": "json_fields"}, "cases": [{"input": "q", "expected": "flat"}]},
            "cases[0] (case-01): `json_fields` needs `expected` to be a non-empty mapping",
        ),
        (
            {"cases": [{"id": "x", "input": "q", "expected": 1}] * 2},
            "duplicate case id(s): x",
        ),
        ({"scorer": {"type": "bleu"}}, "unknown scorer 'bleu'"),
        ({"scorer": {"type": "exact", "ignorecase": True}}, "ignorecase: Extra inputs"),
        ({"name": "has space"}, "name: String should match pattern"),
        ({"prompt_template": "no placeholder"}, "prompt_template must contain"),
        (
            {"cases": [{"input": "q", "expected": "a", "scorer": {"type": "numeric_tolerance"}}]},
            "cases[0] (case-01): `numeric_tolerance` expected must be a number",
        ),
    ],
)
def test_task_validation_errors(data: dict[str, Any], fragment: str) -> None:
    base: dict[str, Any] = {
        "name": "t",
        "scorer": {"type": "exact"},
        "cases": [{"input": "q", "expected": "a"}],
    }
    base.update(data)
    with pytest.raises(ConfigError) as info:
        parse_task(base, "tasks/t.yaml")
    assert str(info.value).startswith("tasks/t.yaml:")
    assert fragment in str(info.value)


def test_duplicate_task_names_across_files(tmp_path: Path) -> None:
    body = "name: same\nscorer: {type: exact}\ncases: [{input: q, expected: a}]\n"
    (tmp_path / "one.yaml").write_text(body)
    (tmp_path / "two.yaml").write_text(body)
    with pytest.raises(ConfigError, match="already defined"):
        load_tasks([tmp_path / "one.yaml", tmp_path / "two.yaml"])
