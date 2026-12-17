from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_eval_lab import __version__
from llm_eval_lab.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def _in_repo(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo_root)


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_list_scorers() -> None:
    result = runner.invoke(app, ["list-scorers"])
    assert result.exit_code == 0
    for name in ("exact", "contains", "regex", "json_fields", "numeric_tolerance", "llm_judge"):
        assert name in result.output


def test_validate_demo() -> None:
    result = runner.invoke(app, ["validate", "configs/demo.yaml"])
    assert result.exit_code == 0
    assert "OK: 3 model(s)" in result.output


def test_validate_reports_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "models: [{provider: anthropic, model: claude-opus-5-5, params: {temperature: 0}}]\n"
        "tasks: [tasks/*.yaml]\n"
    )
    result = runner.invoke(app, ["validate", str(bad)])
    assert result.exit_code == 2
    assert "temperature" in result.output


def test_run_and_report(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    result = runner.invoke(app, ["run", "configs/demo.yaml", "-o", str(out), "--no-cache", "-q"])
    assert result.exit_code == 0, result.output
    assert "| 1 | `fake-large` |" in result.output
    assert "| Cost per solved case |" in result.output
    assert "Report:" in result.output
    (run_dir,) = out.iterdir()
    assert (run_dir / "report.md").is_file()

    result = runner.invoke(app, ["report", str(run_dir), "--max-failures", "2"])
    assert result.exit_code == 0
    assert "## Leaderboard" in result.output
    assert "Showing 2 of" in result.output


def test_run_fail_under_gate(tmp_path: Path) -> None:
    args = ["run", "configs/demo.yaml", "-o", str(tmp_path), "--no-cache", "-q"]
    failing = runner.invoke(app, [*args, "--fail-under", "0.9"])
    assert failing.exit_code == 1
    assert "fake-small" in failing.output
    passing = runner.invoke(app, [*args, "--fail-under", "0.1"])
    assert passing.exit_code == 0


def test_report_on_missing_dir(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", str(tmp_path / "nope")])
    assert result.exit_code == 2
    assert "not a run directory" in result.output
