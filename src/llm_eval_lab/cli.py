"""``llm-eval`` command-line interface."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from . import __version__
from .config import load_run_config
from .errors import LLMEvalError
from .merge import merge_runs
from .report import render_leaderboard, write_report
from .runner import run_eval
from .scorers import available_scorers
from .tasks import load_tasks

app = typer.Typer(
    name="llm-eval",
    help="Eval-driven development for LLM prompts: define tasks in YAML, run them against "
    "models, get a scored report.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"llm-eval-lab {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """pytest for prompts."""


def _display(path: Path) -> str:
    """Show paths relative to the working directory when possible."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _fail(err: Exception) -> typer.Exit:
    typer.secho(f"error: {err}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=2)


class _Progress:
    """Lazily-created progress bar fed by the runner's (done, total) callback."""

    def __init__(self) -> None:
        self._bar: Any = None

    def __call__(self, done: int, total: int) -> None:
        if self._bar is None:
            self._bar = typer.progressbar(length=total, label="Evaluating", file=sys.stderr)
            self._bar.__enter__()
        self._bar.update(1)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.__exit__(None, None, None)


@app.command()
def run(
    config: Annotated[Path, typer.Argument(help="Run config YAML, e.g. configs/demo.yaml.")],
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Ignore and do not write the response cache.")
    ] = False,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", "-j", min=1, max=64, help="Parallel calls.")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Override the config's output_dir.")
    ] = None,
    max_failures: Annotated[
        int, typer.Option("--max-failures", min=0, help="Failures to detail in report.md.")
    ] = 20,
    fail_under: Annotated[
        float | None,
        typer.Option(
            "--fail-under",
            min=0.0,
            max=1.0,
            help="Exit 1 if any model's pass rate is below this (CI gate), e.g. 0.9.",
        ),
    ] = None,
    model: Annotated[
        list[str] | None,
        typer.Option("--model", "-m", help="Run only this model of the config (repeatable)."),
    ] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="No progress bar.")] = False,
) -> None:
    """Run every model in CONFIG against its tasks and write a report."""
    progress = None if quiet else _Progress()
    try:
        outcome = run_eval(
            config,
            use_cache=False if no_cache else None,
            output_dir=output_dir,
            concurrency=concurrency,
            progress=progress,
            max_failures=max_failures,
            only_models=model,
        )
    except LLMEvalError as err:
        raise _fail(err) from None
    finally:
        if progress is not None:
            progress.close()

    summary = outcome.summary
    totals = summary["totals"]
    typer.echo("")
    typer.echo(render_leaderboard(summary))
    typer.echo("")
    typer.echo(
        f"{summary['scope']['evaluations']} evaluations in {outcome.meta.duration_s:.2f}s | "
        f"cache hits: {totals['cache_hits']} | refusals: {totals['refusals']} | "
        f"fallbacks: {totals['fallbacks']} | errors: {totals['errors']}"
    )
    typer.echo(f"Report: {_display(outcome.run_dir / 'report.md')}")

    if fail_under is not None:
        below = [e for e in summary["leaderboard"] if e["pass_rate"] < fail_under]
        if below:
            names = ", ".join(f"{e['name']} ({e['pass_rate']:.1%})" for e in below)
            typer.secho(f"FAIL: pass rate below {fail_under:.1%}: {names}", fg="red", err=True)
            raise typer.Exit(code=1)


@app.command()
def report(
    run_dir: Annotated[Path, typer.Argument(help="A run directory, e.g. runs/<id>.")],
    max_failures: Annotated[
        int, typer.Option("--max-failures", min=0, help="Failures to detail in report.md.")
    ] = 20,
    show: Annotated[
        bool, typer.Option("--print/--no-print", help="Print the report to stdout.")
    ] = True,
) -> None:
    """Regenerate report.md and summary.json from a run's results.jsonl."""
    try:
        path, _ = write_report(run_dir, max_failures=max_failures)
    except LLMEvalError as err:
        raise _fail(err) from None
    if show:
        typer.echo(path.read_text(encoding="utf-8"))
    typer.echo(f"Wrote {_display(path)} and {_display(path.with_name('summary.json'))}", err=True)


@app.command()
def merge(
    run_dirs: Annotated[list[Path], typer.Argument(help="Run directories of the same config.")],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Where to write the merged run.")
    ] = Path("runs"),
    max_failures: Annotated[
        int, typer.Option("--max-failures", min=0, help="Failures to detail in report.md.")
    ] = 20,
) -> None:
    """Combine runs of one config whose models ran separately into one report."""
    try:
        outcome = merge_runs(run_dirs, output_dir, max_failures=max_failures)
    except LLMEvalError as err:
        raise _fail(err) from None
    typer.echo(render_leaderboard(outcome.summary))
    typer.echo("")
    typer.echo(f"Report: {_display(outcome.run_dir / 'report.md')}")


@app.command("list-scorers")
def list_scorers() -> None:
    """List available scorers and their options."""
    for cls in available_scorers():
        typer.secho(cls.name, bold=True)
        typer.echo(f"  {cls.description}")
        for field_name, info in cls.Options.model_fields.items():
            default = "required" if info.is_required() else f"default: {info.default!r}"
            if len(default) > 60:
                default = default[:57] + "..."
            typer.echo(f"    - {field_name} ({default})")
        typer.echo("")


@app.command()
def validate(
    config: Annotated[Path, typer.Argument(help="Run config YAML to validate.")],
) -> None:
    """Validate a run config and all of its task files without calling any model."""
    try:
        cfg = load_run_config(config)
        tasks = load_tasks(cfg.resolve_task_paths())
    except LLMEvalError as err:
        raise _fail(err) from None
    cases = sum(len(t.cases) for t in tasks)
    calls = sum(t.calls for t in tasks)
    contestants = len(cfg.models) * len(cfg.prompts)
    line = (
        f"OK: {len(cfg.models)} model(s), {len(cfg.prompts)} prompt variant(s), "
        f"{len(tasks)} task(s), {cases} case(s) -> {contestants * cases} evaluations"
    )
    if calls != cases:  # multi-turn cases make one call per answer
        line += f" ({contestants * calls} model calls)"
    typer.echo(line)


if __name__ == "__main__":  # pragma: no cover
    app()
