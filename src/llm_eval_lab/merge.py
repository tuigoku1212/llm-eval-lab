"""Put runs of one config back together after its models ran on separate machines."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .errors import ConfigError
from .report import load_run, write_report
from .runner import RunOutcome, new_run_id, write_run


def merge_runs(
    run_dirs: Sequence[str | Path], output_dir: str | Path = "runs", *, max_failures: int = 20
) -> RunOutcome:
    """Combine runs that differ only in their models, and report on them together.

    Refuses runs that are not comparable: a different config name, version, prompt variant or
    task list, or a model that appears twice. Rows keep the ``run_id`` they were made under.
    """
    if len(run_dirs) < 2:
        raise ConfigError("nothing to merge: give at least two run directories")
    loaded = [load_run(run_dir) for run_dir in run_dirs]
    first = loaded[0][0]
    for run_dir, (meta, _) in zip(run_dirs[1:], loaded[1:], strict=True):
        for field in ("name", "llm_eval_version", "prompts", "tasks"):
            if getattr(meta, field) != getattr(first, field):
                raise ConfigError(f"{run_dir}: `{field}` differs from {run_dirs[0]}")
    models = [model for meta, _ in loaded for model in meta.models]
    names = [model.name for model in models]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ConfigError(f"model(s) in more than one run: {', '.join(repeated)}")

    output_dir = Path(output_dir)
    run_id = new_run_id(first.name, output_dir)
    pricing = {name: price for meta, _ in loaded for name, price in meta.pricing.items()}
    merged = first.model_copy(
        update={
            "run_id": run_id,
            "created_at": max(meta.created_at for meta, _ in loaded),
            "models": models,
            "pricing": pricing,
            "duration_s": round(sum(meta.duration_s for meta, _ in loaded), 3),
        }
    )
    rows = [row for _, group in loaded for row in group]
    run_dir = output_dir / run_id
    write_run(run_dir, merged, rows)
    _, summary = write_report(run_dir, max_failures=max_failures)
    return RunOutcome(run_dir=run_dir, meta=merged, rows=rows, summary=summary)
