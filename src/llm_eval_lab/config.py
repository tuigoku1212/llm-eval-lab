"""Run-config schema (``configs/*.yaml``) and YAML loading helpers."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .errors import ConfigError, format_validation_error
from .pricing import Price
from .providers import get_provider_class

SLUG_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"


def load_yaml(path: str | Path) -> Any:
    """Read a YAML file, raising :class:`ConfigError` with the path on any problem."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: file not found")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: invalid YAML: {err}") from err


def _flatten_param_errors(err: ValidationError) -> str:
    parts = []
    for item in err.errors(include_url=False):
        loc = ".".join(str(p) for p in item["loc"])
        msg = item["msg"].removeprefix("Value error, ")
        parts.append(f"params.{loc}: {msg}" if loc else f"params: {msg}")
    return "; ".join(parts)


class ModelSpec(BaseModel):
    """One model under test (or a judge model).

    ``params`` is validated against the provider's own schema, so a typo or an unsupported
    knob (e.g. ``temperature`` for Claude) fails at load time, not mid-run.
    """

    model_config = ConfigDict(extra="forbid")

    label: str | None = Field(default=None, description="Display name; defaults to `model`.")
    provider: str
    model: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_params(self) -> ModelSpec:
        cls = get_provider_class(self.provider)
        try:
            validated = cls.Params.model_validate(self.params)
        except ValidationError as err:
            raise ValueError(_flatten_param_errors(err)) from None
        # Store the fully-defaulted params so run snapshots are explicit and reproducible.
        self.params = validated.model_dump(mode="json")
        if self.label is None:
            self.label = self.model
        return self

    @property
    def name(self) -> str:
        return self.label or self.model


class PromptVariant(BaseModel):
    """A prompt variation applied on top of each task's own prompts."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=SLUG_PATTERN)
    system: str | None = Field(default=None, description="Replace the task's system prompt.")
    system_append: str | None = Field(default=None, description="Append to the system prompt.")
    template: str | None = Field(default=None, description="User-turn template with {input}.")

    @model_validator(mode="after")
    def _check_template(self) -> PromptVariant:
        if self.template is not None and "{input}" not in self.template:
            raise ValueError("template must contain the placeholder {input}")
        return self


class RunConfig(BaseModel):
    """Top-level run configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="run", pattern=SLUG_PATTERN)
    description: str = ""
    models: list[ModelSpec] = Field(min_length=1)
    tasks: list[str] = Field(min_length=1, description="Task file paths or glob patterns.")
    prompts: list[PromptVariant] = Field(
        default_factory=lambda: [PromptVariant(name="default")], min_length=1
    )
    concurrency: int = Field(default=4, ge=1, le=64)
    output_dir: str = "runs"
    cache_dir: str = ".cache/llm-eval"
    cache: bool = True
    pricing: dict[str, Price] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_names(self) -> RunConfig:
        for kind, names in (
            ("model label", [m.name for m in self.models]),
            ("prompt variant name", [p.name for p in self.prompts]),
        ):
            dupes = sorted({n for n in names if names.count(n) > 1})
            if dupes:
                raise ValueError(f"duplicate {kind}(s): {', '.join(dupes)}; set unique names")
        return self

    def resolve_task_paths(self, base_dir: str | Path | None = None) -> list[Path]:
        """Expand task paths/globs relative to ``base_dir`` (default: current directory)."""
        base = Path(base_dir) if base_dir is not None else Path.cwd()
        paths: list[Path] = []
        for pattern in self.tasks:
            full = pattern if Path(pattern).is_absolute() else str(base / pattern)
            matches = sorted(Path(p) for p in glob.glob(full))
            if not matches:
                raise ConfigError(f"task pattern {pattern!r} matched no files (base: {base})")
            paths.extend(m for m in matches if m not in paths)
        return paths


def parse_run_config(data: Any, source: str = "<config>") -> RunConfig:
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: expected a mapping at the top level")
    try:
        return RunConfig.model_validate(data)
    except ValidationError as err:
        raise ConfigError(format_validation_error(err, source)) from None


def load_run_config(path: str | Path) -> RunConfig:
    return parse_run_config(load_yaml(path), str(path))
