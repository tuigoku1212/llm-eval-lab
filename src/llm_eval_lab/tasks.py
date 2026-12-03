"""Task-file schema (``tasks/*.yaml``) and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    model_validator,
)

from .config import SLUG_PATTERN, load_yaml
from .errors import ConfigError, format_validation_error
from .scorers import Scorer, build_scorer


class ScorerConfig(BaseModel):
    """``scorer:`` block: a ``type`` plus that scorer's options, e.g.

    .. code-block:: yaml

        scorer:
          type: json_fields
          fields: [medication, dose]
    """

    model_config = ConfigDict(extra="allow")

    type: str
    _scorer: Scorer | None = PrivateAttr(default=None)

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @model_validator(mode="after")
    def _build(self) -> ScorerConfig:
        self._scorer = build_scorer(self.type, self.options)
        return self

    @property
    def scorer(self) -> Scorer:
        assert self._scorer is not None
        return self._scorer


class Case(BaseModel):
    """One test case. Provide ``expected`` (structured/exact answer), ``reference`` (free-text
    gold answer, e.g. for ``llm_judge``), or both."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, pattern=SLUG_PATTERN)
    input: str = Field(min_length=1)
    expected: Any = None
    reference: str | None = None
    tags: list[str] = Field(default_factory=list)
    scorer: ScorerConfig | None = Field(default=None, description="Per-case scorer override.")

    @model_validator(mode="after")
    def _has_answer(self) -> Case:
        if self.expected is None and self.reference is None:
            raise ValueError("each case needs `expected` or `reference`")
        return self


class Task(BaseModel):
    """A named set of cases sharing a prompt and a default scorer."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=SLUG_PATTERN)
    description: str = ""
    system: str | None = None
    prompt_template: str = Field(default="{input}", description="User turn; must contain {input}.")
    scorer: ScorerConfig
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _finalize(self) -> Task:
        if "{input}" not in self.prompt_template:
            raise ValueError("prompt_template must contain the placeholder {input}")
        width = max(2, len(str(len(self.cases))))
        for index, case in enumerate(self.cases, start=1):
            if case.id is None:
                case.id = f"case-{index:0{width}d}"
        ids = [c.id for c in self.cases]
        dupes = sorted({i for i in ids if ids.count(i) > 1 and i is not None})
        if dupes:
            raise ValueError(f"duplicate case id(s): {', '.join(dupes)}")
        for index, case in enumerate(self.cases):
            try:
                self.scorer_for(case).check_case(case)
            except ValueError as err:
                raise ValueError(f"cases[{index}] ({case.id}): {err}") from None
        return self

    def scorer_config_for(self, case: Case) -> ScorerConfig:
        return case.scorer or self.scorer

    def scorer_for(self, case: Case) -> Scorer:
        return self.scorer_config_for(case).scorer

    def render_prompt(self, case: Case, template: str | None = None) -> str:
        # str.replace, not str.format: prompts often contain literal JSON braces.
        return (template or self.prompt_template).replace("{input}", case.input)


def parse_task(data: Any, source: str = "<task>") -> Task:
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: expected a mapping at the top level")
    try:
        return Task.model_validate(data)
    except ValidationError as err:
        raise ConfigError(format_validation_error(err, source)) from None


def load_task(path: str | Path) -> Task:
    return parse_task(load_yaml(path), str(path))


def load_tasks(paths: list[Path]) -> list[Task]:
    tasks: list[Task] = []
    seen: dict[str, Path] = {}
    for path in paths:
        task = load_task(path)
        if task.name in seen:
            raise ConfigError(
                f"{path}: task name {task.name!r} already defined in {seen[task.name]}"
            )
        seen[task.name] = path
        tasks.append(task)
    return tasks
