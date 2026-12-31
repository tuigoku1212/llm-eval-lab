"""Run orchestration: expand (model x prompt variant x task x case), call, score, persist."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from . import __version__
from .cache import ResponseCache, cached_complete
from .config import ModelSpec, PromptVariant, RunConfig, load_run_config
from .errors import ConfigError, ProviderError
from .pricing import PriceTable
from .providers import Provider, build_provider
from .providers.base import Completion, Request, Turn
from .scorers import ScorerContext
from .tasks import Case, Task, load_tasks

ProviderFactory = Callable[[ModelSpec], Provider]
ProgressCallback = Callable[[int, int], None]


class TurnResult(BaseModel):
    """One answer inside a multi-turn case."""

    turn: int = Field(description="1 is the answer to the case's own input.")
    kind: str | None = None
    user: str
    output: str = ""
    expected: Any = None
    score: float = 0.0
    passed: bool = False
    readable: bool = Field(
        default=True,
        description="False when there was no answer to score: a refusal, an empty "
        "reply, or one the scorer could not read.",
    )
    detail: str = ""
    score_meta: dict[str, Any] = Field(default_factory=dict)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    cached: bool = False
    stop_reason: str | None = None


class ResultRow(BaseModel):
    """One evaluated (model, variant, task, case). Serialized to ``results.jsonl``.

    For a multi-turn case, ``turns`` holds every answer and the row sums them up: ``score`` is
    the share of turns that passed, ``passed`` means all of them did, ``output`` is the last
    answer, and latency, tokens and cost cover the whole conversation.
    """

    run_id: str
    model: str
    provider: str
    model_id: str
    variant: str
    task: str
    case_id: str
    tags: list[str] = Field(default_factory=list)
    prompt: str
    output: str = ""
    expected: Any = None
    reference: str | None = None
    scorer: str
    score: float = 0.0
    passed: bool = False
    detail: str = ""
    score_meta: dict[str, Any] = Field(default_factory=dict)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    cached: bool = False
    stop_reason: str | None = None
    refusal: bool = False
    refusal_category: str | None = None
    served_by: str | None = None
    fallback_ran: bool = False
    error: str | None = None
    error_kind: str | None = None
    planned_turns: int = 1
    turns: list[TurnResult] = Field(default_factory=list)


class TaskInfo(BaseModel):
    name: str
    description: str = ""
    cases: int
    calls: int | None = Field(default=None, description="Model calls per contestant.")
    path: str


class RunMeta(BaseModel):
    """Everything needed to re-render a report later (``run.json``)."""

    run_id: str
    name: str
    description: str = ""
    created_at: str
    llm_eval_version: str = __version__
    config_path: str | None = None
    models: list[ModelSpec]
    prompts: list[PromptVariant]
    tasks: list[TaskInfo]
    pricing: dict[str, dict[str, float]]
    use_cache: bool
    concurrency: int
    duration_s: float = 0.0


@dataclass(frozen=True)
class Job:
    index: int
    model: ModelSpec
    variant: PromptVariant
    task: Task
    case: Case


def build_request(task: Task, case: Case, variant: PromptVariant) -> Request:
    system = variant.system if variant.system is not None else task.system
    if variant.system_append:
        system = f"{system}\n\n{variant.system_append}" if system else variant.system_append
    return Request(
        prompt=task.render_prompt(case, variant.template),
        system=system,
        hints=_hints(task, case),
    )


def _hints(task: Task, case: Case) -> dict[str, Any]:
    cfg = task.scorer_config_for(case)
    return {
        "expected": case.expected,
        "reference": case.reference,
        "scorer": cfg.type,
        **cfg.scorer.fake_hints(),
    }


def follow_up_request(task: Task, case: Case, turn: int, previous: Request, answer: str) -> Request:
    """The request for ``turn``: the conversation so far, then the next scripted message."""
    return Request(
        prompt=case.follow_ups[turn - 1].user,
        system=previous.system,
        hints=_hints(task, case.at_turn(turn)),
        history=(*previous.history, Turn(previous.prompt, answer)),
    )


def transcript(request: Request) -> str:
    """The conversation up to and including the user's latest message, for a judge."""
    names = {"user": "User", "assistant": "Assistant"}
    return "\n\n".join(f"{names[m['role']]}: {m['content']}" for m in request.messages())


class Evaluator:
    """Executes a run config against loaded tasks. Providers are injectable for testing."""

    def __init__(
        self,
        config: RunConfig,
        tasks: list[Task],
        *,
        use_cache: bool | None = None,
        concurrency: int | None = None,
        provider_factory: ProviderFactory | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.config = config
        self.tasks = tasks
        self.use_cache = config.cache if use_cache is None else use_cache
        self.concurrency = concurrency or config.concurrency
        self.provider_factory: ProviderFactory = provider_factory or build_provider
        self.cache = ResponseCache(cache_dir or config.cache_dir) if self.use_cache else None
        self.prices = PriceTable(config.pricing)
        self._providers: dict[str, Provider] = {}
        self._lock = threading.Lock()
        self.context = ScorerContext(complete=self._complete_for_scorer)

    def provider_for(self, spec: ModelSpec) -> Provider:
        key = spec.model_dump_json()
        with self._lock:
            if key not in self._providers:
                self._providers[key] = self.provider_factory(spec)
            return self._providers[key]

    def _complete_for_scorer(self, spec: ModelSpec, request: Request) -> Completion:
        completion, _ = cached_complete(self.provider_for(spec), request, self.cache)
        return completion

    def jobs(self) -> list[Job]:
        jobs: list[Job] = []
        for model in self.config.models:
            for variant in self.config.prompts:
                for task in self.tasks:
                    for case in task.cases:
                        jobs.append(Job(len(jobs), model, variant, task, case))
        return jobs

    def run(self, run_id: str, progress: ProgressCallback | None = None) -> list[ResultRow]:
        jobs = self.jobs()
        results: list[ResultRow | None] = [None] * len(jobs)
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = {pool.submit(self.run_job, job, run_id): job.index for job in jobs}
            for done, future in enumerate(as_completed(futures), start=1):
                results[futures[future]] = future.result()
                if progress is not None:
                    progress(done, len(jobs))
        return [row for row in results if row is not None]

    def run_job(self, job: Job, run_id: str) -> ResultRow:
        request = build_request(job.task, job.case, job.variant)
        scorer_cfg = job.task.scorer_config_for(job.case)
        row = ResultRow(
            run_id=run_id,
            model=job.model.name,
            provider=job.model.provider,
            model_id=job.model.model,
            variant=job.variant.name,
            task=job.task.name,
            case_id=job.case.id or "",
            tags=job.case.tags,
            prompt=request.prompt,
            expected=job.case.expected,
            reference=job.case.reference,
            scorer=scorer_cfg.type,
            planned_turns=len(job.case.follow_ups) + 1,
        )
        if job.case.follow_ups:
            self._run_conversation(job, request, row)
        else:
            self._answer(job, request, job.case, row)
        return row

    def _run_conversation(self, job: Job, request: Request, row: ResultRow) -> None:
        """Ask every turn of a multi-turn case, scoring each answer as it comes.

        The script goes on after a wrong answer, so ``turns`` shows whether a model recovers.
        It stops when there is no answer to carry forward: an error, a refusal, an empty reply.
        """
        for turn in range(row.planned_turns):
            if turn:
                request = follow_up_request(job.task, job.case, turn, request, row.output)
            case = job.case.at_turn(turn, transcript(request) if turn else None)
            one = row.model_copy(update={"score_meta": {}, "detail": ""})
            self._answer(job, request, case, one)
            for name in ("output", "stop_reason", "refusal", "refusal_category", "served_by"):
                setattr(row, name, getattr(one, name))
            row.fallback_ran = row.fallback_ran or one.fallback_ran
            if one.error is not None:
                row.error, row.error_kind = f"turn {turn + 1}: {one.error}", one.error_kind
                break
            empty = not one.output.strip()
            follow_up = job.case.follow_ups[turn - 1] if turn else None
            row.turns.append(
                TurnResult(
                    turn=turn + 1,
                    kind=follow_up.kind if follow_up else None,
                    user=request.prompt,
                    expected=case.expected,
                    readable=not (one.refusal or empty or one.score_meta.get("unreadable")),
                    **{
                        name: getattr(one, name)
                        for name in TurnResult.model_fields
                        if name not in ("turn", "kind", "user", "expected", "readable")
                    },
                )
            )
            if one.refusal or empty:
                break

        turns = row.turns
        row.score = sum(t.score for t in turns) / row.planned_turns
        row.passed = len(turns) == row.planned_turns and all(t.passed for t in turns)
        row.detail = next((f"turn {t.turn}: {t.detail}" for t in turns if not t.passed), "")
        row.latency_s = sum(t.latency_s for t in turns)
        row.input_tokens = sum(t.input_tokens for t in turns)
        row.output_tokens = sum(t.output_tokens for t in turns)
        costs = [t.cost_usd for t in turns if t.cost_usd is not None]
        row.cost_usd = sum(costs) if costs else None
        row.cached = bool(turns) and all(t.cached for t in turns)

    def _answer(self, job: Job, request: Request, case: Case, row: ResultRow) -> None:
        """Make one model call and score it, filling ``row`` in place."""
        try:
            completion, cached = cached_complete(self.provider_for(job.model), request, self.cache)
        except ProviderError as err:
            row.error, row.error_kind = str(err), err.kind
            return
        except Exception as err:  # keep the run going; record the failure on the row
            row.error, row.error_kind = f"{type(err).__name__}: {err}", "exception"
            return

        row.output = completion.text
        row.latency_s = completion.latency_s
        row.input_tokens = completion.input_tokens
        row.output_tokens = completion.output_tokens
        row.cached = cached
        row.stop_reason = completion.stop_reason
        row.refusal = completion.refusal
        row.refusal_category = completion.refusal_category
        row.served_by = completion.served_by or job.model.model
        row.fallback_ran = completion.fallback_ran
        # A fallback bills at the serving model's rates when that model is priced.
        price_model = (
            row.served_by if self.prices.get(row.served_by) is not None else job.model.model
        )
        row.cost_usd = self.prices.cost(price_model, row.input_tokens, row.output_tokens)

        if completion.refusal:
            category = f" ({completion.refusal_category})" if completion.refusal_category else ""
            row.detail = f"model refused{category}; not scored"
            return
        try:
            result = job.task.scorer_for(job.case).score(completion.text, case, self.context)
        except Exception as err:
            row.error, row.error_kind = f"scorer failed: {type(err).__name__}: {err}", "scorer"
            return
        row.score, row.passed, row.detail = result.score, result.passed, result.detail
        row.score_meta = result.meta


@dataclass
class RunOutcome:
    run_dir: Path
    meta: RunMeta
    rows: list[ResultRow]
    summary: dict[str, Any]


def new_run_id(name: str, output_dir: Path, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{name}"
    suffix = 2
    while (output_dir / run_id).exists():
        run_id = f"{stamp}-{name}-{suffix}"
        suffix += 1
    return run_id


def write_run(run_dir: Path, meta: RunMeta, rows: list[ResultRow]) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run.json").write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")


def run_eval(
    config_path: str | Path,
    *,
    use_cache: bool | None = None,
    output_dir: str | Path | None = None,
    concurrency: int | None = None,
    provider_factory: ProviderFactory | None = None,
    base_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    progress: ProgressCallback | None = None,
    max_failures: int = 20,
    only_models: Sequence[str] | None = None,
) -> RunOutcome:
    """Load a run config, execute it, and write ``run.json``, ``results.jsonl``,
    ``summary.json`` and ``report.md`` into a fresh run directory.

    ``only_models`` keeps just those of the config's models, by name."""
    from .report import write_report  # local import: report depends on runner models

    config = load_run_config(config_path)
    if only_models:
        known = [m.name for m in config.models]
        unknown = [name for name in only_models if name not in known]
        if unknown:
            raise ConfigError(
                f"{config_path}: no model named {', '.join(unknown)}; it has: {', '.join(known)}"
            )
        config.models = [m for m in config.models if m.name in only_models]
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    task_paths = config.resolve_task_paths(base)
    tasks = load_tasks(task_paths)

    cache_root = Path(cache_dir) if cache_dir is not None else Path(config.cache_dir)
    evaluator = Evaluator(
        config,
        tasks,
        use_cache=use_cache,
        concurrency=concurrency,
        provider_factory=provider_factory,
        cache_dir=cache_root if cache_root.is_absolute() else base / cache_root,
    )
    out_root = Path(output_dir) if output_dir is not None else Path(config.output_dir)
    if not out_root.is_absolute():
        out_root = base / out_root
    run_id = new_run_id(config.name, out_root)

    started = time.perf_counter()
    rows = evaluator.run(run_id, progress=progress)
    meta = RunMeta(
        run_id=run_id,
        name=config.name,
        description=config.description,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        config_path=str(config_path),
        models=config.models,
        prompts=config.prompts,
        tasks=[
            TaskInfo(
                name=t.name,
                description=t.description,
                cases=len(t.cases),
                calls=t.calls,
                path=str(p),
            )
            for t, p in zip(tasks, task_paths, strict=True)
        ],
        pricing=evaluator.prices.as_dict(),
        use_cache=evaluator.use_cache,
        concurrency=evaluator.concurrency,
        duration_s=round(time.perf_counter() - started, 3),
    )
    run_dir = out_root / run_id
    write_run(run_dir, meta, rows)
    _, summary = write_report(run_dir, max_failures=max_failures)
    return RunOutcome(run_dir=run_dir, meta=meta, rows=rows, summary=summary)
