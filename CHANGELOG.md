# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-17

### Added

- `docs/what-an-eval-can-and-cannot-tell-you.md`: what a static eval measures and what it
  misses, using the three approaches in OpenAI's "How we measure alignment" and the
  3 December result as the example.
- *Cost per solved case* next to *Est. cost* in the leaderboard (`report.md` and the console)
  and as `cost_per_solved_usd` in `summary.json` (leaderboard, `per_task` and `per_tag`
  entries): estimated cost divided by the cases that passed their scorer's `pass_threshold`.
  The cell reads `none solved` when nothing passed, `n/a` without a price and `free` at a zero
  price; the JSON value is `null` in the first two cases and `0.0` in the last.

## [0.2.0] - 2026-12-03

### Added

- First published result: four small open-weight models on a CPU-only Actions runner, with and
  without worked examples (`results/2026-12-03-open-models-cpu/`).
- `Eval (open models on the runner)` workflow: Ollama as a service container, models pulled
  from the run config, run directory uploaded as an artifact. No API key or secret needed.
- `configs/ci-open-models.yaml` with a `worked-examples` prompt variant.
- Per-tag breakdown in `report.md` and `summary.json` (`per_tag`); tags carried by every case
  are left out.

### Changed

- `clinical-extraction-synthetic` grows from 10 to 47 notes: 10 in Vietnamese, brand names,
  units kept as written, single doses, every-other-day and monthly schedules. The system prompt
  now asks for English generic names and lists the extra abbreviations.
- `openai_compatible` honours `Retry-After` on retryable responses, capped by the new
  `max_retry_wait_s` (default 60 s).

## [0.1.0] - 2026-12-03

### Added

- YAML task files with per-task system prompt, prompt template, default scorer, and
  per-case `expected` / `reference` / `tags` / scorer override.
- Scorer registry with `exact`, `contains`, `regex`, `numeric_tolerance`, `json_fields`
  (fence-tolerant JSON parsing, partial credit) and `llm_judge` (rubric-graded, 0-1 score
  plus rationale).
- Providers: `anthropic` (official SDK, `effort` control, refusal handling, server-side
  refusal fallbacks on by default with `served_by` / `fallback_ran` recorded per row),
  `openai_compatible` (plain `httpx`, works with Ollama / LM Studio / vLLM), and a
  deterministic offline `fake` provider.
- Run configs with multiple models, prompt variants, concurrency, output directory and a
  per-run price table override.
- On-disk response cache keyed by provider, model, output-affecting params and prompt;
  `--no-cache` to bypass it.
- Markdown and JSON reports: leaderboard, per-task breakdown, refusal / fallback flags,
  failures with diffs, p50 / p95 latency, token counts and cost estimates.
- CLI: `llm-eval run`, `llm-eval report`, `llm-eval list-scorers`, `llm-eval validate`,
  and a `--fail-under` gate for CI.
- Example task packs: `clinical-extraction-synthetic` (synthetic notes only) and
  `reasoning-mini`.

[Unreleased]: https://github.com/tuigoku1212/llm-eval-lab/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/tuigoku1212/llm-eval-lab/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/tuigoku1212/llm-eval-lab/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/tuigoku1212/llm-eval-lab/releases/tag/v0.1.0
