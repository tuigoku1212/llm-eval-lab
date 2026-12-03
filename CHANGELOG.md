# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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

[Unreleased]: https://github.com/tuigoku1212/llm-eval-lab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/tuigoku1212/llm-eval-lab/releases/tag/v0.1.0
