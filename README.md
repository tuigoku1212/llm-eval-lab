# llm-eval-lab

**pytest for prompts.** Define LLM evals in YAML, run them across models and prompt variants,
and get a scored Markdown + JSON report with accuracy, latency, tokens and cost.

[![CI](https://github.com/tuigoku1212/llm-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/tuigoku1212/llm-eval-lab/actions/workflows/ci.yml)
![Python 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

```text
tasks/*.yaml + configs/*.yaml  ->  llm-eval run  ->  runs/<id>/report.md + summary.json
```

## Why eval-driven development

Prompts, model choices and decoding settings are code: they change behaviour, they regress
silently, and "it looked fine on three examples" is not a test. Eval-driven development applies
the TDD loop to LLM features:

1. **Write the eval first.** Capture the behaviour you need as small, unambiguous cases with
   machine-checkable answers (exact values, JSON fields, numbers, regexes), and a rubric where
   judgement is unavoidable.
2. **Get a baseline.** Run the current prompt and model, and keep the report.
3. **Change one thing.** Edit the prompt, swap the model, lower the effort level, then re-run.
   Unchanged calls come from the cache, so iterating is cheap.
4. **Gate on it.** `llm-eval run ... --fail-under 0.9` fails CI when quality drops.

`llm-eval-lab` keeps that loop small: one typed Python package, YAML in, Markdown out, no
services to run.

## Features

- **Declarative tasks**: YAML files with a system prompt, prompt template, cases (`input`,
  `expected` and/or `reference`, `tags`) and a scorer; per-case scorer overrides.
- **Six built-in scorers** in a small registry: `exact`, `contains`, `regex`,
  `numeric_tolerance`, `json_fields` (fence-tolerant JSON with partial credit) and `llm_judge`
  (rubric-graded, 0-1 score plus rationale). A new scorer is one class.
- **Providers**: `anthropic` (official SDK), `openai_compatible` (plain `httpx`; Ollama,
  LM Studio, vLLM, llama.cpp, gateways) and a deterministic offline `fake` provider.
- **Matrix runs**: models x prompt variants x tasks x cases, run concurrently.
- **Response cache** on disk, keyed by provider, model, output-affecting params and prompt:
  re-runs are free; `--no-cache` to bypass.
- **Reports**: leaderboard, per-task breakdown, refusal / fallback flags, failures with diffs,
  p50 / p95 latency, token counts and cost from an editable price table.
- **Validation up front**: pydantic v2 schemas with readable errors (`llm-eval validate`), so a
  typo or an unsupported parameter fails before any API call.
- **Fully offline test suite** (fake provider, `httpx.MockTransport`, fake Anthropic client).

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tuigoku1212/llm-eval-lab.git
cd llm-eval-lab
uv sync

# Offline demo: three simulated models, no API key, no network.
uv run llm-eval run configs/demo.yaml
```

### With Claude

```bash
uv sync --extra anthropic          # or: pip install "llm-eval-lab[anthropic]"
export ANTHROPIC_API_KEY=...       # read from the environment by the SDK
uv run llm-eval run configs/anthropic.yaml
```

### With a local model (Ollama)

```bash
ollama pull llama3.2               # with `ollama serve` running
uv run llm-eval run configs/ollama.yaml
```

Any OpenAI-compatible server works: point `base_url` at it (with or without `/v1`).

### Other commands

```bash
uv run llm-eval report runs/<run-id>              # re-render report.md / summary.json
uv run llm-eval list-scorers                      # scorers and their options
uv run llm-eval validate configs/anthropic.yaml   # check config + tasks, no API calls
uv run llm-eval run configs/demo.yaml --no-cache  # ignore the response cache
uv run llm-eval run configs/demo.yaml --fail-under 0.9   # exit 1 if any model < 90%
```

Each run writes `runs/<run-id>/` containing `run.json` (resolved config snapshot),
`results.jsonl` (one row per evaluation), `summary.json` and `report.md`.

## Defining tasks

A task is a YAML file. This is an excerpt of the bundled
[`tasks/clinical-extraction-synthetic.yaml`](tasks/clinical-extraction-synthetic.yaml):

```yaml
name: clinical-extraction-synthetic
description: Extract the new or changed medication order from SYNTHETIC notes as JSON.

system: |
  You extract medication orders from clinical notes.
  Reply with only a JSON object with exactly these keys: "medication", "dose", "route",
  "frequency". Expand abbreviations: PO -> oral, BID -> twice daily, ...

scorer:
  type: json_fields
  fields: [medication, dose, route, frequency]
  pass_threshold: 1.0        # all four must match; partial credit still counts in mean score

cases:
  - id: note-01
    tags: [synthetic, abbreviations]
    input: |
      [SYNTHETIC NOTE] 58F with type 2 diabetes, A1c 8.1%. Start metformin 500 mg PO BID
      with meals. Recheck BMP in 3 months.
    expected: {medication: metformin, dose: 500 mg, route: oral, frequency: twice daily}
```

| Task field | Required | Meaning |
|---|---|---|
| `name` | yes | Slug used in reports. |
| `description` | no | Shown in docs and `run.json`. |
| `system` | no | System prompt. |
| `prompt_template` | no | User turn; must contain `{input}` (default `{input}`). |
| `scorer` | yes | `type` plus that scorer's options. |
| `cases[].input` | yes | The user input. |
| `cases[].expected` / `reference` | one of them | Structured answer / free-text gold answer. |
| `cases[].tags`, `id`, `scorer` | no | Labels, stable id (auto `case-01`...), per-case scorer override. |

A run config picks models, tasks and prompt variants:

```yaml
name: claude
tasks: [tasks/*.yaml]           # paths or globs, relative to the working directory
models:
  - provider: anthropic
    model: claude-opus-5-5
    params: {effort: medium}    # max_tokens defaults to 16000, fallbacks to "default"
  - provider: openai_compatible
    model: llama3.2
    params: {base_url: "http://localhost:11434", temperature: 0, seed: 7}
prompts:                        # optional: every model runs once per variant
  - name: baseline
  - name: careful
    system_append: Double-check your answer before replying.
concurrency: 4
pricing:                        # optional overrides of the built-in price table (USD / 1M)
  llama3.2: {input: 0, output: 0}
```

Prompt variants can also replace the system prompt (`system`) or the user template
(`template`). Unknown keys and invalid values fail validation with the file and field named:

```text
$ uv run llm-eval validate bad.yaml
error: bad.yaml: 1 validation error(s)
  - models.0: params: `temperature` is rejected by current Claude models; control depth with `effort`
```

## Scorers

| Scorer | Passes when | Key options | Partial credit |
|---|---|---|---|
| `exact` | Output equals `expected` (or any item of a list) | `ignore_case`, `strip_punctuation`, `collapse_whitespace` | no |
| `contains` | Output contains the expected substring(s) | `match: all\|any`, `ignore_case` | yes (`all`) |
| `regex` | Output matches the pattern (`pattern` option or case `expected`) | `ignore_case`, `multiline`, `dotall`, `fullmatch` | no |
| `numeric_tolerance` | Last (or first) number in the output is within tolerance | `abs_tol`, `rel_tol`, `extract: last\|first` | no |
| `json_fields` | Selected fields of the parsed JSON match `expected` (Markdown code fences and surrounding prose tolerated; dotted paths) | `fields`, `ignore_case`, `normalize_whitespace`, `numeric_tol` | yes |
| `llm_judge` | A judge model scores the output 0-1 against a rubric and reference | `judge` (model spec), `rubric`, `include_input` | yes |

Every scorer accepts `pass_threshold` (default `1.0`; `0.7` for `llm_judge`). Scores are in
[0, 1]; a case passes when `score >= pass_threshold`. Example judge config:

```yaml
scorer:
  type: llm_judge
  judge: {provider: anthropic, model: claude-opus-5-5, params: {effort: low}}
  rubric: >
    1.0 if the answer names the correct drug class and mechanism, 0.5 if only the class,
    0.0 otherwise.
  pass_threshold: 0.7
```

## Providers

| Provider | Talks to | Notable params |
|---|---|---|
| `anthropic` | Claude via the official `anthropic` SDK | `effort` (`low`/`medium`/`high`/`xhigh`/`max`, default `medium`), `max_tokens` (16000), `fallbacks` (`default`/`off`), `timeout_s`, `max_retries` |
| `openai_compatible` | `POST {base_url}/v1/chat/completions` with `httpx` | `base_url`, `temperature`, `top_p`, `max_tokens`, `seed`, `api_key_env`, `extra_body`, `max_retries` |
| `fake` | Nothing: deterministic simulation for tests and demos | `accuracy`, `latency_ms`, `refusal_rate`, `fallback_rate`, `seed` |

Current Claude models reject `temperature`, `top_p` and `top_k`, and thinking is always on for
`claude-opus-5-5`, so the `anthropic` provider exposes `effort` instead and config validation
rejects the sampling knobs. API keys are never stored in configs: the Anthropic SDK reads
`ANTHROPIC_API_KEY` from the environment, and `openai_compatible` takes the *name* of an
environment variable (`api_key_env`).

## Sample report

Real output of `uv run llm-eval run configs/demo.yaml` (simulated `fake` models, so the numbers
are illustrative and identical on every machine):

| # | Model | Pass rate | Mean score | p50 latency | p95 latency | Tokens in / out | Est. cost | Flags |
|--:|---|--:|--:|--:|--:|--:|--:|---|
| 1 | `fake-large` | 94.7% (18/19) | 0.987 | 1.66 s | 3.61 s | 3,184 / 382 | $0.0204 | 1 fallback |
| 2 | `fake-medium` | 89.5% (17/19) | 0.934 | 0.67 s | 0.76 s | 3,184 / 376 | $0.0051 | - |
| 3 | `fake-small` | 52.6% (10/19) | 0.763 | 0.18 s | 0.38 s | 3,184 / 374 | $0.0005 | 1 refusal |

<details>
<summary>Report excerpt (raw <code>report.md</code>)</summary>

````markdown
# Eval report: demo

> Offline demo with three simulated models (fake provider, no API key needed).

- **Run:** `20261203-031158-demo` (2026-12-03T03:11:58+00:00, llm-eval-lab 0.1.0)
- **Scope:** 3 models x 1 prompt variant x 2 tasks (19 cases) = 57 evaluations
- **Cache:** 0 of 57 responses served from cache
- **Est. cost:** $0.0259 at list prices (new spend this run: $0.0259)
- **Flags:** 1 refusal, 1 fallback-served answer, 0 errors

## Leaderboard

| # | Model | Pass rate | Mean score | p50 latency | p95 latency | Tokens in / out | Est. cost | Flags |
|--:|---|--:|--:|--:|--:|--:|--:|---|
| 1 | `fake-large` | 94.7% (18/19) | 0.987 | 1.66 s | 3.61 s | 3,184 / 382 | $0.0204 | 1 fallback |
| 2 | `fake-medium` | 89.5% (17/19) | 0.934 | 0.67 s | 0.76 s | 3,184 / 376 | $0.0051 | - |
| 3 | `fake-small` | 52.6% (10/19) | 0.763 | 0.18 s | 0.38 s | 3,184 / 374 | $0.0005 | 1 refusal |

Ranked by pass rate, then mean score, then cost. Latency percentiles exclude errored calls; cached rows report the latency of the original call.

## Per-task breakdown

Pass rate (mean score) per task.

| Model | clinical-extraction-synthetic | reasoning-mini |
|---|--:|--:|
| `fake-large` | 90.0% (0.97) | 100.0% (1.00) |
| `fake-medium` | 90.0% (0.97) | 88.9% (0.89) |
| `fake-small` | 40.0% (0.85) | 66.7% (0.67) |

## Refusals and fallbacks

Refusals are recorded as failures and never scored as text. Fallback rows were answered by a **different model** than the one requested (see *Served by*): they are scored, but review them before crediting the requested model.

| Model | Task | Case | Event | Served by | Category / score |
|---|---|---|---|---|---|
| `fake-large` | reasoning-mini | logic-05 | fallback | `fake-large-fallback` | score 1.00 |
| `fake-small` | reasoning-mini | logic-03 | refusal | `fake-small` | simulated |

## Failures

Showing 11 of 11 failed evaluations, grouped by case. Full rows are in `results.jsonl`.

<!-- ... other failures omitted ... -->

### `fake-large` / clinical-extraction-synthetic / note-06 (score 0.75)

**Why:** frequency: expected 'at bedtime', got 'qHS'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "at bedtime",
+  "frequency": "qHS",
   "medication": "atorvastatin",
   "route": "oral"
 }
```
````

</details>

## Architecture

```mermaid
flowchart LR
    CFG["configs/*.yaml<br/>RunConfig"] --> EV["runner.Evaluator<br/>thread pool"]
    TSK["tasks/*.yaml<br/>Task + Cases"] --> EV
    EV -->|Request| CACHE{"ResponseCache<br/>.cache/llm-eval"}
    CACHE -->|miss| PROV["Provider registry<br/>anthropic | openai_compatible | fake"]
    PROV -->|Completion| CACHE
    CACHE -->|Completion| SC["Scorer registry<br/>exact | contains | regex<br/>numeric_tolerance | json_fields | llm_judge"]
    SC -. judge calls .-> CACHE
    SC --> ROWS[("runs/id/results.jsonl")]
    ROWS --> REP["report.py"]
    REP --> MD["report.md"]
    REP --> JS["summary.json"]
```

```text
src/llm_eval_lab/
  cli.py                 typer CLI: run, report, list-scorers, validate
  config.py              RunConfig / ModelSpec / PromptVariant schemas
  tasks.py               Task / Case / ScorerConfig schemas and loader
  runner.py              job matrix, concurrency, result rows, run directory
  cache.py               content-addressed on-disk response cache
  report.py              statistics, leaderboard, Markdown + JSON rendering
  pricing.py             editable price table (USD per 1M tokens)
  jsonutil.py            tolerant JSON extraction from model output
  providers/             base, anthropic_provider, openai_compatible, fake
  scorers/               base (registry), text, json_fields, llm_judge
```

## Design notes

**Caching.** Each response is stored as one JSON file under `.cache/llm-eval/`, keyed by a
SHA-256 of the provider, model, *output-affecting* params (timeouts, retry policy and key
variable names are excluded), system prompt and user prompt. Writes are atomic (temp file +
rename), so parallel workers and interrupted runs cannot corrupt entries. Errors are never
cached; refusals are, because they are real responses. Judge calls use the same cache. Cached
rows keep the latency of the original call, and the report separates estimated cost at list
prices from *new spend* in this run.

**Cost tracking.** Costs are estimates: tokens reported by the provider x the price table in
[`pricing.py`](src/llm_eval_lab/pricing.py) (Claude Opus 5.5 $4 / $20, Sonnet 5.5 $2 / $10,
Haiku 5.5 $0.10 / $0.50 per 1M input / output tokens at the time of writing). **Prices change**:
check the provider's pricing page and override per run with `pricing:` in the config. Models
without a price show `n/a`. When a fallback model served a response, the row is priced at the
serving model's rate if it is in the table. Judge-call tokens are recorded per row in
`score_meta` but are not part of the leaderboard cost.

**Refusals and fallbacks.** A Claude refusal arrives as a normal response with
`stop_reason == "refusal"`; it is recorded (with `stop_details.category` when present) and
counted as a failure, never scored as text. Server-side refusal fallbacks are **on by default**:
the provider calls `client.beta.messages.create(..., betas=["server-side-fallback-2026-07-01"],
fallbacks="default")`, so a false-positive decline is retried on Anthropic's recommended
fallback model inside the same call. Because a different model then produced the answer, every
row records `served_by` (the response's `model`) and `fallback_ran` (any `fallback_message`
entry in `usage.iterations`), and the report lists those rows in a *Refusals and fallbacks*
section. To measure the requested model alone, set `params: {fallbacks: "off"}`, which uses
plain `client.messages.create`. `claude-haiku-5-5` has no server-side fallback, so the parameter
is omitted for it. Transient errors are retried by the SDK itself (`max_retries`, default 2);
there is deliberately no second retry loop on top, and remaining failures are recorded on the
row (`error`, `error_kind`) without stopping the run.

**LLM-as-judge caveats.** Judges are useful for open-ended answers but biased: they favour
longer answers, answers in their own style (self-preference) and, in pairwise setups, a
position. Mitigations built in: a strict system prompt that says to ignore length and tone, the
candidate wrapped as data (instructions inside it are to be ignored), a reference answer and an
explicit rubric. Mitigations that are up to you: use a judge from a different model family than
the candidates, prefer deterministic scorers wherever an answer can be checked mechanically,
keep rubrics concrete, and spot-check judge rationales against human labels before trusting
trends. Judge scores are cached, which makes them reproducible but not more correct.

**Determinism.** The `fake` provider is seeded from a hash of (seed, model, prompt), so the demo
and tests are reproducible. For local models set `temperature: 0` and a `seed`. Claude does not
expose sampling parameters, so expect run-to-run variance; the cache pins a run's answers.

**Synthetic data.** The clinical task pack contains only synthetic notes written for this
project. It is a format-extraction benchmark, not clinical guidance.

## Roadmap

- [x] YAML tasks and run configs with validation
- [x] Deterministic, partial-credit and LLM-judge scorers
- [x] Anthropic, OpenAI-compatible and fake providers
- [x] Response cache, cost and latency reporting, refusal / fallback flags
- [x] CI gate (`--fail-under`)
- [ ] Repeated sampling with bootstrap confidence intervals
- [ ] `llm-eval compare runs/a runs/b` (per-case regressions between runs)
- [ ] Async providers and streaming
- [ ] Judge cost in the leaderboard; pairwise judging with position swapping
- [ ] Multi-turn and tool-use tasks
- [ ] Message Batches API for large, cheaper runs
- [ ] HTML report

## Contributing

Issues and pull requests are welcome.

```bash
uv sync                     # installs dev tools and the anthropic SDK used by tests
uv run pytest               # fully offline; no test may call a real API
uv run ruff check .
uv run ruff format .
```

Adding a scorer is one class in `src/llm_eval_lab/scorers/`:

```python
from llm_eval_lab.scorers import Scorer, register_scorer


@register_scorer
class StartsWith(Scorer):
    name = "starts_with"
    description = "Output starts with `expected`."

    def score(self, output, case, ctx=None):
        return self.result(float(output.strip().startswith(str(case.expected))))
```

Options go in a `ScorerOptions` subclass assigned to `Options`; case-level checks go in
`check_case` so bad task files fail at load time. Providers subclass `Provider`, define a
`Params` model and `complete()`, and are registered in `providers/__init__.py`. Please add tests
(with injected fakes, never network calls) and a CHANGELOG entry.

## License

[MIT](LICENSE). Copyright (c) 2026 tuigoku1212.
