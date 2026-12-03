# Three worked examples beat a bigger model: small open models on medication extraction

*Run on 3 December 2026 with llm-eval-lab 0.2.0. Raw rows: [`results.jsonl`](results.jsonl) ·
full report: [`report.md`](report.md) · config: [`configs/ci-open-models.yaml`](../../configs/ci-open-models.yaml)*

**The question.** Can a 3-4B open-weight model, running on a CPU with no GPU, turn a short
clinical note into a correct structured medication order? What should you change first when it
can't?

**The setup.**
- **Task:** [`clinical-extraction-synthetic`](../../tasks/clinical-extraction-synthetic.yaml),
  47 synthetic notes, 10 of them in Vietnamese. Each answer is JSON with four fields
  (medication, dose, route, frequency). A case passes only when all four fields match.
- **Models:** four Ollama tags at their default quantization, served by Ollama 0.40.19.
- **Hardware:** a stock `ubuntu-latest` GitHub Actions runner (4 vCPU, no GPU).
- **Settings:** temperature 0, seed 7, one request at a time.
- **Variants:** two prompts. `baseline` uses the task's system prompt. `worked-examples` adds
  three solved notes whose drugs do not appear anywhere in the evaluation set.
- **How it ran:** through the [`eval.yml`](../../.github/workflows/eval.yml) workflow, with no
  API key and no cost beyond Actions minutes.

## Result

| Model | `baseline` | `worked-examples` | Cases fixed / broken by the examples | p50 latency (examples) |
|---|--:|--:|--:|--:|
| `phi4-mini` | 36/47 (76.6%) | **37/47 (78.7%)** | 4 / 3 | 3.0 s |
| `qwen2.5:3b` | 34/47 (72.3%) | 35/47 (74.5%) | 5 / 4 | 2.2 s |
| `gemma3:4b` | 15/47 (31.9%) | 35/47 (74.5%) | 21 / 1 | 9.9 s |
| `llama3.2:3b` | 10/47 (21.3%) | 35/47 (74.5%) | **25 / 0** | 2.3 s |

95% Wilson intervals on 47 cases are wide, roughly ±12 percentage points around 75%. Read the
top four rows as a tie, and the two baseline failures as real.

## What the numbers say

1. **The weak baselines were mostly about format, not understanding.** In the baseline run,
   `gemma3:4b` had the wrong frequency in 29 of its 32 failures. It answered `"daily"`
   where the task asks for `"once daily"`, or copied `"q12h"` verbatim. `llama3.2:3b` put the
   route into the dose (`"500 mg PO"`) in 31 failures. Both models had chosen the right drug in
   most of these cases.
2. **Showing beats telling.** The system prompt already lists every expansion rule (`BID ->
   twice daily`, ...). Three worked examples fixed 25 cases for Llama and 21 for Gemma, and
   broke at most one. For the two stronger models the examples changed little: about as many
   cases broke as were fixed.
3. **Vietnamese is the hardest slice.** The best score on the 10 Vietnamese notes is 80%
   (`gemma3:4b` with examples), and most models score 40-60%. The typical error is the local
   spelling instead of the English generic name: `amlodipin`, `gliclazid`, `alendronat`. One
   model answered a Vietnamese note with `"12单位"`: correct meaning, wrong language.
4. **Two cases defeat every model**: `vi-05` and `vi-07`. "trước khi ngủ" means "before
   sleep", and the task expects `"at bedtime"`. Models answered `"once daily"` (wrong) or
   `"before bedtime"`. Exact matching counts `"before bedtime"` as a miss, although a clinician
   would accept it. A synonym table or an LLM judge would score this more fairly; for now the
   task is strict on purpose.
5. **The runs are fully reproducible.** This run repeated the `baseline` variant from an
   earlier run on a different runner instance. All 188 outputs were byte-identical. Latency was
   not: each model's p50 differed by 20-30% between the two runners, so treat the latencies
   as rough.
6. **Size is not speed on a CPU.** `gemma3:4b` took about 10 s per note, against 2-3 s for the
   3-3.8B models, with the same accuracy once it had examples.

## What this does not show

- The notes are synthetic, short and single-order. Real notes are longer, messier and often
  contain several orders.
- 47 cases come from one author. Treat the per-tag rows with 1-3 cases as anecdotes.
- One quantization per model, one decoding setting, one seed. Temperature 0 makes runs
  repeatable, not necessarily representative.
- No frontier or API models are in this run. Use `configs/anthropic.yaml` for those.

## Reproduce

From GitHub: **Actions → Eval (open models on the runner) → Run workflow** (about 30 minutes),
then download the `eval-run` artifact. Locally, with Ollama running:

```bash
for m in llama3.2:3b qwen2.5:3b gemma3:4b phi4-mini; do ollama pull "$m"; done
uv run llm-eval run configs/ci-open-models.yaml
```
