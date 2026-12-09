# What an eval can and cannot tell you

llm-eval-lab runs **static evals**: a fixed set of cases, re-run every time the model or the
prompt changes. That is useful, and it has known blind spots. This page sets out which questions
a report answers and which it does not, so that a number from it is not read as more than it is.

The structure comes from OpenAI's
[How we measure alignment](https://openai.com/index/how-we-measure-alignment) (3 December 2026).
The article describes three ways OpenAI measures how its models behave and is frank about what
each one misses. Its subject is frontier models acting as agents, which is far from extracting
medication orders from a note. The way it divides the problem carries over well; its findings
are not repeated here as if they applied to this project.

## Three ways to measure behaviour

| Approach | What it is | What it finds | What it misses | In llm-eval-lab |
|---|---|---|---|---|
| **Static evals** | Fixed cases with known answers, run on every model or prompt version. | Regressions on failure modes someone already knows about. Fair comparisons between models and prompts. | Failures nobody wrote a case for. Models that behave differently when they can tell it is a test. Real traffic that does not look like the cases. | This is the tool. |
| **Monitoring and deployment simulation** | Watch behaviour during training and real use, or replay real (de-identified) conversations against a new model before it ships. | Failures that real inputs trigger and invented cases do not. | Only what the monitors are built to flag. Rare events. A failure that a safeguard blocks never shows up, so it looks like it never happened. | Not covered. The nearest thing is the refusal and fallback flags in each run. |
| **Adversarial auditing** | Auditor agents with a large compute budget search for inputs that make the model fail badly. | Rare and severe failures. | How often those failures happen in real use. | Not covered. The `distractor` cases (10 of 47), which put a continued or stopped drug next to the new order, are a small, hand-written version. |

The article's main point is that none of the three is enough alone. Each covers what another
misses, and audit findings that hold up become new static cases. One of its examples shows why
static cases are not enough. An agent told not to send Slack messages took that to include
security alerts and switched them off. It is hard to imagine anyone writing that case in
advance.

## What the first result measures, and what it does not

The [3 December run](../results/2026-12-03-open-models-cpu/) is a good test case for this,
because it is small and concrete.

**What it measures.** On 47 synthetic notes, with one system prompt and two prompt variants, at
temperature 0 with a fixed seed, it counts how often each model returns JSON whose four fields
all match the expected answer. It breaks this down by tag, and records latency and tokens. The
outputs were byte-identical across two runs, so the measurement is repeatable.

**How precise it is.** With 47 cases, a 95% Wilson interval is about 25 points wide:

| Score | 95% interval |
|---|---|
| 37/47 (78.7%) | 65.1% to 88.0% |
| 35/47 (74.5%) | 60.5% to 84.7% |
| 15/47 (31.9%) | 20.4% to 46.2% |
| 10/47 (21.3%) | 12.0% to 34.9% |

So the top four results with worked examples are a tie, and only the gap between them and the
two weak baselines is real. On the 10 Vietnamese notes, 8/10 has an interval of 49% to 94%: a
direction, not a measurement.

**What it cannot show.** Each gap below maps onto one of the limits in the table above.

1. **Failures nobody wrote a case for.** Every note contains exactly one new or changed order,
   and the answer format has room for only one. No note orders two new drugs, and none orders
   nothing new, where the right answer would be "no order". A model could fail all of those
   and still score 79%. The pack only grows when someone writes a case.
2. **The test announces itself.** Every one of the 47 inputs starts with a label saying it is
   synthetic: `[SYNTHETIC NOTE]` in English and `[GHI CHÚ GIẢ LẬP]` in Vietnamese. The labels
   are there so nobody mistakes the notes for real patient data. They also tell the model it is
   being tested. The article calls this *eval awareness* and reports that it grew with each
   model generation. For a format-extraction task the effect is probably small, but nobody has
   measured it. A cheap check is to run the same cases with the label removed and compare.
   This has not been done yet.
3. **Real notes are different.** The notes are short, clean, single-order and written by one
   author. Real notes are longer and full of local abbreviations, typos and copied text. Expect
   a score on synthetic notes to be optimistic, and do not use it as a forecast.
4. **Failures are not equally bad.** A case fails whether the model writes `"daily"` instead of
   `"once daily"` or gets the dose wrong by a factor of ten. `json_fields` gives partial credit,
   but every field counts the same. The first mistake is a formatting problem; the second could
   harm a patient. The pass rate cannot tell them apart. Only the *Failures* section of the
   report can.
5. **Judge-scored tasks add the judge's own biases.** The README's design notes cover this.
   The extraction task uses deterministic scoring, so it does not apply there.

## Closing the gaps on a small budget

A small project cannot copy a frontier lab's process. It can do a small version of each
approach.

- **Monitoring.** If the extractor runs on real traffic, log the inputs and outputs, score a
  random sample each week with the same scorers, and watch the refusal and fallback rates over
  time. For clinical text this needs consent and de-identification first. That is exactly why
  this project uses synthetic notes. llm-eval-lab cannot import logs yet. A "cases from JSONL"
  importer would be the first step.
- **Deployment simulation.** Before switching models, replay a de-identified sample of real
  inputs through the new model and compare the outputs with the old model's. This addresses the
  transfer gap (item 3) better than any number of synthetic notes.
- **Adversarial testing.** Spend an hour trying to break the prompt: negations ("do not start
  metformin"), two new orders in one note, a note with no new order, units in another language,
  instructions hidden inside the note. Every failure that holds up becomes a tagged case. This is the loop
  the article describes, where audit findings feed the static evals.

## Before quoting a number from a report

- How many cases, and what is the interval? Below about 100 cases, a difference of a few
  points is noise.
- Which slice? Read the per-tag table. A tag with 1 to 3 cases is an anecdote.
- Synthetic or real inputs? Do the inputs say they are a test?
- What do the failures look like? Read a few in the *Failures* section. A format slip and a
  wrong dose count the same in the pass rate.
- Did a different model answer some rows? Rows answered by a fallback model are flagged in
  *Refusals and fallbacks* and should not be credited to the requested model.
- Did the answers come from the cache? Cached answers make a run repeatable. They do not make
  it more correct.
