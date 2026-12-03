# Eval report: open-models-cpu

> Four small open-weight models (3-4B parameters, Ollama default quantization), CPU only, on the synthetic medication-extraction task, with and without three worked examples in the system prompt. temperature 0, fixed seed, one request at a time so latencies are not inflated by queueing.

- **Run:** `20261203-105001-open-models-cpu` (2026-12-03T11:17:53+00:00, llm-eval-lab 0.2.0)
- **Scope:** 4 models x 2 prompt variants x 1 task (47 cases) = 376 evaluations
- **Cache:** 0 of 376 responses served from cache
- **Est. cost:** $0.0000 at list prices (new spend this run: $0.0000)
- **Flags:** 0 refusals, 0 fallback-served answers, 0 errors

## Leaderboard

| # | Model | Pass rate | Mean score | p50 latency | p95 latency | Tokens in / out | Est. cost | Flags |
|--:|---|--:|--:|--:|--:|--:|--:|---|
| 1 | `phi4-mini [worked-examples]` | 78.7% (37/47) | 0.941 | 3.02 s | 3.45 s | 29,461 / 1,621 | $0.0000 | - |
| 2 | `phi4-mini [baseline]` | 76.6% (36/47) | 0.936 | 3.26 s | 3.60 s | 19,262 / 1,936 | $0.0000 | - |
| 3 | `llama3.2:3b [worked-examples]` | 74.5% (35/47) | 0.936 | 2.32 s | 2.60 s | 31,045 / 1,592 | $0.0000 | - |
| 4 | `gemma3:4b [worked-examples]` | 74.5% (35/47) | 0.936 | 9.89 s | 10.46 s | 31,089 / 2,081 | $0.0000 | - |
| 5 | `qwen2.5:3b [worked-examples]` | 74.5% (35/47) | 0.894 | 2.21 s | 2.95 s | 31,019 / 1,692 | $0.0000 | - |
| 6 | `qwen2.5:3b [baseline]` | 72.3% (34/47) | 0.926 | 2.41 s | 2.66 s | 20,209 / 1,921 | $0.0000 | - |
| 7 | `gemma3:4b [baseline]` | 31.9% (15/47) | 0.814 | 8.82 s | 9.42 s | 20,467 / 2,326 | $0.0000 | - |
| 8 | `llama3.2:3b [baseline]` | 21.3% (10/47) | 0.702 | 2.67 s | 4.54 s | 20,517 / 2,144 | $0.0000 | - |

Ranked by pass rate, then mean score, then cost. Latency percentiles exclude errored calls; cached rows report the latency of the original call.

## Per-task breakdown

Pass rate (mean score) per task.

| Model | clinical-extraction-synthetic |
|---|--:|
| `phi4-mini [worked-examples]` | 78.7% (0.94) |
| `phi4-mini [baseline]` | 76.6% (0.94) |
| `llama3.2:3b [worked-examples]` | 74.5% (0.94) |
| `gemma3:4b [worked-examples]` | 74.5% (0.94) |
| `qwen2.5:3b [worked-examples]` | 74.5% (0.89) |
| `qwen2.5:3b [baseline]` | 72.3% (0.93) |
| `gemma3:4b [baseline]` | 31.9% (0.81) |
| `llama3.2:3b [baseline]` | 21.3% (0.70) |

## Per-tag breakdown

Pass rate on the cases carrying each tag (a case can carry several tags).

| Tag | Cases | `phi4-mini [worked-examples]` | `phi4-mini [baseline]` | `llama3.2:3b [worked-examples]` | `gemma3:4b [worked-examples]` | `qwen2.5:3b [worked-examples]` | `qwen2.5:3b [baseline]` | `gemma3:4b [baseline]` | `llama3.2:3b [baseline]` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `distractor` | 10 | 90.0% | 80.0% | 80.0% | 80.0% | 70.0% | 70.0% | 0.0% | 0.0% |
| `vietnamese` | 10 | 60.0% | 60.0% | 40.0% | 80.0% | 50.0% | 40.0% | 40.0% | 10.0% |
| `abbreviations` | 9 | 88.9% | 77.8% | 88.9% | 55.6% | 100.0% | 88.9% | 33.3% | 11.1% |
| `inpatient` | 8 | 87.5% | 87.5% | 100.0% | 100.0% | 100.0% | 100.0% | 25.0% | 37.5% |
| `prn` | 6 | 100.0% | 100.0% | 66.7% | 100.0% | 66.7% | 83.3% | 16.7% | 33.3% |
| `brand-name` | 3 | 33.3% | 66.7% | 33.3% | 33.3% | 0.0% | 33.3% | 33.3% | 0.0% |
| `dose-change` | 3 | 33.3% | 0.0% | 66.7% | 66.7% | 33.3% | 66.7% | 0.0% | 0.0% |
| `weekly` | 3 | 66.7% | 100.0% | 100.0% | 100.0% | 66.7% | 66.7% | 66.7% | 33.3% |
| `biologic` | 2 | 100.0% | 50.0% | 50.0% | 50.0% | 100.0% | 50.0% | 50.0% | 50.0% |
| `insulin` | 2 | 0.0% | 50.0% | 50.0% | 50.0% | 50.0% | 0.0% | 50.0% | 50.0% |
| `intramuscular` | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `formatting` | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| `inhaled` | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `single-dose` | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `titration` | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| `units` | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |

## Failures

Showing 20 of 139 failed evaluations, grouped by case. Full rows are in `results.jsonl`.

### `gemma3:4b [worked-examples]` / clinical-extraction-synthetic / note-01 (score 0.75)

**Why:** frequency: expected 'twice daily', got 'twice daily with meals'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "500 mg",
-  "frequency": "twice daily",
+  "frequency": "twice daily with meals",
   "medication": "metformin",
   "route": "oral"
 }
```

### `gemma3:4b [baseline]` / clinical-extraction-synthetic / note-01 (score 0.75)

**Why:** frequency: expected 'twice daily', got 'twice daily with meals'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "500 mg",
-  "frequency": "twice daily",
+  "frequency": "twice daily with meals",
   "medication": "metformin",
   "route": "oral"
 }
```

### `llama3.2:3b [baseline]` / clinical-extraction-synthetic / note-01 (score 0.75)

**Why:** dose: expected '500 mg', got '500 mg PO'

```diff
--- expected
+++ actual
@@ -1,5 +1,5 @@
 {
-  "dose": "500 mg",
+  "dose": "500 mg PO",
   "frequency": "twice daily",
   "medication": "metformin",
   "route": "oral"
```

### `gemma3:4b [baseline]` / clinical-extraction-synthetic / note-02 (score 0.75)

**Why:** frequency: expected 'once daily', got 'daily'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "10 mg",
-  "frequency": "once daily",
+  "frequency": "daily",
   "medication": "lisinopril",
   "route": "oral"
 }
```

### `llama3.2:3b [baseline]` / clinical-extraction-synthetic / note-02 (score 0.50)

**Why:** dose: expected '10 mg', got '10 mg PO daily'; frequency: expected 'once daily', got 'daily'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
-  "dose": "10 mg",
-  "frequency": "once daily",
+  "dose": "10 mg PO daily",
+  "frequency": "daily",
   "medication": "lisinopril",
   "route": "oral"
 }
```

### `gemma3:4b [baseline]` / clinical-extraction-synthetic / note-03 (score 0.75)

**Why:** frequency: expected 'every 24 hours', got 'q24h'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "1 g",
-  "frequency": "every 24 hours",
+  "frequency": "q24h",
   "medication": "ceftriaxone",
   "route": "intravenous"
 }
```

### `gemma3:4b [baseline]` / clinical-extraction-synthetic / note-05 (score 0.75)

**Why:** frequency: expected 'every 4 hours as needed', got 'q4h as needed'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "2 puffs",
-  "frequency": "every 4 hours as needed",
+  "frequency": "q4h as needed",
   "medication": "albuterol",
   "route": "inhaled"
 }
```

### `phi4-mini [worked-examples]` / clinical-extraction-synthetic / note-06 (score 0.75)

**Why:** frequency: expected 'at bedtime', got 'once nightly'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "at bedtime",
+  "frequency": "once nightly",
   "medication": "atorvastatin",
   "route": "oral"
 }
```

### `phi4-mini [baseline]` / clinical-extraction-synthetic / note-06 (score 0.75)

**Why:** frequency: expected 'at bedtime', got 'every 8 hours as needed'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "at bedtime",
+  "frequency": "every 8 hours as needed",
   "medication": "atorvastatin",
   "route": "oral"
 }
```

### `qwen2.5:3b [worked-examples]` / clinical-extraction-synthetic / note-06 (score 0.75)

**Why:** frequency: expected 'at bedtime', got 'once hourly'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "at bedtime",
+  "frequency": "once hourly",
   "medication": "atorvastatin",
   "route": "oral"
 }
```

### `qwen2.5:3b [baseline]` / clinical-extraction-synthetic / note-06 (score 0.75)

**Why:** frequency: expected 'at bedtime', got 'once nightly'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "at bedtime",
+  "frequency": "once nightly",
   "medication": "atorvastatin",
   "route": "oral"
 }
```

### `gemma3:4b [baseline]` / clinical-extraction-synthetic / note-06 (score 0.75)

**Why:** frequency: expected 'at bedtime', got 'once daily at bedtime'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "at bedtime",
+  "frequency": "once daily at bedtime",
   "medication": "atorvastatin",
   "route": "oral"
 }
```

### `llama3.2:3b [baseline]` / clinical-extraction-synthetic / note-06 (score 0.50)

**Why:** dose: expected '40 mg', got '40 mg PO'; frequency: expected 'at bedtime', got 'qHS'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
-  "dose": "40 mg",
-  "frequency": "at bedtime",
+  "dose": "40 mg PO",
+  "frequency": "qHS",
   "medication": "atorvastatin",
   "route": "oral"
 }
```

### `phi4-mini [baseline]` / clinical-extraction-synthetic / note-07 (score 0.75)

**Why:** frequency: expected 'once daily', got 'daily'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "50 mcg",
-  "frequency": "once daily",
+  "frequency": "daily",
   "medication": "levothyroxine",
   "route": "oral"
 }
```

### `gemma3:4b [worked-examples]` / clinical-extraction-synthetic / note-07 (score 0.75)

**Why:** frequency: expected 'once daily', got 'once daily before breakfast'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "50 mcg",
-  "frequency": "once daily",
+  "frequency": "once daily before breakfast",
   "medication": "levothyroxine",
   "route": "oral"
 }
```

### `gemma3:4b [baseline]` / clinical-extraction-synthetic / note-07 (score 0.75)

**Why:** frequency: expected 'once daily', got 'daily before breakfast'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "50 mcg",
-  "frequency": "once daily",
+  "frequency": "daily before breakfast",
   "medication": "levothyroxine",
   "route": "oral"
 }
```

### `llama3.2:3b [baseline]` / clinical-extraction-synthetic / note-07 (score 0.50)

**Why:** dose: expected '50 mcg', got '50 mcg PO'; frequency: expected 'once daily', got 'daily before breakfast'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
-  "dose": "50 mcg",
-  "frequency": "once daily",
+  "dose": "50 mcg PO",
+  "frequency": "daily before breakfast",
   "medication": "levothyroxine",
   "route": "oral"
 }
```

### `phi4-mini [baseline]` / clinical-extraction-synthetic / note-08 (score 0.75)

**Why:** frequency: expected 'every 2 weeks', got 'every other week'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "every 2 weeks",
+  "frequency": "every other week",
   "medication": "adalimumab",
   "route": "subcutaneous"
 }
```

### `llama3.2:3b [worked-examples]` / clinical-extraction-synthetic / note-08 (score 0.75)

**Why:** frequency: expected 'every 2 weeks', got 'every other week'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "every 2 weeks",
+  "frequency": "every other week",
   "medication": "adalimumab",
   "route": "subcutaneous"
 }
```

### `gemma3:4b [worked-examples]` / clinical-extraction-synthetic / note-08 (score 0.75)

**Why:** frequency: expected 'every 2 weeks', got 'every other week'

```diff
--- expected
+++ actual
@@ -1,6 +1,6 @@
 {
   "dose": "40 mg",
-  "frequency": "every 2 weeks",
+  "frequency": "every other week",
   "medication": "adalimumab",
   "route": "subcutaneous"
 }
```
