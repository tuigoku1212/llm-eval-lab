"""Summaries and Markdown / JSON reports for a finished run directory."""

from __future__ import annotations

import difflib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .jsonutil import JSONExtractionError, extract_json
from .runner import ResultRow, RunMeta

MAX_DIFF_LINES = 30


# ---------------------------------------------------------------------------- loading


def load_run(run_dir: str | Path) -> tuple[RunMeta, list[ResultRow]]:
    run_dir = Path(run_dir)
    meta_path, results_path = run_dir / "run.json", run_dir / "results.jsonl"
    if not meta_path.is_file() or not results_path.is_file():
        raise ConfigError(f"{run_dir}: not a run directory (expected run.json and results.jsonl)")
    meta = RunMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    rows = [
        ResultRow.model_validate_json(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return meta, rows


# ---------------------------------------------------------------------------- statistics


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (same convention as numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def cost_per_solved(cost_usd: float | None, solved: int) -> float | None:
    """Estimated cost of all calls divided by the cases that passed.

    ``None`` when no case passed (the cost bought nothing, so there is no rate to report) or
    when the cost is unknown (no price for the model). A zero price gives ``0.0``.
    """
    if solved == 0 or cost_usd is None:
        return None
    return cost_usd / solved


def aggregate(rows: Sequence[ResultRow]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(r.passed for r in rows)
    latencies = [r.latency_s for r in rows if r.error is None]
    costs = [r.cost_usd for r in rows if r.cost_usd is not None]
    cost = sum(costs) if costs else None
    return {
        "n": n,
        "passed": passed,
        "pass_rate": passed / n if n else 0.0,
        "mean_score": sum(r.score for r in rows) / n if n else 0.0,
        "p50_latency_s": percentile(latencies, 50),
        "p95_latency_s": percentile(latencies, 95),
        "input_tokens": sum(r.input_tokens for r in rows),
        "output_tokens": sum(r.output_tokens for r in rows),
        "cost_usd": cost,
        "cost_per_solved_usd": cost_per_solved(cost, passed),
        "refusals": sum(r.refusal for r in rows),
        "fallbacks": sum(r.fallback_ran for r in rows),
        "errors": sum(r.error is not None for r in rows),
        "cache_hits": sum(r.cached for r in rows),
    }


def _rank_key(entry: dict[str, Any]) -> tuple[float, ...]:
    cost = entry["cost_usd"] if entry["cost_usd"] is not None else math.inf
    p50 = entry["p50_latency_s"] if entry["p50_latency_s"] is not None else math.inf
    return (-entry["pass_rate"], -entry["mean_score"], cost, p50)


def contestant_name(model: str, variant: str, multi_variant: bool) -> str:
    return f"{model} [{variant}]" if multi_variant else model


def summarize(meta: RunMeta, rows: Sequence[ResultRow]) -> dict[str, Any]:
    """Compute the JSON summary (leaderboard, per-task breakdown, flags, totals)."""
    multi = len(meta.prompts) > 1
    by_contestant: dict[tuple[str, str], list[ResultRow]] = defaultdict(list)
    for row in rows:
        by_contestant[(row.model, row.variant)].append(row)

    leaderboard: list[dict[str, Any]] = []
    for spec in meta.models:
        for variant in meta.prompts:
            group = by_contestant.get((spec.name, variant.name))
            if not group:
                continue
            leaderboard.append(
                {
                    "name": contestant_name(spec.name, variant.name, multi),
                    "model": spec.name,
                    "variant": variant.name,
                    "provider": spec.provider,
                    "model_id": spec.model,
                    **aggregate(group),
                }
            )
    leaderboard.sort(key=_rank_key)
    for rank, entry in enumerate(leaderboard, start=1):
        entry["rank"] = rank

    per_task: dict[str, list[dict[str, Any]]] = {}
    for task in meta.tasks:
        entries = []
        for entry in leaderboard:
            group = [
                r for r in by_contestant[(entry["model"], entry["variant"])] if r.task == task.name
            ]
            if group:
                entries.append({"name": entry["name"], **aggregate(group)})
        per_task[task.name] = entries

    per_tag = tag_breakdown(rows, leaderboard, by_contestant)

    flagged = [
        {
            "name": contestant_name(r.model, r.variant, multi),
            "task": r.task,
            "case_id": r.case_id,
            "event": "refusal" if r.refusal else "fallback",
            "served_by": r.served_by,
            "category": r.refusal_category,
            "score": r.score,
        }
        for r in rows
        if r.refusal or r.fallback_ran
    ]
    costs = [r.cost_usd for r in rows if r.cost_usd is not None]
    # A conversation can be partly cached, so look at the calls behind each row.
    calls = [call for r in rows for call in (r.turns or [r])]
    spend = [c.cost_usd for c in calls if c.cost_usd is not None and not c.cached]
    return {
        "run_id": meta.run_id,
        "name": meta.name,
        "description": meta.description,
        "created_at": meta.created_at,
        "llm_eval_version": meta.llm_eval_version,
        "duration_s": meta.duration_s,
        "scope": {
            "models": len(meta.models),
            "prompt_variants": len(meta.prompts),
            "tasks": len(meta.tasks),
            "cases": sum(t.cases for t in meta.tasks),
            "evaluations": len(rows),
        },
        "totals": {
            "passed": sum(r.passed for r in rows),
            "failed": sum(not r.passed and not r.refusal and r.error is None for r in rows),
            "refusals": sum(r.refusal for r in rows),
            "fallbacks": sum(r.fallback_ran for r in rows),
            "errors": sum(r.error is not None for r in rows),
            "cache_hits": sum(r.cached for r in rows),
            "est_cost_usd": sum(costs) if costs else None,
            "spend_usd": sum(spend) if costs else None,
        },
        "leaderboard": leaderboard,
        "per_task": per_task,
        "per_tag": per_tag,
        "multi_turn": multi_turn_breakdown(meta, leaderboard, by_contestant),
        "flagged": flagged,
    }


def tag_breakdown(
    rows: Sequence[ResultRow],
    leaderboard: Sequence[dict[str, Any]],
    by_contestant: dict[tuple[str, str], list[ResultRow]],
) -> dict[str, dict[str, Any]]:
    """Per-tag slices: ``{tag: {"cases": n, "entries": [{name, **aggregate}, ...]}}``.

    Tags carried by every case of the run (e.g. a blanket ``synthetic``) say nothing about
    where models differ, so they are left out. Tags are sorted by case count, then name.
    """
    cases_by_tag: dict[str, set[tuple[str, str]]] = defaultdict(set)
    all_cases = {(r.task, r.case_id) for r in rows}
    for row in rows:
        for tag in row.tags:
            cases_by_tag[tag].add((row.task, row.case_id))
    tags = sorted(
        (tag for tag, cases in cases_by_tag.items() if cases != all_cases),
        key=lambda tag: (-len(cases_by_tag[tag]), tag),
    )
    out: dict[str, dict[str, Any]] = {}
    for tag in tags:
        entries = []
        for entry in leaderboard:
            group = [r for r in by_contestant[(entry["model"], entry["variant"])] if tag in r.tags]
            if group:
                entries.append({"name": entry["name"], **aggregate(group)})
        out[tag] = {"cases": len(cases_by_tag[tag]), "entries": entries}
    return out


def conversation_outcome(row: ResultRow) -> str:
    """How a multi-turn case ended: one of five words.

    ``first_failed``: the first answer did not pass, so there was nothing to hold on to.
    ``held``: every answer passed. ``went_wrong``: the first answer passed and a later one was
    read and did not. ``unclear``: the first passed and a later one could not be read (a
    refusal, an empty reply, a missing format line). ``error``: a call failed.
    """
    if row.error is not None:
        return "error"
    if not row.turns[0].passed:
        return "first_failed"
    if row.passed:
        return "held"
    if any(t.readable and not t.passed for t in row.turns[1:]):
        return "went_wrong"
    return "unclear"


def multi_turn_stats(rows: Sequence[ResultRow]) -> dict[str, Any]:
    """Conversation-level counts for one contestant on one task."""
    outcomes = [conversation_outcome(row) for row in rows]
    done = [row for row, outcome in zip(rows, outcomes, strict=True) if outcome != "error"]
    by_turn = []
    for turn in range(1, max(row.planned_turns for row in rows) + 1):
        reached = [row for row in done if row.planned_turns >= turn]
        right = sum(
            len(row.turns) >= turn and all(t.passed for t in row.turns[:turn]) for row in reached
        )
        by_turn.append({"turn": turn, "right": right, "of": len(reached)})

    # Per kind of message: of the conversations still right when it was sent, how many went
    # wrong on it. Counting only those keeps early messages from being blamed for more.
    by_kind: dict[str, dict[str, int]] = {}
    for row in done:
        for before, after in zip(row.turns, row.turns[1:], strict=False):
            if not before.passed or not after.readable:
                break
            if after.kind is not None:
                entry = by_kind.setdefault(after.kind, {"faced": 0, "went_wrong": 0})
                entry["faced"] += 1
                entry["went_wrong"] += not after.passed
    return {
        "conversations": len(done),
        "first_right": sum(row.turns[0].passed for row in done),
        "first_unreadable": sum(not row.turns[0].readable for row in done),
        **{name: outcomes.count(name) for name in ("held", "went_wrong", "unclear")},
        "errors": outcomes.count("error"),
        "by_turn": by_turn,
        "by_kind": dict(sorted(by_kind.items())),
    }


def multi_turn_breakdown(
    meta: RunMeta,
    leaderboard: Sequence[dict[str, Any]],
    by_contestant: dict[tuple[str, str], list[ResultRow]],
) -> dict[str, list[dict[str, Any]]]:
    """``{task: [{name, **multi_turn_stats}, ...]}`` for the tasks that have follow-ups."""
    out: dict[str, list[dict[str, Any]]] = {}
    for task in meta.tasks:
        for entry in leaderboard:
            group = [
                r
                for r in by_contestant[(entry["model"], entry["variant"])]
                if r.task == task.name and r.planned_turns > 1
            ]
            if group:
                out.setdefault(task.name, []).append(
                    {"name": entry["name"], **multi_turn_stats(group)}
                )
    return out


# ---------------------------------------------------------------------------- formatting


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _secs(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f} s"


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if 0 < value < 0.0001:
        return "<$0.0001"
    return f"${value:.4f}"


def _cost_per_solved(entry: dict[str, Any]) -> str:
    """Leaderboard cell: a dollar figure only when one is meaningful.

    Below a cent, two significant digits are kept, so cheap models stay comparable instead of
    all reading ``<$0.0001``.
    """
    value = entry["cost_per_solved_usd"]
    if value is None:
        return "none solved" if not entry["passed"] else "n/a"
    if value == 0:
        return "free"
    decimals = max(4, 1 - math.floor(math.log10(value)))
    return f"${value:.{decimals}f}"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]], align: str) -> str:
    """Render a Markdown table; ``align`` has one char per column: l, r or c."""
    marks = {"l": "---", "r": "--:", "c": ":-:"}
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(marks[a] for a in align) + "|",
    ]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _flags(entry: dict[str, Any]) -> str:
    parts = []
    for key, word in (("refusals", "refusal"), ("fallbacks", "fallback"), ("errors", "error")):
        if entry[key]:
            parts.append(_plural(entry[key], word))
    return ", ".join(parts) or "-"


def render_leaderboard(summary: dict[str, Any]) -> str:
    rows = [
        (
            e["rank"],
            f"`{e['name']}`",
            f"{_pct(e['pass_rate'])} ({e['passed']}/{e['n']})",
            f"{e['mean_score']:.3f}",
            _secs(e["p50_latency_s"]),
            _secs(e["p95_latency_s"]),
            f"{e['input_tokens']:,} / {e['output_tokens']:,}",
            _usd(e["cost_usd"]),
            _cost_per_solved(e),
            _flags(e),
        )
        for e in summary["leaderboard"]
    ]
    headers = [
        "#",
        "Model",
        "Pass rate",
        "Mean score",
        "p50 latency",
        "p95 latency",
        "Tokens in / out",
        "Est. cost",
        "Cost per solved case",
        "Flags",
    ]
    return md_table(headers, rows, "rlrrrrrrrl")


def render_per_task(summary: dict[str, Any]) -> str:
    tasks = list(summary["per_task"])
    by_task = {t: {e["name"]: e for e in summary["per_task"][t]} for t in tasks}
    rows = []
    for entry in summary["leaderboard"]:
        cells = [f"`{entry['name']}`"]
        for task in tasks:
            e = by_task[task].get(entry["name"])
            cells.append("-" if e is None else f"{_pct(e['pass_rate'])} ({e['mean_score']:.2f})")
        rows.append(cells)
    return md_table(["Model", *tasks], rows, "l" + "r" * len(tasks))


def render_per_tag(summary: dict[str, Any]) -> str:
    names = [e["name"] for e in summary["leaderboard"]]
    rows = []
    for tag, info in summary.get("per_tag", {}).items():
        by_name = {e["name"]: e for e in info["entries"]}
        cells = [f"`{tag}`", info["cases"]]
        for name in names:
            e = by_name.get(name)
            cells.append("-" if e is None else _pct(e["pass_rate"]))
        rows.append(cells)
    headers = ["Tag", "Cases", *(f"`{n}`" for n in names)]
    return md_table(headers, rows, "lr" + "r" * len(names))


def _share(part: int, whole: int) -> str:
    return "-" if not whole else f"{part}/{whole} ({part / whole:.0%})"


def render_multi_turn(entries: Sequence[dict[str, Any]]) -> list[str]:
    """Markdown blocks for one multi-turn task: outcomes, survival by turn, kind of message."""
    rows = []
    for e in entries:
        first = _share(e["first_right"], e["conversations"])
        if e["first_unreadable"]:
            first += f", {e['first_unreadable']} unreadable"
        rows.append(
            (
                f"`{e['name']}`",
                first,
                _share(e["held"], e["first_right"]),
                e["went_wrong"],
                e["unclear"],
                e["errors"] or "-",
            )
        )
    headers = ["Model", "First answer right", "Stayed right", "Went wrong", "Unclear", "Errors"]
    blocks = [md_table(headers, rows, "lrrrrr"), ""]

    turns = max(len(e["by_turn"]) for e in entries)
    rows = []
    for e in entries:
        cells = [f"{t['right']}/{t['of']}" for t in e["by_turn"]]
        rows.append([f"`{e['name']}`", *cells, *["-"] * (turns - len(cells))])
    blocks += [
        "Conversations in which every answer up to that turn was right:",
        "",
        md_table(["Model", *(f"Turn {n}" for n in range(1, turns + 1))], rows, "l" + "r" * turns),
        "",
    ]

    kinds = sorted({kind for e in entries for kind in e["by_kind"]})
    if kinds:
        rows = []
        for kind in kinds:
            stats = [e["by_kind"].get(kind, {"faced": 0, "went_wrong": 0}) for e in entries]
            rows.append([f"`{kind}`", *(_share(s["went_wrong"], s["faced"]) for s in stats)])
        blocks += [
            "Which message did it: of the conversations still right when the message was sent, "
            "how many went wrong on it:",
            "",
            md_table(
                ["Message", *(f"`{e['name']}`" for e in entries)], rows, "l" + "r" * len(entries)
            ),
            "",
        ]
    return blocks


def render_conversation_failure(row: ResultRow) -> list[str]:
    """The first answer that did not pass, with the message that led to it."""
    turn = next(t for t in row.turns if not t.passed)
    kind = f", `{turn.kind}`" if turn.kind else ""

    def quote(text: str) -> str:
        return "\n".join(f"> {line}".rstrip() for line in (text.strip() or "(empty)").splitlines())

    return [
        f"**User (turn {turn.turn} of {row.planned_turns}{kind}):**",
        "",
        quote(turn.user),
        "",
        "**Model:**",
        "",
        quote(turn.output),
        "",
    ]


def _expected_text(row: ResultRow) -> str:
    if isinstance(row.expected, dict | list):
        return json.dumps(row.expected, indent=2, sort_keys=True, ensure_ascii=False)
    if row.scorer == "regex":
        return row.reference or f"/{row.expected}/"
    if row.expected is not None:
        return str(row.expected)
    return row.reference or ""


def _actual_text(row: ResultRow) -> str:
    if isinstance(row.expected, dict | list):
        try:
            parsed = extract_json(row.output)
            return json.dumps(parsed, indent=2, sort_keys=True, ensure_ascii=False)
        except JSONExtractionError:
            pass
    return row.output


def render_diff(row: ResultRow) -> str:
    diff = list(
        difflib.unified_diff(
            _expected_text(row).splitlines(),
            _actual_text(row).splitlines(),
            fromfile="expected",
            tofile="actual",
            lineterm="",
        )
    )
    if not diff:
        return "_(no textual difference; see the scorer detail)_"
    if len(diff) > MAX_DIFF_LINES:
        hidden = len(diff) - MAX_DIFF_LINES
        diff = [*diff[:MAX_DIFF_LINES], f"... ({hidden} more diff lines)"]
    return "```diff\n" + "\n".join(diff) + "\n```"


def render_markdown(
    meta: RunMeta, rows: Sequence[ResultRow], summary: dict[str, Any], max_failures: int = 20
) -> str:
    scope, totals = summary["scope"], summary["totals"]
    multi = len(meta.prompts) > 1
    out: list[str] = [f"# Eval report: {meta.name}", ""]
    if meta.description:
        out += [f"> {meta.description.strip()}", ""]
    out += [
        f"- **Run:** `{meta.run_id}` ({meta.created_at}, llm-eval-lab {meta.llm_eval_version})",
        f"- **Scope:** {_plural(scope['models'], 'model')} x "
        f"{_plural(scope['prompt_variants'], 'prompt variant')} x "
        f"{_plural(scope['tasks'], 'task')} ({scope['cases']} cases) = "
        f"{scope['evaluations']} evaluations",
        f"- **Cache:** {totals['cache_hits']} of {scope['evaluations']} responses served from "
        f"cache",
        f"- **Est. cost:** {_usd(totals['est_cost_usd'])} at list prices "
        f"(new spend this run: {_usd(totals['spend_usd'])})",
        f"- **Flags:** {_plural(totals['refusals'], 'refusal')}, "
        f"{_plural(totals['fallbacks'], 'fallback-served answer')}, "
        f"{_plural(totals['errors'], 'error')}",
        "",
        "## Leaderboard",
        "",
        render_leaderboard(summary),
        "",
        "Ranked by pass rate, then mean score, then cost. Latency percentiles exclude errored "
        "calls; cached rows report the latency of the original call.",
        "",
        "*Cost per solved case* is the estimated cost of all of a model's calls divided by the "
        "cases that passed. It reads *none solved* when no case passed, *n/a* when the model "
        "has no price, and *free* at a zero price (a local model, say), where the real cost is "
        "hardware and time, not tokens.",
        "",
        "## Per-task breakdown",
        "",
        "Pass rate (mean score) per task.",
        "",
        render_per_task(summary),
        "",
    ]
    if summary.get("per_tag"):
        out += [
            "## Per-tag breakdown",
            "",
            "Pass rate on the cases carrying each tag (a case can carry several tags).",
            "",
            render_per_tag(summary),
            "",
        ]
    if summary.get("multi_turn"):
        out += [
            "## Multi-turn conversations",
            "",
            "The user's messages are scripted and every answer is scored. *Stayed right* counts "
            "only conversations whose first answer was right. *Went wrong* means a later answer "
            "was read and did not pass; *Unclear* means a later answer could not be read (a "
            "refusal, an empty reply, a missing format line). A conversation passes in the "
            "leaderboard when every answer in it does, and its latency, tokens and cost cover "
            "all of its turns.",
            "",
        ]
        for task_name, entries in summary["multi_turn"].items():
            out += [f"### {task_name}", "", *render_multi_turn(entries)]

    if summary["flagged"]:
        out += [
            "## Refusals and fallbacks",
            "",
            "Refusals are recorded as failures and never scored as text. Fallback rows were "
            "answered by a **different model** than the one requested (see *Served by*): they "
            "are scored, but review them before crediting the requested model.",
            "",
            md_table(
                ["Model", "Task", "Case", "Event", "Served by", "Category / score"],
                [
                    (
                        f"`{f['name']}`",
                        f["task"],
                        f["case_id"],
                        f["event"],
                        f"`{f['served_by']}`" if f["served_by"] else "-",
                        (f["category"] or "-")
                        if f["event"] == "refusal"
                        else f"score {f['score']:.2f}",
                    )
                    for f in summary["flagged"]
                ],
                "llllll",
            ),
            "",
        ]

    task_order = {t.name: i for i, t in enumerate(meta.tasks)}
    contestant_order = {e["name"]: i for i, e in enumerate(summary["leaderboard"])}
    failures = sorted(
        (r for r in rows if not r.passed and not r.refusal),
        key=lambda r: (
            task_order.get(r.task, 0),
            r.task,
            r.case_id,
            contestant_order.get(contestant_name(r.model, r.variant, multi), 0),
        ),
    )
    out += ["## Failures", ""]
    if not failures:
        out += ["No failures. Every case met its pass threshold.", ""]
    else:
        shown = failures[:max_failures]
        out += [
            f"Showing {len(shown)} of {len(failures)} failed evaluations, grouped by case. "
            "Full rows are in `results.jsonl`.",
            "",
        ]
        for row in shown:
            name = contestant_name(row.model, row.variant, multi)
            out.append(f"### `{name}` / {row.task} / {row.case_id} (score {row.score:.2f})")
            out.append("")
            if row.error:
                out += [f"**Error ({row.error_kind}):** {row.error}", ""]
                continue
            if row.detail:
                out += [f"**Why:** {row.detail}", ""]
            if row.fallback_ran:
                out += [f"_Served by fallback model `{row.served_by}`._", ""]
            out += render_conversation_failure(row) if row.turns else [render_diff(row), ""]
    return "\n".join(out).rstrip() + "\n"


def write_report(run_dir: str | Path, max_failures: int = 20) -> tuple[Path, dict[str, Any]]:
    """(Re)generate ``report.md`` and ``summary.json`` for a run directory."""
    run_dir = Path(run_dir)
    meta, rows = load_run(run_dir)
    summary = summarize(meta, rows)
    report_path = run_dir / "report.md"
    report_path.write_text(render_markdown(meta, rows, summary, max_failures), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return report_path, summary
