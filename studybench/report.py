"""Summarize a run under one judge: accuracy and token cost per budget, expertise per condition.

usage: python -m studybench.report runs/NAME [--judge codex:gpt-6.1-terra]
Joins each trial with its grade from that judge and writes, under runs/NAME/grades/<judge>/,
trials.csv (one row per trial, enough to recompute any cost axis; score empty if ungraded) and
summary.{json,md}. Every number in a cell is computed over the same graded trials; ungraded
trials are counted, not dropped silently. Cost per trial = input_tokens / 6 + output_tokens,
summed over the answering agent's model calls. Expertise is also reported on the paper's
output-tokens-only axis.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .config import BUDGETS, CODEBASES, CONDITIONS, INPUT_TOKEN_WEIGHT, JUDGE
from .expertise import expertise
from .judges import judge_dirname

FIELDS = ["codebase", "condition", "budget", "question_id", "topic", "rollout",
          "input_tokens", "output_tokens", "cached_tokens", "tool_calls", "model_calls", "nudges",
          "seconds"]


def cost(row: dict) -> float:
    return row["input_tokens"] * INPUT_TOKEN_WEIGHT + row["output_tokens"]


def load(run_dir: Path, grades_dir: Path) -> list[dict]:
    rows = []
    for path in sorted((run_dir / "trials").rglob("*.json")):
        trial = json.loads(path.read_text())
        grade = grades_dir / path.relative_to(run_dir / "trials")
        rows.append({k: trial[k] for k in FIELDS} | {
            "score": json.loads(grade.read_text())["score"] if grade.exists() else None,
            "answer_chars": len(trial["answer"]),
            "truncated": trial["calls"][-1]["finish_reason"] == "length"})
    return rows


def clustered_sem(rs: list[dict]) -> float:
    """Standard error of the mean score with a question's rollouts as one cluster (they are not independent:
    treating them as independent understated it by a factor of 1.35 to 1.63 on the baselines)."""
    by_question = defaultdict(list)
    for r in rs:
        by_question[r["question_id"]].append(r["score"])
    means = [statistics.fmean(v) for v in by_question.values()]
    return statistics.stdev(means) / len(means) ** 0.5 if len(means) > 1 else 0.0


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r["codebase"], r["condition"], r["budget"]].append(r)
    mean = lambda rs, f: statistics.fmean(f(r) for r in rs)
    budgets = []
    for (cb, cond, budget), trials in groups.items():
        rs = [r for r in trials if r["score"] is not None]
        if not rs:
            continue
        budgets.append({
            "codebase": cb, "condition": cond, "budget": budget, "n": len(rs),
            "ungraded": len(trials) - len(rs),
            "accuracy": mean(rs, lambda r: r["score"]),
            "accuracy_sem": clustered_sem(rs),
            "mean_cost": mean(rs, cost),
            "mean_input_tokens": mean(rs, lambda r: r["input_tokens"]),
            "mean_output_tokens": mean(rs, lambda r: r["output_tokens"]),
            "mean_cached_tokens": mean(rs, lambda r: r["cached_tokens"]),
            "mean_tool_calls": mean(rs, lambda r: r["tool_calls"]),
            "mean_model_calls": mean(rs, lambda r: r["model_calls"]),
            "truncated_frac": mean(rs, lambda r: r["truncated"]),
            "empty_answer_frac": mean(rs, lambda r: r["answer_chars"] == 0),
        })
    order = lambda b: (list(CODEBASES).index(b["codebase"]), list(CONDITIONS).index(b["condition"]),
                       list(BUDGETS).index(b["budget"]))
    budgets.sort(key=order)
    curves = defaultdict(list)
    for b in budgets:
        curves[b["codebase"], b["condition"]].append(b)
    expertises = [{"codebase": cb, "condition": cond, "budgets": [b["budget"] for b in bs],
                   "expertise": expertise([(b["mean_cost"], b["accuracy"]) for b in bs]),
                   "expertise_output_only": expertise([(b["mean_output_tokens"], b["accuracy"]) for b in bs])}
                  for (cb, cond), bs in curves.items()]
    return {"cost": "input_tokens/6 + output_tokens", "budgets": budgets, "expertise": expertises}


def markdown(summary: dict, judge: str) -> str:
    out = ["# Summary", "", f"Judge: `{judge}`. Cost = {summary['cost']} per question "
           "(mean over graded trials).", ""]
    for cb in CODEBASES:
        bs = [b for b in summary["budgets"] if b["codebase"] == cb]
        if not bs:
            continue
        out += [f"## {cb}", "", "| condition | budget | graded | accuracy | ± sem | cost | input tok | "
                "output tok | tool calls | truncated |", "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
        out += [f"| {b['condition']} | {b['budget']} | {b['n']}/{b['n'] + b['ungraded']} | {b['accuracy']:.1f} | "
                f"{b['accuracy_sem']:.1f} | {b['mean_cost']:,.0f} | {b['mean_input_tokens']:,.0f} | "
                f"{b['mean_output_tokens']:,.0f} | {b['mean_tool_calls']:.1f} | "
                f"{b['truncated_frac']:.0%} |" for b in bs]
        out.append("")
    out += ["## Expertise (weighted AUC, anchor 3k tokens)", "",
            "| codebase | condition | budgets | expertise (in/6+out) | expertise (output only) |",
            "|---|---|---|--:|--:|"]
    out += [f"| {e['codebase']} | {e['condition']} | {','.join(e['budgets'])} | {e['expertise']:.2f} | "
            f"{e['expertise_output_only']:.2f} |" for e in summary["expertise"]]
    return "\n".join(out) + "\n"


def write(run_dir: Path, judge: str):
    out_dir = run_dir / "grades" / judge_dirname(judge)
    rows = load(run_dir, out_dir)
    if not any(r["score"] is not None for r in rows):
        print(f"no trials graded by {judge} in {run_dir}")
        return
    with open(out_dir / "trials.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows) | {"judge": judge}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "summary.md").write_text(md := markdown(summary, judge))
    print(md)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--judge", default=JUDGE)
    a = p.parse_args()
    write(a.run_dir, a.judge)
