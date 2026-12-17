"""Compare matched worked-example checkpoints with the two frozen baselines on the grouped challenge."""

import argparse
import json
from statistics import fmean

from ..config import ROOT
from ..run import write_json
from . import worked
from ..train import compare, data, evidence, render
from .agreement import REPOS
from ..train.validate import BASE, key
from .worked_pool import POOL

BASELINES = ["server-group-base", "server-group-sheet"]
ENDPOINTS = ["expertise_passed", "expertise_verified_unflagged", "k0_passed", "k5_passed", "k0_cost", "k5_cost"]


def training_records(name, arms, run_seed):
    metrics, configs, out = [], [], {}
    for arm in arms:
        root = ROOT / "runs/train" / worked.label(arm, run_seed) / name
        cfg = json.loads((root / "config.json").read_text())
        ck = json.loads((root / "checkpoint.json").read_text())
        rows = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
        if ck["steps"] != len(rows) or [k for r in rows for k in r["questions"]] != cfg["order"]:
            raise ValueError("Unfinished or inconsistent training epoch")
        configs.append(cfg)
        metrics.append([(r["questions"], r["active_tokens"], r["forward_tokens"]) for r in rows])
        out[arm] = {
            "steps": len(rows),
            "active_tokens": sum(r["active_tokens"] for r in rows),
            "forward_tokens": sum(r["forward_tokens"] for r in rows),
            "nll_before": ck["probe_before"]["nll"],
            "nll_after": ck["probe_after"]["nll"],
        }
    if len(arms) == 2 and (metrics[0] != metrics[1] or configs[0]["bundle_sha256"] != configs[1]["bundle_sha256"]):
        raise ValueError("The training arms were not matched")
    pairs = list(configs[0]["pairs"].values())
    return {
        "arms": out,
        "eligible": len(pairs),
        "pool_questions": configs[0]["candidate_questions"],
        "multi_file": sum(p["multi"] for p in pairs),
        "same_answer": sum(p["identical_text"] for p in pairs),
        "control_fully_verified": sum(p["control_fully_verified"] for p in pairs),
        "control_mean_raw": fmean(p["control_passed"] for p in pairs),
        "candidate_spend": configs[0]["shared_candidate_spend"],
    }


def snapshot(name, tags, out, task_subset=None):
    fields = [
        "question",
        "budget",
        "sample",
        "raw_credit",
        "input_tokens",
        "output_tokens",
        "cost",
        "strict_credit",
        "written_tokens",
    ]
    grid = {}
    for tag in tags:
        _, rows = compare.load_grid(tag, name)
        audits = {
            key(r): r for r in map(json.loads, (BASE / tag / name / "dependence-v1.jsonl").read_text().splitlines())
        }
        grid[tag] = []
        for r in sorted(rows, key=key):
            if task_subset is not None and r["task"] not in task_subset:
                continue
            audit = audits[key(r)]
            credit = 0 if audit["flags"] else audit["verified_credit"] or 0
            written = len(render.TOKENIZER.encode_ordinary(r["answer"]))
            grid[tag].append(
                [*key(r), r["passed"], r["input_tokens"], r["output_tokens"], r["cost"], credit, written]
            )
    write_json(out, {"columns": fields, "rows": grid})


def unexposed_questions(name):
    pairs, _ = worked.dataset(name)
    tool = render.TOKENIZER.encode_special("message_tool")
    message_end = render.TOKENIZER.encode_special("end_message")
    spans = []
    for pair in pairs.values():
        prompt = pair.contexts[1]
        for i, token in enumerate(prompt):
            if token != tool:
                continue
            end = prompt.index(message_end, i + 1)
            start = prompt.index(render.ANSWER, i + 1, end) + 1
            body = render.TOKENIZER.decode(prompt[start:end])
            spans.extend(evidence.spans([{"role": "tool", "content": body}]))
    _, tasks = data.grouped_split(data.tasks(name))
    touched = {
        t.id
        for t in tasks
        if any(path == d["path"] and a <= d["end"] and b >= d["start"] for d in t.defs for path, a, b in spans)
    }
    recorded = json.loads((POOL / name / "context-exposure.json").read_text())
    if set(recorded["any_annotated_lines_visible_in_training_k5_context"]) != touched:
        raise ValueError("Archived visible tool messages disagree with the source exposure audit")
    return {t.id for t in tasks} - touched


def report(name, arms, run_seed):
    tags = [worked.label(a, run_seed) for a in arms]
    root = BASE / "comparisons" / name
    clean = unexposed_questions(name)
    result = {"training": training_records(name, arms, run_seed), "seed": run_seed, "slices": {}}
    for first in BASELINES + ([tags[1]] if len(tags) > 1 else []):
        others = [tag for tag in tags if tag != first]
        comparison = compare.comparison(name, [first, *others], [0, 5], 2, True, extra_slices={"unexposed": clean})
        for label, item in comparison["slices"].items():
            section = result["slices"].setdefault(
                label, {"tasks": item["tasks"], "conditions": {}, "differences": {}}
            )
            for tag, sc in item["expertise"].items():
                section["conditions"][tag] = {
                    "E2": sc["passed"],
                    "strict_E2": sc["verified_unflagged"],
                    "budgets": item["means"][tag],
                }
            for contrast, values in item["paired_differences"].items():
                section["differences"][contrast] = {k: values[k] for k in ENDPOINTS}
    vals = result["slices"]["all"]["conditions"]
    result["above_both_baselines"] = {
        a: vals[t]["E2"] > max(vals[b]["E2"] for b in BASELINES) for a, t in zip(arms, tags, strict=True)
    }
    write_json(root / f"worked-s{run_seed}-result.json", result)
    snapshot(name, BASELINES + tags, root / f"worked-s{run_seed}-grid.json")
    print(name, {k: round(v["E2"], 3) for k, v in vals.items()}, result["above_both_baselines"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", nargs="+", choices=worked.ARMS, default=list(worked.ARMS))
    args = p.parse_args()
    if len(set(args.arms)) != len(args.arms):
        p.error("Use each arm only once")
    reports = [report(name, args.arms, args.seed) for name in REPOS]
    print(
        "Qualifying on both repositories:",
        [a for a in args.arms if all(r["above_both_baselines"][a] for r in reports)],
    )
