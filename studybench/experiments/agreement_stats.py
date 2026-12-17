"""Summarize the frozen agreement grid. Bootstrap tasks, keeping repeated draws together."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from statistics import fmean

import numpy as np

from ..run import write_json
from .agreement import OUT, REPOS


def strict_credit(r):
    if not r["calibrated"]:
        return None
    a = r["audit"]
    return r["passed"] if a["status"] == "tracked" and not a["flags"] else 0.0


def cmp(a, b):
    return (a > b) - (a < b)


def concordance(rows, segment, mode, target, matched=False):
    rankings = []
    for a, b in combinations(rows, 2):
        y, z = (r["passed"] if target == "raw" else strict_credit(r) for r in (a, b))
        if y is None or z is None or y == z:
            continue
        first, second = (r["scores"][segment] for r in (a, b))
        n, m = first["n"], second["n"]
        if (mode == "mean" and not min(n, m)) or (matched and (not min(n, m) or max(n, m) > 1.25 * min(n, m))):
            continue
        x, w = first["d"], second["d"]
        if mode == "mean":
            x, w = x / n, w / m
        sign = cmp(y, z)
        rankings.append(((1 + sign * cmp(x, w)) / 2, (1 + sign * cmp(n, m)) / 2))
    if rankings:
        teacher, longer = map(fmean, zip(*rankings))
        return teacher, longer, len(rankings)
    return None


def describe(cells):
    if not cells:
        return {"tasks": 0, "pairs": 0}
    teacher, longer, pairs = zip(*(values for _, values in cells))
    t, l = fmean(teacher), fmean(longer)
    return {
        "tasks": len(cells),
        "pairs": sum(pairs),
        "concordance": t,
        "longer": l,
        "shorter": 1 - l,
        "advantage": t - max(l, 1 - l),
    }


def intervals(cells):
    if not cells:
        return {}
    distribution = defaultdict(list)
    for stratum, values in cells:
        distribution[stratum].append(values[:2])
    rng = np.random.default_rng(30325)
    acc = np.zeros((6000, 2))
    for pop in distribution.values():
        x = np.array(pop)
        acc += x[rng.integers(len(x), size=(6000, len(x)))].sum(axis=1)
    t, l = (acc / len(cells)).T
    return {
        metric: np.quantile(v, [0.025, 0.975]).tolist()
        for metric, v in [("concordance_ci", t), ("advantage_ci", t - np.maximum(l, 1 - l))]
    }


def correlation(rows, segment, target):
    pairs = [(r["scores"][segment]["d"], r["passed"] if target == "raw" else strict_credit(r)) for r in rows]
    pairs = [(x, y) for x, y in pairs if y is not None]
    if len(pairs) < 2 or any(len(set(s)) < 2 for s in zip(*pairs)):
        return None
    return float(np.corrcoef(np.array(pairs).T)[0, 1])


def analyze():
    tasks = {}
    inventory = {}
    for name in REPOS:
        root = OUT / name
        cfg = json.loads((root / "config.json").read_text())
        compact_path = root / "scores.jsonl"
        raw_path = root / "episodes.jsonl"
        rows = [
            json.loads(line) for line in (raw_path if raw_path.exists() else compact_path).read_text().splitlines()
        ]
        expected = {(k, s) for k, t in cfg["tasks"].items() for s in range(t["samples"])}
        if len(rows) != len(expected) or {(r["task"], r["sample"]) for r in rows} != expected:
            raise ValueError(f"Incomplete or duplicate grid for {name}")
        if raw_path.exists():
            compact = []
            for r in sorted(rows, key=lambda r: (r["task"], r["sample"])):
                compact.append(
                    {
                        **{k: v for k, v in r.items() if k not in ("answer", "audit")},
                        "answer_sha256": hashlib.sha256(r["answer"].encode()).hexdigest(),
                        "audit": {k: r["audit"][k] for k in ("flags", "status", "verified_credit")},
                    }
                )
            tmp = compact_path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in compact))
            tmp.replace(compact_path)
        for k, entry in cfg["tasks"].items():
            tasks[name, k] = (
                entry["multi"],
                sorted([r for r in rows if r["task"] == k], key=lambda r: r["sample"]),
            )
        replay = [r for r in rows if r["replay_n"]]
        first_four = [rs[:4] for (repo, _), (_, rs) in tasks.items() if repo == name]
        strict_groups = [[strict_credit(r) for r in group] for group in first_four if group[0]["calibrated"]]
        inventory[name] = {
            "tasks": len(cfg["tasks"]),
            "rollouts": len(rows),
            "calibrated_tasks": len({r["task"] for r in rows if r["calibrated"]}),
            "empty": sum(r["empty"] for r in rows),
            "truncated": sum(r["truncated"] for r in rows),
            "shortened_calls": sum(r["shortened"] for r in rows),
            "calls": sum(r["calls"] for r in rows),
            "output_tokens": sum(r["scores"]["total"]["n"] for r in rows),
            "sample_input_tokens": sum(r["input_tokens"] for r in rows),
            "teacher_input_tokens": sum(r["teacher_input_tokens"] for r in rows),
            "raw": fmean(fmean(r["passed"] for r in group) for group in first_four),
            "strict": fmean(map(fmean, strict_groups)) if strict_groups else None,
            "strict_best_of_four": fmean(map(max, strict_groups)) if strict_groups else None,
            "any_full_strict_in_four": sum(max(group) == 1 for group in strict_groups),
            "no_positive_strict_in_four": sum(max(group) == 0 for group in strict_groups),
            "audit_status": dict(Counter(r["audit"]["status"] for r in rows)),
            "replay": [
                {k: r[k] for k in ("task", "replay_n", "replay_abs_max", "replay_abs_mean")} for r in replay
            ],
        }
    metrics = {}
    for split in ("first", "repeat", "complete", "length_matched"):
        for segment in ("search", "thinking", "answer", "total"):
            for mode in ("sum", "mean"):
                for target in ("raw", "strict"):
                    cells = []
                    for (repo, task), (multi, rows) in tasks.items():
                        group = rows[4:] if split == "repeat" else rows[:4]
                        if split == "complete":
                            group = [r for r in group if not r["empty"] and not r["truncated"]]
                        rank = concordance(group, segment, mode, target, split == "length_matched")
                        if rank:
                            cells.append(((repo, multi), rank))
                    block = {}
                    for repo in (*REPOS, "pooled"):
                        selected = cells if repo == "pooled" else [p for p in cells if p[0][0] == repo]
                        block[repo] = {**describe(selected), **intervals(selected)}
                    metrics[f"{split}/{segment}/{mode}/{target}"] = block
    passes = []
    checks = {}
    for segment in ("search", "answer"):
        raw, strict, repeat = (
            metrics[f"{split}/{segment}/sum/{target}"]
            for split, target in [("first", "raw"), ("first", "strict"), ("repeat", "raw")]
        )
        check = {
            "raw_both": all(raw[r].get("concordance", 0) > 0.5 for r in REPOS),
            "strict_both": all(strict[r].get("concordance", 0) > 0.5 for r in REPOS),
            "repeat_both": all(repeat[r].get("concordance", 0) > 0.5 for r in REPOS),
            "beyond_length": raw["pooled"].get("advantage_ci", [-1])[0] > 0,
        }
        checks[segment] = check
        if all(check.values()):
            passes.append(segment)
    correlations = {}
    for segment in ("search", "thinking", "answer", "total"):
        for target in ("raw", "strict"):
            by_repo = {}
            for repo in REPOS:
                estimates = []
                for (name, task), (_, rows) in tasks.items():
                    if name == repo:
                        estimates.append(
                            {
                                "task": task,
                                "first": correlation(rows[:4], segment, target),
                                "repeat": correlation(rows[4:], segment, target),
                            }
                        )
                both = [r for r in estimates if r["first"] is not None and r["repeat"] is not None]
                by_repo[repo] = {
                    "estimates": estimates,
                    "estimable_twice": len(both),
                    "same_sign": sum(r["first"] * r["repeat"] > 0 for r in both),
                }
            correlations[f"{segment}/{target}"] = by_repo
    return {
        "inventory": inventory,
        "gate": checks,
        "qualifying_segments": passes,
        "metrics": metrics,
        "within_question_pearson": correlations,
    }


if __name__ == "__main__":
    results = analyze()
    write_json(OUT / "analysis" / "summary.json", results)
    print(json.dumps({k: results[k] for k in ("inventory", "gate", "qualifying_segments")}, indent=2))
