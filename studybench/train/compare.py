"""Complete-grid, task-paired comparisons of held-out practice checkpoints or supplied reads.
Example: python -m studybench.train.compare commerce audit-base audit-sheet audit-closed
For the read intervention specify --budgets 5 --samples 2 to select the common design.
"""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from ..expertise import expertise
from ..run import write_json
from . import data
from .validate import BASE, key


def load_grid(label, name):
    path = BASE / label / name
    cfg = json.loads((path / "config.json").read_text())
    cfg.setdefault("render_order", "legacy")
    cfg.setdefault("seed", None)
    if cfg.get("schema") != 2:
        raise ValueError(f"{label}: full-answer evaluation required")
    rows = list(map(json.loads, (path / "episodes.jsonl").read_text().splitlines()))
    expected = {(t, b, k) for t in cfg["tasks"] for b in cfg["budgets"] for k in range(cfg["samples"])}
    if len(rows) != len(expected) or {key(r) for r in rows} != expected:
        raise ValueError(f"{label} is incomplete or has duplicate episodes")
    return cfg, rows


def task_array(rows, tasks, budgets, metrics):
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["budget"]), []).append(r)
    return np.array([[[statistics.fmean(r[m] for r in by[t, b]) for m in metrics]
                      for b in budgets] for t in tasks])


def scores(means, metrics):
    # Each row has one mean per budget. Recompute the envelope in every bootstrap draw.
    out = {}
    for m in ("passed", "verified", "verified_unflagged"):
        if m not in metrics:
            continue
        i = metrics.index(m)
        for axis, prefix in (("cost", ""), ("output_tokens", "output_only_")):
            j = metrics.index(axis)
            out[prefix + m] = np.array([expertise([(b[j], b[i] * 100) for b in draw]) for draw in means])
    return out


def comparison(name, labels, budgets=None, samples=None, audited=False, *, extra_slices=None, task_subset=None):
    configs, data_rows = zip(*(load_grid(tag, name) for tag in labels))
    if task_subset is not None:
        ids = set(task_subset)
        if not ids or len(ids) != len(task_subset) or any(not ids <= set(c["tasks"]) for c in configs):
            raise ValueError("Requested task subset must be unique and present in every complete grid")
        configs = tuple({**c, "tasks": [k for k in c["tasks"] if k in ids]} for c in configs)
    ref = configs[0]
    budgets = sorted(ref["budgets"] if budgets is None else budgets)
    samples = ref["samples"] if samples is None else samples
    if not budgets or len(set(budgets)) != len(budgets) or samples < 1:
        raise ValueError("Expected unique budgets and at least one sample")
    for c in configs:
        if any(c[k] != ref[k] for k in ("tasks", "split", "commit", "pool_sha256", "window", "max_tokens",
                                        "base_model", "render_order", "seed")):
            raise ValueError("Different populations or inference settings")
        if not set(budgets) <= set(c["budgets"]) or samples > c["samples"]:
            raise ValueError("Requested grid is not shared by every condition")
    metrics = ["cost", "output_tokens", "passed", "seen_main", "seen_share", "all_defs_seen", "tool_calls",
               "stopped_early", "empty", "truncated"]
    if audited:
        metrics.extend(("verified", "verified_unflagged"))
    selected = []
    audit_counts = {}
    for label, rows in zip(labels, data_rows):
        subset = [r for r in rows if r["budget"] in budgets and r["sample"] < samples
                  and (task_subset is None or r["task"] in ids)]
        for r in subset:
            r["all_defs_seen"] = bool(r["seen"]) and all(r["seen"])
            r["stopped_early"] = bool(r["tool_calls"] < r["budget"] and not r["failed"] and not r["truncated"]
                                      and r["answer"].strip())
            r["empty"] = not r["truncated"] and not r["answer"].strip()
        if audited:
            from .dependence import VERSION, digest
            path = BASE / label / name / f"dependence-v{VERSION}.jsonl"
            audited_rows = list(map(json.loads, path.read_text().splitlines()))
            audit = {key(r): r for r in audited_rows}
            if len(audited_rows) != len(audit) or audit.keys() != {key(r) for r in rows}:
                raise ValueError(f"Incomplete or duplicate dependence grid for {label}")
            counts = Counter()
            for r in subset:
                a = audit[key(r)]
                if a["answer_sha256"] != digest(r["answer"]) or a["pool_sha256"] != ref["pool_sha256"]:
                    raise ValueError("Stale dependence audit")
                r["verified"] = a["verified_credit"] or 0
                r["verified_unflagged"] = r["verified"] if not a["flags"] else 0
                counts[a["status"]] += 1
                counts["rule_flagged"] += bool(a["flags"])
            audit_counts[label] = dict(counts)
        selected.append(subset)
    task_defs = {t.id: t.defs[0]["id"] for t in data.tasks(name)}
    multi = {r["task"] for r in selected[0] if r["multi_file"]}
    result = {"codebase": name, "budgets": budgets, "samples": samples, "render_order": ref["render_order"],
              "seed": ref["seed"], "audit_counts": audit_counts, "slices": {}}
    slices = {"all": set(ref["tasks"]), "multi_file": multi}
    for label, ids in (extra_slices or {}).items():
        if label in slices or not set(ids) <= slices["all"]:
            raise ValueError(f"Invalid comparison slice {label}")
        slices[label] = set(ids)
    for sl, ids in slices.items():
        tasks = sorted(ids)
        if not tasks:
            continue
        arrays = [task_array(rows, tasks, budgets, metrics) for rows in selected]
        avg = [a.mean(axis=0) for a in arrays]
        table = {label: {str(b): dict(zip(metrics, v.tolist())) for b, v in zip(budgets, row)}
                 for label, row in zip(labels, avg)}
        estimates = [scores(a[None], metrics) for a in avg]
        item = {"tasks": len(tasks), "means": table, "expertise": {tag: {m: s.item() for m, s in est.items()}
                for tag, est in zip(labels, estimates)}, "paired_differences": {}}
        # Resample task clusters. A second interval resamples primary definitions, retaining all
        # their tasks (and both budgets and every condition) together.
        groups = {}
        for i, t in enumerate(tasks):
            groups.setdefault(task_defs[t], []).append(i)
        for grouping, blocks in (("task", [[i] for i in range(len(tasks))]), ("definition", list(groups.values()))):
            rng = np.random.default_rng(704)
            # Multiplicities allow differently sized clusters without padding or changing task weights.
            draws = rng.multinomial(len(blocks), np.full(len(blocks), 1/len(blocks)), size=5000)
            weights = np.empty((len(draws), len(tasks)))
            for i, block in enumerate(blocks):
                weights[:, block] = draws[:, i:i+1]
            weights /= weights.sum(axis=1, keepdims=True)
            bsmeans = [np.einsum("rt,tbm->rbm", weights, a) for a in arrays]
            bs = [scores(a, metrics) for a in bsmeans]
            for j in range(1, len(labels)):
                label = labels[j] + " minus " + labels[0]
                dest = item["paired_differences"].setdefault(label, {})
                for m in estimates[0]:
                    delta = (estimates[j][m] - estimates[0][m]).item()
                    dest.setdefault("expertise_" + m, {"delta": delta})[grouping + "_95"] = np.quantile(
                        bs[j][m] - bs[0][m], [.025, .975]).tolist()
                for bi,b in enumerate(budgets):
                    for mi,m in enumerate(metrics):
                        delta = float(avg[j][bi,mi] - avg[0][bi,mi])
                        dest.setdefault(f"k{b}_{m}", {"delta": delta})[grouping+"_95"] = np.quantile(
                            bsmeans[j][:,bi,mi] - bsmeans[0][:,bi,mi], [.025,.975]).tolist()
        result["slices"][sl] = item
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("codebase")
    p.add_argument("labels", nargs="+")
    p.add_argument("--budgets", type=lambda s: list(map(int, s.split(","))))
    p.add_argument("--samples", type=int)
    p.add_argument("--audited", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = comparison(a.codebase, a.labels, a.budgets, a.samples, a.audited)
    if a.out:
        write_json(a.out, result)
    print(json.dumps(result, indent=1))
