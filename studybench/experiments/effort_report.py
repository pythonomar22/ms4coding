"""Verify matched adapter updates and compare full-final-turn recipes on the frozen application challenge."""

import argparse
import json
from statistics import fmean

from ..agent import _view
from ..config import ROOT
from ..run import write_json
from . import effort_train, worked_pool, worked_report
from ..train import compare, data, evidence
from . import effort_pool as pool
from .agreement import REPOS, load_trace, trace_path
from .opening_query import freeze
from ..train.validate import BASE


def exposure(name):
    candidate = pool.OUT / name
    selected = json.loads((candidate / "summary.json").read_text())["selected"]
    _, source, tasks = pool.sources(name)
    group = set(json.loads((candidate / "evaluation-tasks.json").read_text()))
    shown = []
    for r in selected:
        if r["budget"] == 5:
            k = r["task"]
            ep = load_trace(trace_path(worked_pool.source_dir(name, source["tasks"][k]), tasks[k], 0))
            assert not ep.calls[-1].tools
            shown.extend(evidence.spans(_view(ep.messages[:-1], ep.calls[-1].elided)))
    touched = sorted(
        t.id
        for t in data.grouped_split(data.tasks(name))[1]
        if t.id in group
        and any(
            path == d["path"] and lo <= d["end"] and hi >= d["start"]
            for d in t.defs
            for path, lo, hi in shown
        )
    )
    result = {"population": len(group), "overlap": touched, "unexposed": sorted(group - set(touched))}
    freeze(candidate / "exposure.json", result)
    return result


def training(name, efforts, run_seed):
    pairs, _ = effort_train.dataset(name)
    records = {}
    invariants = None
    for e in efforts:
        tag = effort_train.label(e, run_seed)
        folder = ROOT / "runs/train" / tag / name
        cfg = json.loads((folder / "config.json").read_text())
        ck = json.loads((folder / "checkpoint.json").read_text())
        steps = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
        if (
            ck["steps"] != len(steps)
            or [k for s in steps for k in s["questions"]] != cfg["order"]
            or cfg["seed"] != run_seed
        ):
            raise ValueError("Incomplete training epoch")
        for s in steps:
            items = [cfg["pairs"][k] for k in s["questions"]]
            if s["active_tokens"] != sum(min(r["lengths"].values()) for r in items):
                raise ValueError("Loss-mask count differs from paired lengths")
            expected = sum(
                len(pairs[k].contexts[0]) - 1 + max(cfg["pairs"][k]["lengths"].values())
                for k in s["questions"]
            )
            if s["forward_tokens"] != expected:
                raise ValueError("Forward count differs from matched sequence lengths")
        metrics = [(s["questions"], s["active_tokens"], s["forward_tokens"]) for s in steps]
        check = cfg["bundle_sha256"], metrics
        if invariants is not None and invariants != check:
            raise ValueError("Arms differ in examples or training compute")
        invariants = check
        records[tag] = {
            "updates": len(steps),
            "views": len(cfg["order"]),
            "active_tokens": sum(s["active_tokens"] for s in steps),
            "forward_tokens": sum(s["forward_tokens"] for s in steps),
            "initial_probe": ck["probe_before"]["nll"],
            "final_probe": ck["probe_after"]["nll"],
        }
    return records


def report(name, efforts, run_seed):
    candidate = pool.OUT / name
    ids = json.loads((candidate / "evaluation-tasks.json").read_text())
    exp = exposure(name)
    tags = [effort_train.label(e, run_seed) for e in efforts]
    out = BASE / "comparisons" / name
    result = {
        "seed": run_seed,
        "population": ids,
        "exposure": exp,
        "training": training(name, efforts, run_seed),
        "slices": {},
    }
    for first in worked_report.BASELINES + ([tags[1]] if len(tags) > 1 else []):
        comp = compare.comparison(
            name,
            [first, *[t for t in tags if t != first]],
            [0, 5],
            2,
            True,
            extra_slices={"unexposed": exp["unexposed"]},
            task_subset=ids,
        )
        for label, item in comp["slices"].items():
            sect = result["slices"].setdefault(
                label, {"tasks": item["tasks"], "conditions": {}, "differences": {}}
            )
            for tag, sc in item["expertise"].items():
                sect["conditions"][tag] = {
                    "E2": sc["passed"],
                    "strict_E2": sc["verified_unflagged"],
                    "budgets": item["means"][tag],
                }
            for contrast, values in item["paired_differences"].items():
                sect["differences"][contrast] = {k: values[k] for k in worked_report.ENDPOINTS}
    vals = result["slices"]["all"]["conditions"]
    result["above_both"] = {
        e: vals[t]["E2"] > max(vals[b]["E2"] for b in worked_report.BASELINES)
        for e, t in zip(efforts, tags, strict=True)
    }
    write_json(out / f"final-effort-s{run_seed}-result.json", result)
    worked_report.snapshot(
        name, worked_report.BASELINES + tags, out / f"final-effort-s{run_seed}-grid.json", set(ids)
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--efforts", type=int, nargs="+", choices=pool.EFFORTS, default=list(pool.EFFORTS))
    p.add_argument("--exposure-only", action="store_true")
    a = p.parse_args()
    if len(set(a.efforts)) != len(a.efforts):
        p.error("Duplicate effort")
    if a.exposure_only:
        for n in REPOS:
            s = exposure(n)
            print(n, "unexposed", len(s["unexposed"]), "of", s["population"])
    else:
        results = [report(n, a.efforts, a.seed) for n in REPOS]
        choices = [e for e in a.efforts if all(r["above_both"][e] for r in results)]
        best = max(
            choices,
            key=lambda e: fmean(
                r["slices"]["all"]["conditions"][effort_train.label(e, a.seed)]["E2"] for r in results
            ),
            default=None,
        )
        decision = {"qualifying": choices, "winner_for_replication": best}
        write_json(pool.OUT / "analysis" / f"checkpoint-s{a.seed}.json", decision)
        print(decision)
