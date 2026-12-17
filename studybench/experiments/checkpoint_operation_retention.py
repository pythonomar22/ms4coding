"""Score fresh outcomes on workflows the original student practiced under known weights."""

import argparse
import asyncio
import json
from collections import defaultdict
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import ROOT
from ..run import write_json
from . import (
    agreement,
    checkpoint_effort,
    curriculum_eval,
    predict_correct_eval,
    rule_transfer,
)
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/checkpoint-operation-retention-v1"
ADAPTERS = ("closed", "closed_swap", "agentic", "agentic_swap")
CONTROLS = ("base", "sheet", "assigned")
PAIRS = [(a, b) for a in ("closed", "agentic") for b in (*CONTROLS, a + "_swap")]


@cache
def design(n, arm):
    q, _, config = curriculum_eval.design(n)
    repo, family = checkpoint_effort.treatment(n, arm)
    weights = checkpoint_effort.ck.design(repo, family)[2]
    cfg = {
        **{
            k: config[k]
            for k in (
                "model",
                "seed",
                "samples",
                "budgets",
                "temperature",
                "window",
                "final_effort",
                "questions",
            )
        },
        **{k: weights[k] for k in ("sampler_checkpoint", "training_run", "updates")},
        "trained_on": repo,
        "tool_effort": 900,
    }
    root = OUT / n / arm
    freeze(root / "config.json", cfg)
    return root, (q, {arm: None}, cfg)


def exposure(n, q):
    exposures = {k: {} for k in q}
    for arm in ("closed", "agentic"):
        _, (_, _, cfg) = design(n, arm)
        log = ROOT / "runs/train" / cfg["training_run"] / n / "rollouts.jsonl"
        groups = defaultdict(list)
        for r in map(json.loads, log.read_text().splitlines()):
            if r["label"] == "train" and r["task"] in q:
                if not 1 <= r["step"] <= cfg["updates"]:
                    raise ValueError("Rollout outside saved checkpoint")
                groups[r["task"]].append(r)
        for k in q:
            rows = groups[k]
            exposures[k][arm] = {
                "training_draws": len(rows),
                "steps": sorted({r["step"] for r in rows}),
                "ran": sum(bool(r["ran"]) for r in rows),
                "truncated": sum(bool(r["truncated"]) for r in rows),
                "mean_case_credit": float(np.mean([r["passed"] for r in rows]))
                if rows
                else None,
            }
    freeze(OUT / n / "exposure.json", exposures)
    return exposures


def grid(root, q, arms, cfg):
    keys = {
        (a, k, b, i)
        for a in arms
        for k in q
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    rows = ledger(root / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if rows.keys() != keys or any(
        r.get("sampler_checkpoint") != cfg.get("sampler_checkpoint")
        for r in rows.values()
    ):
        raise ValueError(f"Incomplete trial provenance in {root}")
    return rows


def measure(n):
    q, original, cfg = curriculum_eval.design(n)
    archive = curriculum_eval.study.OUT / n / "assessment"
    reference = grid(archive, q, original, cfg)
    rows = {k: r for k, r in reference.items() if k[0] in CONTROLS}
    ex = exposure(n, q)
    for a in ADAPTERS:
        folder, (_, arms, acfg) = design(n, a)
        rows.update(grid(folder, q, arms, acfg))
    arms = (*CONTROLS, *ADAPTERS)
    pts, inv, _ = predict_correct_eval.exact_results(
        n,
        (q, arms, cfg),
        None,
        agreement.seed("independent-curriculum-files", n),
        rows=rows,
    )
    by_task = {}
    for k, v in q.items():
        by_task[k] = {
            "file": v["file"],
            "training": ex[k],
            "observed": {
                a: {
                    b: {
                        "credit": float(
                            100
                            * np.mean(
                                [
                                    rows[a, k, b, i]["credit"]
                                    for i in range(cfg["samples"])
                                ]
                            )
                        ),
                        "cost": float(
                            np.mean(
                                [
                                    rows[a, k, b, i]["cost"]
                                    for i in range(cfg["samples"])
                                ]
                            )
                        ),
                    }
                    for b in cfg["budgets"]
                }
                for a in arms
            },
        }
    write_json(
        OUT / n / "result.json",
        {
            **predict_correct_eval.summarize(pts, PAIRS),
            "tasks": by_task,
            "inventory": inv,
        },
    )
    return pts


async def main(only):
    experiments = {(n, a): design(n, a) for n in agreement.REPOS for a in ADAPTERS}
    for n in agreement.REPOS:
        exposure(n, experiments[n, "closed"][1][0])
    if not only:
        load_dotenv(ROOT / ".env")
        service = tinker.ServiceClient()
        paths = sorted({v[1][2]["sampler_checkpoint"] for v in experiments.values()})
        clients = dict(
            zip(
                paths,
                await run_all(
                    [service.create_sampling_client(model_path=p) for p in paths]
                ),
                strict=True,
            )
        )
        await run_all(
            [
                rule_transfer.run(
                    n, clients[x[2]["sampler_checkpoint"]], folder=folder, experiment=x
                )
                for (n, _), (folder, x) in experiments.items()
            ]
        )
    per = {n: measure(n) for n in agreement.REPOS}
    pooled = {
        a: np.mean([v[a] for v in per.values()], axis=0) for a in (*CONTROLS, *ADAPTERS)
    }
    result = predict_correct_eval.summarize(pooled, PAIRS)
    c = result["comparisons"]
    direct = c["closed minus base"]["direct_credit"]
    checks = {
        "five_points_at_direct": direct["estimate"] >= 5,
        "positive_lower_over_base_and_swapped": all(
            c["closed minus " + b]["direct_credit"]["source_95"][0] > 0
            for b in ("base", "closed_swap")
        ),
        "positive_or_tied_direct_each": all(
            v["closed"][0, 1] >= v["base"][0, 1] for v in per.values()
        ),
        "within_five_k5_each": all(
            v["closed"][0, 3] >= v["base"][0, 3] - 5 for v in per.values()
        ),
    }
    write_json(
        OUT / "analysis/decision.json",
        {**result, "checks": checks, "retention_signal": all(checks.values())},
    )
    print("Trained-operation retention", direct, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
