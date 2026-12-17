"""Attribute measured E2 differences to the two budgets' accuracy and cost coordinates."""

import itertools

import numpy as np

from ..config import ROOT
from ..run import write_json
from . import (
    agreement,
    budget_bounds,
    corpus_passages,
    dspy_workflows,
    oracle_locations,
)
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read

OUT = ROOT / "runs/train/expertise-components-v1/analysis"
NAMES = ("direct_cost", "direct_credit", "k5_cost", "k5_credit")


def decompose(base, studied):
    if base.shape != studied.shape or base.shape[1:] != (2, 2):
        raise ValueError(
            "Expected aligned cost and percent measurements at two budgets"
        )
    values = {}
    for mask in range(16):
        choose = np.array([bool(mask & (1 << i)) for i in range(4)]).reshape(2, 2)
        values[mask] = budget_bounds.frontier(np.where(choose, studied, base))
    effect = {k: np.zeros(len(base)) for k in NAMES}
    for order in itertools.permutations(range(4)):
        mask = 0
        for i in order:
            nxt = mask | 1 << i
            effect[NAMES[i]] += (values[nxt] - values[mask]) / 24
            mask = nxt
    effect["total"] = values[15] - values[0]
    if not np.allclose(sum(effect[k] for k in NAMES), effect["total"], atol=1e-10):
        raise ValueError("Components do not reconcile")
    return effect


def source_cells(n, p):
    root, exp = (
        (dspy_workflows.OUT, dspy_workflows.design())
        if n == "dspy"
        else corpus_passages.design(n, p)
    )
    arrays, groups, _ = ev.data_for_report(n, folder=root, design=exp)
    pts, uncertainty = oracle_locations.distribute(
        {a: arrays[a] for a in ("base", "retrieved")},
        groups,
        n,
        "primary" if p == "documented" else p,
    )
    verified = read(root / "result.json")["conditions"]
    cells = {}
    for arm, pt in pts.items():
        raw = np.vstack((pt, uncertainty["definition"][arm]))
        cells[arm] = np.stack(
            [
                np.column_stack(
                    (
                        raw[:, stats.ENDPOINTS.index(f"k{b}_cost")],
                        100 * raw[:, stats.ENDPOINTS.index(f"k{b}_passed")],
                    )
                )
                for b in (0, 5)
            ],
            axis=1,
        )
        es = budget_bounds.frontier(cells[arm])
        if abs(es[0] - verified[arm]["E2"]) > 1e-8 or not np.allclose(
            es, raw[:, 0], atol=1e-8
        ):
            raise ValueError(
                "Reconstructed source scores differ from the original report"
            )
    return cells


def profile(x):
    costs, scores = x[0, :, 0], x[0, :, 1]
    return {
        "cells": x[0].tolist(),
        "direct_dominated_by_k5": bool(costs[1] <= costs[0] and scores[1] >= scores[0]),
        "k5_dominated_by_direct": bool(costs[0] <= costs[1] and scores[0] >= scores[1]),
    }


def main():
    raw, individual = {}, {}
    for pop, repos in (
        ("primary", agreement.REPOS),
        ("secondary", agreement.REPOS),
        ("documented", ["dspy"]),
    ):
        for n in repos:
            groups = [source_cells(n, pop)]
            if n != "dspy":
                old = budget_bounds.draws(n, pop, pooled=True)
                groups.append({a: old[a] for a in ("base", "closed", "agentic")})
            for data in groups:
                for a, cells in data.items():
                    if a == "base":
                        continue
                    res = decompose(data["base"], cells)
                    raw.setdefault((pop, a), []).append(res)
                    individual[f"{n}-{pop}-{a}"] = {
                        "effects": {
                            k: budget_bounds.interval(v) for k, v in res.items()
                        },
                        "base": profile(data["base"]),
                        "studied": profile(cells),
                    }
    pooled = {
        p + "-" + a: {
            k: budget_bounds.interval(np.mean([r[k] for r in rs], axis=0))
            for k in rs[0]
        }
        for (p, a), rs in raw.items()
    }
    write_json(OUT / "result.json", {"pooled": pooled, "individual": individual})
    for name, row in pooled.items():
        print(name, {k: round(v["estimate"], 2) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
