"""Bound three-budget expertise on development data without sampling at k20."""

import argparse

import numpy as np

from ..config import EXPERTISE_ANCHOR_TOKENS, ROOT
from ..run import write_json
from . import agreement
from . import checkpoint_effort as ck
from .explanation_pool import read

OUT = ROOT / "runs/train/k20-sensitivity-v1"
COSTS = (3000, 5000, 10000, 20000, 40000, 80000)
ARMS = ("base", "sheet", "closed", "agentic")


def frontier(cells, *, cost=None, score=100.0):
    """Rows are drawn cohorts, columns are budgets, last dimension is cost and percent."""
    if cost is not None:
        extra = np.broadcast_to([cost, score], (len(cells), 1, 2))
        cells = np.concatenate((cells, extra), axis=1)
    order = cells[:, :, 0].argsort(axis=1)
    sorted_rows = np.take_along_axis(cells, order[:, :, None], axis=1)
    tail = np.minimum(1.0, EXPERTISE_ANCHOR_TOKENS / sorted_rows[:, :, 0])
    weights = tail - np.pad(tail[:, 1:], ((0, 0), (0, 1)))
    return (np.maximum.accumulate(sorted_rows[:, :, 1], axis=1) * weights).sum(axis=1)


def original_cells(n, pop):
    data = {}
    groups = None
    for g in ("controls", "closed", "agentic"):
        arrays, ids, _ = ck.validate(n, pop, g, ck.design(n, pop, g))
        if groups is not None and ids != groups:
            raise ValueError("Budget comparison uses different source groups")
        groups = ids
        data.update(arrays)
    original = read(ck.OUT / "analysis" / f"{n}-{pop}.json")["conditions"]
    cells = {}
    for a in ARMS:
        cells[a] = data[a][:, :, [2, 0]].copy()
        cells[a][:, :, 1] *= 100
    return groups, cells, {a: original[a]["E2"] for a in ARMS}


def draws(n, pop, pooled=False):
    if pooled:
        from . import checkpoint_replication as repeat
        from . import inference_repeatability

        groups, raw = inference_repeatability.cells(n, pop)
        data = {a: x.mean(axis=2) for a, x in raw.items()}
        verified = read(repeat.OUT / f"{n}-{pop}" / "result.json")["conditions"]
        endpoints = {a: verified[a + "_pooled"]["E2"] for a in ARMS}
    else:
        groups, data, endpoints = original_cells(n, pop)
    defs = sorted(set(groups))
    rng = np.random.default_rng(agreement.seed("k20-bound-ci", n, pop))
    cluster = rng.multinomial(
        len(defs), np.ones(len(defs)) / len(defs), size=5000
    ) / len(defs)
    weights = np.concatenate((np.full((1, len(defs)), 1 / len(defs)), cluster))
    if pop == "secondary":
        # Practical scenarios carry equal question weight, including repeated definitions.
        weights *= np.array([groups.count(d) for d in defs])
        weights /= weights.sum(axis=1, keepdims=True)
    means = {}
    for arm in ARMS:
        x = data[arm]
        grouped = np.stack(
            [x[[i for i, k in enumerate(groups) if k == d]].mean(axis=0) for d in defs]
        )
        means[arm] = np.einsum("rx,xbm->rbm", weights, grouped)
    if any(abs(frontier(means[a][:1])[0] - endpoints[a]) > 1e-8 for a in ARMS):
        raise ValueError("Starting point no longer reproduces the verified comparison")
    return means


def estimate(repos, cost=None):
    return {
        a: np.mean([frontier(repo[a], cost=cost) for repo in repos], axis=0)
        for a in ARMS
    }


def interval(x):
    return {
        "estimate": float(x[0]),
        "source_95": np.quantile(x[1:], [0.025, 0.975]).tolist(),
    }


def ceiling(repos, arm, target):
    base = float(np.mean([frontier(r[arm][:1])[0] for r in repos]))
    if base >= target - 1e-12:
        return {"unbounded": True, "cost": None}

    def perfect(c):
        return np.mean([frontier(r[arm][:1], cost=c)[0] for r in repos])

    low, hi = float(EXPERTISE_ANCHOR_TOKENS), float(EXPERTISE_ANCHOR_TOKENS * 2)
    while perfect(hi) >= target:
        hi *= 2
    for _ in range(45):
        mid = (low + hi) / 2
        if perfect(mid) >= target:
            low = mid
        else:
            hi = mid
    return {"unbounded": False, "cost": float(low)}


def report(repos):
    original = estimate(repos)
    ref = np.maximum(original["base"], original["sheet"])
    out = {}
    for a in ("closed", "agentic"):
        bounds = {}
        for c in COSTS:
            best = estimate(repos, cost=c)
            bounds[str(c)] = {
                "lower": interval(
                    original[a] - np.maximum(best["base"], best["sheet"])
                ),
                "upper": interval(best[a] - ref),
            }
        out[a] = {
            "two_budget_margin": interval(original[a] - ref),
            "perfect_reversal_cost_ceiling": ceiling(repos, a, ref[0]),
            "bounds": bounds,
        }
    return out


def main(pooled=False):
    folder = OUT / ("four-draw" if pooled else "analysis")
    for pop in ck.COHORTS:
        repos = {n: draws(n, pop, pooled) for n in agreement.REPOS}
        result = {n: report([m]) for n, m in repos.items()}
        result["equal_repository"] = report(list(repos.values()))
        write_json(folder / f"{pop}.json", result)
        for n, r in result.items():
            print(
                pop,
                n,
                {
                    a: (
                        round(v["two_budget_margin"]["estimate"], 2),
                        v["perfect_reversal_cost_ceiling"],
                        round(v["bounds"]["10000"]["upper"]["estimate"], 2),
                    )
                    for a, v in r.items()
                },
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooled", action="store_true")
    main(parser.parse_args().pooled)
