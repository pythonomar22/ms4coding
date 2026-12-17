"""Evaluate whether checkpoint choices replicate on independent answers to the same question."""

import numpy as np

from ..config import ROOT
from ..run import write_json
from . import agreement, budget_bounds, checkpoint_replication, inference_repeatability
from .explanation_pool import read

OUT = ROOT / "runs/train/checkpoint-complementarity-v1"
CANDIDATES = ("base", "closed", "agentic")
METRICS = ("E2", "direct_credit", "direct_cost", "k5_credit", "k5_cost")


def resample_weights(groups, population, seed):
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    sampled = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), 5000)
    weights = np.vstack((np.ones(len(labels)), sampled))[:, inverse]
    if population == "primary":
        weights = weights / counts[inverse]
    return weights / weights.sum(axis=1, keepdims=True)


def weighted(cells, weights):
    return np.einsum("rq,qbm->rbm", weights, cells)


def nominate(half, weights):
    base = weighted(half["base"], weights)
    original = budget_bounds.frontier(base)
    question_best = np.broadcast_to(original[:, None], weights.shape).copy()
    global_best = original.copy()
    question = np.zeros(weights.shape, dtype=np.uint8)
    global_choice = np.zeros(len(weights), dtype=np.uint8)
    for i, arm in enumerate(CANDIDATES[1:], start=1):
        shift = half[arm] - half["base"]
        replaced = base[:, None] + weights[:, :, None, None] * shift
        question_score = budget_bounds.frontier(replaced.reshape(-1, 2, 2)).reshape(
            weights.shape
        )
        take = question_score > question_best + 1e-9
        question[take] = i
        question_best[take] = question_score[take]
        global_score = budget_bounds.frontier(weighted(half[arm], weights))
        take = global_score > global_best + 1e-9
        global_choice[take] = i
        global_best[take] = global_score[take]
    return question, global_choice


def apply(half, weights, selected):
    return sum(
        weighted(half[arm], weights * (selected == i))
        for i, arm in enumerate(CANDIDATES)
    )


def repository(n, pop):
    groups, raw = inference_repeatability.cells(n, pop)
    weights = resample_weights(groups, pop, agreement.seed("complementarity", n, pop))
    halves = [
        {arm: x[:, :, pair].mean(axis=2) for arm, x in raw.items()}
        for pair in (slice(0, 2), slice(2, 4))
    ]
    choices = [nominate(h, weights) for h in halves]
    cells = {a: weighted(x.mean(axis=2), weights) for a, x in raw.items()}
    fixed = read(checkpoint_replication.OUT / f"{n}-{pop}" / "result.json")[
        "conditions"
    ]
    for a, v in cells.items():
        if abs(budget_bounds.frontier(v[:1])[0] - fixed[a + "_pooled"]["E2"]) > 1e-8:
            raise ValueError(f"{n} {pop}: four-draw baseline changed for {a}")
    cells["question_crossfit"] = np.mean(
        [apply(halves[1 - i], weights, choices[i][0]) for i in range(2)], axis=0
    )
    cells["global_crossfit"] = np.mean(
        [apply(halves[1 - i], weights, choices[i][1][:, None]) for i in range(2)],
        axis=0,
    )
    cells["question_same_draw"] = np.mean(
        [apply(halves[i], weights, choices[i][0]) for i in range(2)], axis=0
    )
    estimates = {
        a: np.column_stack(
            (budget_bounds.frontier(v), v[:, 0, 1], v[:, 0, 0], v[:, 1, 1], v[:, 1, 0])
        )
        for a, v in cells.items()
    }
    first, second = (c[0][0] for c in choices)
    selection = {
        "questions": len(groups),
        "source_families": len(set(groups)),
        "agreement": float(np.sum(weights[0] * (first == second))),
        "nomination_shares": [
            {a: float(weights[0, indices == i].sum()) for i, a in enumerate(CANDIDATES)}
            for indices in (first, second)
        ],
        "global_choices": [CANDIDATES[c[1][0]] for c in choices],
    }
    return estimates, selection


def summarize(estimates):
    return {
        "conditions": {
            a: dict(zip(METRICS, map(float, v[0]), strict=True))
            for a, v in estimates.items()
        },
        "comparisons": {
            a + " minus " + b: {
                m: budget_bounds.interval(estimates[a][:, i] - estimates[b][:, i])
                for i, m in enumerate(METRICS)
            }
            for a in ("question_crossfit", "global_crossfit", "question_same_draw")
            for b in ("base", "sheet")
        },
    }


def main():
    pooled = {}
    for pop in ("primary", "secondary"):
        repos = {n: repository(n, pop) for n in agreement.REPOS}
        pooled[pop] = summarize(
            {
                a: np.mean([v[a] for v, _ in repos.values()], axis=0)
                for a in repos[agreement.REPOS[0]][0]
            }
        )
        write_json(
            OUT / f"{pop}.json",
            {
                "by_repository": {
                    n: {**summarize(v), "selection": sel}
                    for n, (v, sel) in repos.items()
                },
                "equal_repository": pooled[pop],
            },
        )

    def margin(pop, b):
        return pooled[pop]["comparisons"]["question_crossfit minus " + b]["E2"]

    checks = {
        "three_point_primary_gain": margin("primary", "base")["estimate"] >= 3,
        "positive_primary_lower_bounds": all(
            margin("primary", b)["source_95"][0] > 0 for b in ("base", "sheet")
        ),
        "practical_nonnegative": margin("secondary", "base")["estimate"] >= 0,
    }
    write_json(
        OUT / "decision.json", {"checks": checks, "advance": all(checks.values())}
    )
    for pop in pooled:
        print(pop, margin(pop, "base"))
    print(checks)


if __name__ == "__main__":
    main()
