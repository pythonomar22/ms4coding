"""Separate within-question draw variability from uncertainty across source families."""

import itertools
from collections import Counter

import numpy as np

from ..run import write_json
from . import agreement, budget_bounds
from . import checkpoint_effort as ck
from . import checkpoint_replication as repeat
from .explanation_pool import read

PAIRS = np.array(list(itertools.combinations(range(4), 2)))
R = 5000


def weights(groups, pop):
    c = Counter(groups)
    return (
        np.array([1 / (len(c) * c[k]) for k in groups])
        if pop == "primary"
        else np.full(len(groups), 1 / len(groups))
    )


def cells(n, pop):
    data = {}
    defs = None
    for g in repeat.GROUPS:
        oldroot, old = ck.design(n, pop, g)
        oldroot = ck.archived(n, pop, g) or oldroot
        newroot, new = repeat.design(n, pop, g)
        if old[0].keys() != new[0].keys():
            raise ValueError("Changed questions")
        qs = sorted(old[0])
        families = [old[0][k]["definition"] for k in qs]
        if defs is not None and defs != families:
            raise ValueError("Changed family order")
        defs = families
        byarm = {}
        for rd, path in enumerate([oldroot, newroot]):
            grid = read(path / "grid.json")
            if grid["columns"][4:6] != ["credit", "cost"]:
                raise ValueError("Unexpected archived metrics")
            for a, k, b, i, credit, cost, *_ in grid["rows"]:
                if (
                    a not in old[1]
                    or k not in old[0]
                    or i not in (0, 1)
                    or b not in (0, 5)
                ):
                    raise ValueError("Off-grid record")
                key = (k, b, rd * 2 + i)
                vals = byarm.setdefault(a, {})
                if key in vals:
                    raise ValueError("Repeated draw")
                vals[key] = [cost, 100 * credit]
        for a, vals in byarm.items():
            data[a] = np.array(
                [[[vals[k, b, i] for i in range(4)] for b in (0, 5)] for k in qs]
            )
    return defs, data


def split_draws(n, pop):
    groups, data = cells(n, pop)
    w = weights(groups, pop)
    rng = np.random.default_rng(agreement.seed("fixed-question-repeatability", n, pop))
    chosen = PAIRS[rng.integers(6, size=(R, len(w)))]
    mask = np.zeros((R, len(w), 4))
    np.put_along_axis(mask, chosen, 0.5, axis=2)
    effects = {}
    endpoints = {}
    omitted = {}
    for a, x in data.items():
        total = np.einsum("n,nbm->bm", w, x.mean(axis=2))
        first = np.einsum("rnd,nbdm,n->rbm", mask, x, w, optimize=True)
        second = 2 * total - first
        effects[a] = (budget_bounds.frontier(first), budget_bounds.frontier(second))
        endpoints[a] = float(budget_bounds.frontier(total[None])[0])
        omitted[a] = {}
        for g in sorted(set(groups)):
            idx = [i for i, k in enumerate(groups) if k != g]
            if not idx:
                continue
            sub = weights([groups[i] for i in idx], pop)
            m = np.einsum("n,nbm->bm", sub, x[idx].mean(axis=2))
            omitted[a][g] = float(budget_bounds.frontier(m[None])[0])
    verified = read(repeat.OUT / f"{n}-{pop}" / "result.json")["conditions"]
    for a, x in endpoints.items():
        if abs(x - verified[a + "_pooled"]["E2"]) > 1e-8:
            raise ValueError("Draw-level reconstruction differs from pooled result")
    return effects, endpoints, omitted


def assess(split):
    out = {}
    for a, (left, right) in split.items():
        delta = left - right
        out[a] = {
            "central_95": np.quantile(delta, [0.025, 0.975]).tolist(),
            "fraction_abs_at_least_3": float(np.mean(np.abs(delta) >= 3)),
            "median_absolute": float(np.median(np.abs(delta))),
        }
        if a in repeat.TREATMENTS:
            x = left - split["base"][0]
            y = right - split["base"][1]
            out[a]["fraction_effect_sign_changes"] = float(
                np.mean(np.sign(x) != np.sign(y))
            )
    return out


def main():
    for pop in ck.COHORTS:
        all_vals = {n: split_draws(n, pop) for n in agreement.REPOS}
        joint = {
            a: tuple(
                np.mean([v[0][a][i] for v in all_vals.values()], axis=0) for i in (0, 1)
            )
            for a in repeat.KEYS
        }
        result = {
            "by_repository": {n: assess(v[0]) for n, v in all_vals.items()},
            "equal_repository": assess(joint),
            "balanced_partitions": R,
        }
        if pop == "primary":
            leave = {}
            for n, (_, _, omit) in all_vals.items():
                other = next(x for x in all_vals if x != n)
                full = all_vals[other][1]
                leave[n] = {
                    g: {
                        a: (omit[a][g] - omit["base"][g] + full[a] - full["base"]) / 2
                        for a in repeat.TREATMENTS
                    }
                    for g in omit["base"]
                }
            result["pooled_effect_omitting_one_family"] = leave
        write_json(repeat.OUT / "analysis" / (pop + "-repeatability.json"), result)
        print(pop, result["equal_repository"], flush=True)


if __name__ == "__main__":
    main()
