"""Calculate the expertise of an explicit mixture of covered and uncovered source families."""

from collections import defaultdict

import numpy as np

from ..config import ROOT
from . import agreement, applicability_report, budget_bounds
from . import guide_applicability as original
from .explanation_pool import read
from .opening_query import freeze

OUT = ROOT / "runs/train/guide-coverage-sensitivity-v1"
R = 2500
VARIANTS = ("base", "sheet", "always", "guided")
GRID = list(range(101))


def population(n, kind):
    qs, books, _ = original.design(n, kind)
    families = defaultdict(list)
    for k, v in qs.items():
        families[v["family"] if kind == "exact" else v["definition"]].append(k)
    ids = sorted(families)
    subset = {
        a: np.array(
            [f in books[a]["families"] if kind == "exact" else False for f in ids]
        )
        for a in books
    }
    grid, draws = applicability_report.answer_grid(n, kind, qs)
    routes = read(original.OUT / (n + "-" + kind) / "decisions.json")
    # Preserve membership counts for each fixed book in all resamples.
    categories = [
        tuple(a for a, mask in subset.items() if mask[i]) for i in range(len(ids))
    ]
    rng = np.random.default_rng(agreement.seed("coverage-mixture-sources", n, kind))
    w = np.ones((R + 1, len(ids)))
    for cat in sorted(set(categories)):
        indices = [i for i, c in enumerate(categories) if c == cat]
        m = len(indices)
        w[1:, indices] = rng.multinomial(m, np.full(m, 1 / m), size=R)
    arrays = {}
    for a in books:
        for variant in VARIANTS:
            arr = []
            for f in ids:
                cases = []
                for k in families[f]:
                    r = routes[a][k]
                    arm = (
                        (a if r["show"] else "base")
                        if variant == "guided"
                        else a
                        if variant == "always"
                        else variant
                    )
                    router = r["input"] / 6 + r["output"] if variant == "guided" else 0
                    budgets = []
                    for b in (0, 5):
                        grade, cost = np.mean(
                            [grid[arm, k, b, i] for i in range(draws)], axis=0
                        )
                        budgets.append([cost + router, grade])
                    cases.append(budgets)
                arr.append(np.mean(cases, axis=0))
            cells = np.array(arr)
            for label, mask in (
                ("covered", subset[a]),
                ("outside", ~subset[a]),
                ("all", np.ones(len(ids), bool)),
            ):
                if not np.any(mask):
                    continue
                weights = w[:, mask] / w[:, mask].sum(axis=1, keepdims=True)
                arrays[a, variant, label] = np.einsum(
                    "rf,fbm->rbm", weights, cells[mask]
                )
    # The original undecomposed estimator is an independent check on both credits and routing charges.
    existing = read(original.OUT / (n + "-" + kind) / "result.json")["conditions"]
    for v in VARIANTS:
        point = np.mean(
            [budget_bounds.frontier(arrays[a, v, "all"][:1])[0] for a in books]
        )
        if abs(point - existing[v]["E2"]) > 1e-7:
            raise ValueError("Changed matched response surface")
    return arrays, {
        a: {"covered": int(m.sum()), "outside": int((~m).sum())}
        for a, m in subset.items()
    }


def curves(n):
    exact, counts = population(n, "exact")
    broad, outside = population(n, "broad")
    result = {}
    for scene, off, label in (
        ("same_format", exact, "outside"),
        ("explanatory_outside", broad, "all"),
    ):
        rows = []
        for value in GRID:
            p = value / 100
            means = {
                v: np.mean(
                    [
                        budget_bounds.frontier(
                            p * exact[a, v, "covered"] + (1 - p) * off[a, v, label]
                        )
                        for a in ("A", "B")
                    ],
                    axis=0,
                )
                for v in VARIANTS
            }
            rows.append(means)
        result[scene] = rows
    return result, {"exact": counts, "broad": outside}


def estimates(rows):
    programs = {}
    for a in ("always", "guided"):
        curve = []
        for f, v in zip(GRID, rows, strict=True):
            diff = v[a] - np.maximum(v["base"], v["sheet"])
            ci = np.quantile(diff[1:], [0.025, 0.975]).tolist()
            curve.append({"coverage_pct": f, "delta": float(diff[0]), "family_95": ci})

        def threshold(cond, points=curve):
            failing = [x["coverage_pct"] for x in points if not cond(x)]
            after = max(failing, default=-1) + 1
            return after if after <= 100 else None

        programs[a] = {
            "sustained_point_threshold": threshold(lambda x: x["delta"] > 1e-9),
            "sustained_lower_bound_threshold": threshold(
                lambda x: x["family_95"][0] > 1e-9
            ),
            "curve": curve,
        }
    return programs


def main():
    obs = {n: curves(n) for n in agreement.REPOS}
    counts = {n: v[1] for n, v in obs.items()}
    for scene in ("same_format", "explanatory_outside"):
        result = {n: estimates(v[0][scene]) for n, v in obs.items()}
        pooled = [
            {
                a: np.mean([v[0][scene][j][a] for v in obs.values()], axis=0)
                for a in VARIANTS
            }
            for j in GRID
        ]
        result["equal_repository"] = estimates(pooled)
        require = {}
        for policy in ("always", "guided"):
            th = {}
            for k in ("sustained_point_threshold", "sustained_lower_bound_threshold"):
                vals = [result[n][policy][k] for n in agreement.REPOS]
                th[k] = max(vals) if all(v is not None for v in vals) else None
            require[policy] = th
        row = {
            "thresholds_either_repo_must_win": require,
            "observed_families": counts,
            "stratified_source_bootstraps": R,
            "results": result,
        }
        freeze(OUT / "analysis" / (scene + ".json"), row)
        print(
            scene,
            {
                a: (
                    v["sustained_point_threshold"],
                    v["sustained_lower_bound_threshold"],
                )
                for a, v in result["equal_repository"].items()
            },
            "both",
            require,
            flush=True,
        )


if __name__ == "__main__":
    main()
