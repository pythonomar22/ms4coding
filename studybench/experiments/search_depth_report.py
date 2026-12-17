"""Cross-fit a visible stopping decision by source file and report matched search value."""

from collections import Counter

import numpy as np

from ..run import write_json
from . import agreement, agreement_stats, budget_bounds, effort_pool
from . import search_depth as study
from .explanation_pool import read
from .opening_query import ledger

POLICIES = ("continue", "named", "words", "first_read")
METRICS = (
    "E2",
    "strict_direct",
    "direct_cost",
    "strict_k5",
    "k5_cost",
    "raw_k5",
    "stopped_pct",
)


def cell(rows):
    if len(rows) != 3 or {r["draw"] for r in rows} != {0, 1, 2}:
        raise ValueError("Incomplete state")
    return np.mean(
        [
            [
                r["cost"],
                0 if r["truncated"] else 100 * agreement_stats.strict_credit(r),
                0 if r["truncated"] else 100 * r["passed"],
            ]
            for r in rows
        ],
        axis=0,
    )


def endpoint(direct, tool, stopped):
    frontier = np.stack([direct[:, :2], tool[:, :2]], axis=1)
    return np.stack(
        [
            budget_bounds.frontier(frontier),
            direct[:, 1],
            direct[:, 0],
            tool[:, 1],
            tool[:, 0],
            tool[:, 2],
            100 * stopped,
        ],
        axis=1,
    )


def weighted(values, mass):
    return np.einsum("rn,nm->rm", mass, values)


def estimates(cfg, cells):
    items = sorted(cfg["cohort"])
    cohort = [cfg["cohort"][k] for k in items]
    files = sorted({c["file"] for c in cohort})
    index = np.array([files.index(c["file"]) for c in cohort])
    rng = np.random.default_rng(
        agreement.seed("within-search-file-uncertainty", *files)
    )
    masses = np.concatenate(
        (
            np.ones((1, len(files))),
            rng.multinomial(len(files), np.full(len(files), 1 / len(files)), size=5000),
        )
    )
    w = masses[:, index]
    w = w / w.sum(axis=1, keepdims=True)
    direct, native, after, early = [
        np.stack([cells[k][a] for k in items])
        for a in ("direct", "native", "continue", "early")
    ]
    use = {
        "continue": np.zeros(len(items), bool),
        "first_read": np.array([c["decision"] for c in cohort]),
    }
    for a in ("named", "words", "all_seen"):
        use[a] = np.array([c.get(a, False) for c in cohort], bool)
    arms = {a: np.where(m[:, None], early, after) for a, m in use.items()}
    dir_mean = weighted(direct, w)
    points = {
        a: endpoint(dir_mean, weighted(x, w), w @ use[a]) for a, x in arms.items()
    }
    points["native"] = endpoint(dir_mean, weighted(native, w), np.zeros(len(w)))
    ofile = {}
    cross = np.zeros((len(w), 3))
    stop = np.zeros(len(w))
    for i, f in enumerate(files):
        mask = index == i
        train = w.copy()
        train[:, mask] = 0.0
        norm = train.sum(axis=1, keepdims=True)
        valid = norm[:, 0] > 0
        train = train / np.where(norm > 0, norm, 1)
        # A degenerate resample deterministically keeps searching.
        train[~valid] = np.full(len(items), 1 / len(items))
        d = weighted(direct, train)
        ref = weighted(after, train)
        best = np.zeros(len(w), int)
        best_score = endpoint(d, ref, np.zeros(len(w)))[:, 0]
        for j, p in enumerate(POLICIES[1:], 1):
            m = weighted(arms[p], train)
            score = endpoint(d, m, np.zeros(len(w)))[:, 0]
            better = (
                valid & (m[:, 1] >= ref[:, 1] - 3 - 1e-9) & (score > best_score + 1e-9)
            )
            best_score = np.where(better, score, best_score)
            best = np.where(better, j, best)
        ofile[f] = POLICIES[best[0]]
        for j, p in enumerate(POLICIES):
            selected = best == j
            held = w[selected][:, mask]
            cross[selected] += held @ arms[p][mask]
            stop[selected] += held @ use[p][mask]
    points["cross_fitted"] = endpoint(dir_mean, cross, stop)
    return points, ofile


def describe(points):
    return {
        a: dict(zip(METRICS, map(float, v[0]), strict=True)) for a, v in points.items()
    }


def compare(points):
    return {
        a: {
            m: {
                "delta": float(x[0, i] - points["continue"][0, i]),
                "file_95": np.quantile(
                    x[1:, i] - points["continue"][1:, i], [0.025, 0.975]
                ).tolist(),
            }
            for i, m in enumerate(METRICS)
        }
        for a, x in points.items()
        if a != "continue"
    }


def repository(n):
    root = study.OUT / n
    cfg = read(root / "config.json")
    orig = read(effort_pool.OUT / n / "config.json")
    old_keys = {
        (k, b, e, i)
        for k in orig["tasks"]
        for b in (0, 5)
        for e in orig["efforts"]
        for i in range(3)
    }
    olds = ledger(
        effort_pool.OUT / n / "scores.jsonl",
        ["task", "budget", "effort", "draw"],
        old_keys,
    )
    keys = {(k, b, 900, i) for k in cfg["tasks"] for b in (1, 5) for i in range(3)}
    new = ledger(root / "scores.jsonl", ["task", "budget", "effort", "draw"], keys)
    if set(new) != keys or olds.keys() != old_keys:
        raise ValueError("Incomplete recorded grid")
    cells = {}
    for k, rec in cfg["cohort"].items():
        parts = {
            a: [olds[k, b, 900, i] for i in range(3)]
            for a, b in (("direct", 0), ("native", 5))
        }
        if rec["decision"]:
            parts.update(
                {
                    a: [new[k, b, 900, i] for i in range(3)]
                    for a, b in (("early", 1), ("continue", 5))
                }
            )
            if any(
                r["seed"] != parts["native"][i]["seed"]
                for a in ("early", "continue")
                for i, r in enumerate(parts[a])
            ):
                raise ValueError("Continuation seeds differ")
        else:
            parts["early"] = parts["continue"] = parts["native"]
        cells[k] = {a: cell(v) for a, v in parts.items()}
    points, byfile = estimates(cfg, cells)
    groups = {}
    for label in ("all_seen", "any_seen", "named", "words"):
        for val in (False, True):
            ids = [
                k
                for k, rec in cfg["cohort"].items()
                if rec["decision"] and rec[label] == val
            ]
            if ids:
                deltas = np.mean(
                    [cells[k]["early"] - cells[k]["continue"] for k in ids], axis=0
                )
                groups[f"{label}={val}"] = {
                    "states": len(ids),
                    "early_minus_continue": dict(
                        zip(
                            ("cost", "strict_pp", "raw_pp"),
                            map(float, deltas),
                            strict=True,
                        )
                    ),
                }
    result = {
        "states": len(cells),
        "decision_states": len(cfg["tasks"]),
        "decision_files": len({cfg["cohort"][k]["file"] for k in cfg["tasks"]}),
        "conditions": describe(points),
        "versus_continuing": compare(points),
        "policies_by_held_out_file": byfile,
        "state_diagnostics": groups,
        "new_draws": len(new),
        "capped": sum(r["truncated"] for r in new.values()),
        "empty": sum(r["empty"] for r in new.values()),
        "audit_status": dict(Counter(r["audit"]["status"] for r in new.values())),
    }
    write_json(root / "result.json", result)
    return result, points


def main():
    inputs = {n: repository(n) for n in agreement.REPOS}
    pts = {
        a: np.mean([v[1][a] for v in inputs.values()], axis=0)
        for a in inputs[agreement.REPOS[0]][1]
    }
    effects = compare(pts)
    gates = {
        "sufficient_states": all(
            v[0]["decision_states"] >= 8 and v[0]["decision_files"] >= 4
            for v in inputs.values()
        ),
        "replicated_k5": all(
            v[0]["versus_continuing"]["cross_fitted"]["strict_k5"]["delta"] >= -3
            for v in inputs.values()
        ),
        "expertise": effects["cross_fitted"]["E2"]["file_95"][0] > 0
        and effects["cross_fitted"]["E2"]["delta"] > 0,
    }
    write_json(
        study.OUT / "analysis/decision.json",
        {
            "conditions": describe(pts),
            "versus_continuing": effects,
            "checks": gates,
            "advance": all(gates.values()),
        },
    )
    print("Cross-fitted", effects["cross_fitted"], gates, flush=True)


if __name__ == "__main__":
    main()
