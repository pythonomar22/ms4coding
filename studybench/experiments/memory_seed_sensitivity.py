"""Pool inference draws from both seeds on the original notes and the same baselines."""

import json

import numpy as np

from ..run import write_json
from . import agreement, effort_pool, practice_memory
from ..train import compare, data, validate
from . import (
    memory_replica_report as report,
)

NAMES = {
    "base": "terminal-e500-base",
    "sheet": "terminal-e500-sheet",
    "original": "practice-memory-challenge-card",
}


def read_arrays(name):
    old = report.read(report.FOLDER / name / "practice-memory-challenge-grid.json")
    new = report.read(report.FOLDER / name / "practice-memory-repeat-grid.json")
    ids = report.read(effort_pool.OUT / name / "evaluation-tasks.json")
    expected = {(t, b, i) for t in ids for b in (0, 5) for i in (0, 1)}
    grids = {}
    for arm, prior in NAMES.items():
        conditions = []
        for number, (grid, label) in enumerate([(old, prior), (new, arm)]):
            rows = []
            for row in grid["rows"][label]:
                r = dict(zip(grid["columns"], row, strict=True))
                if not number:
                    r.update(
                        task=r["question"],
                        passed=r["raw_credit"],
                        strict=r["strict_credit"],
                    )
                if r["cost"] != r["input_tokens"] / 6 + r["output_tokens"]:
                    raise ValueError("Different inference accounting")
                rows.append(r)
            if (
                len(rows) != len(expected)
                or {validate.key(r) for r in rows} != expected
            ):
                raise ValueError("Different tasks or unequal draws")
            conditions.append(compare.task_array(rows, ids, [0, 5], report.METRICS))
        grids["seed2791/" + arm], grids["seed8387/" + arm] = conditions
        grids["four_draws/" + arm] = np.mean(conditions, axis=0)
    defs = {t.id: t.defs[0]["id"] for t in data.tasks(name)}
    return grids, [defs[t] for t in ids]


def summarize(pt, boot):
    endpoints = ("E2", "strict_E2", "k5_passed", "k5_cost")
    result = {}
    for ref in ("base", "sheet"):
        sections = {}
        delta = {}
        for mode in ("seed2791", "seed8387", "four_draws"):
            x, y = mode + "/original", mode + "/" + ref
            delta[mode] = (pt[x] - pt[y], {g: s[x] - s[y] for g, s in boot.items()})
        p2, b2 = delta["seed8387"]
        p1, b1 = delta["seed2791"]
        delta["change_between_seeds"] = (p2 - p1, {g: b2[g] - b1[g] for g in b1})
        for mode, (point, bs) in delta.items():
            vals = {}
            for m in endpoints:
                j = report.ENDPOINTS.index(m)
                vals[m] = {
                    "delta": float(point[j]),
                    **{
                        g + "_95": np.quantile(a[:, j], [0.025, 0.975]).tolist()
                        for g, a in bs.items()
                    },
                }
            sections[mode] = vals
        result["original minus " + ref] = sections
    return result


def main():
    pt, bs, res = {}, {}, {}
    for n in agreement.REPOS:
        a, d = read_arrays(n)
        pt[n], bs[n] = report.distribution(a, d, agreement.seed("replica-report", n))
        res[n] = summarize(pt[n], bs[n])
    names = agreement.REPOS
    pp = {k: np.mean([pt[n][k] for n in names], axis=0) for k in pt[names[0]]}
    bb = {
        g: {k: np.mean([bs[n][g][k] for n in names], axis=0) for k in pp}
        for g in bs[names[0]]
    }
    res["equal_repository"] = summarize(pp, bb)
    write_json(practice_memory.REPEAT / "analysis" / "inference-seeds.json", res)
    print(
        json.dumps(
            {n: r["original minus base"]["four_draws"]["E2"] for n, r in res.items()}
        )
    )


if __name__ == "__main__":
    main()
