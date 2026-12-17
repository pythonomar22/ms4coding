"""Offline four-suite tables. All inference is paired by question, stratified by repository."""
import csv
import json
from collections import Counter, defaultdict

import numpy as np

from ..publication.tables import area, interval, repository_weights
from .plan import ALL, CONTROLS, DOC, EXAM, GRID, SHORT

CORE = (*CONTROLS, "long")
METHOD = tuple(("long", a) for a in CONTROLS)
SEARCH = (("code", "base-code"), ("book", "base-book"), ("book", "code"),
          ("base-book", "base-code"), ("base-code", "base"), ("long", "base-code"))
CELLS = tuple((a, b) for a in CONTROLS for b in ALL) + tuple((a, b) for b in GRID for a in GRID[b])


def load(path):
    cells = defaultdict(lambda: defaultdict(dict))
    with path.open() as f:
        for r in csv.DictReader(f):
            q = "test", r["repo"], r["topic"], r["question"]
            items = cells[r["arm"], r["budget"]][q]
            i = int(r["trial"])
            if i in items:
                raise ValueError("Duplicate response")
            result = {f: float(r[f]) for f in ("score", "prompt", "output", "tools", "empty", "capped", "elided")}
            cost = result["prompt"] / 6 + result["output"]
            if not 0 <= result["score"] <= 100 or cost <= 0 or (result["empty"] and result["score"]):
                raise ValueError("Invalid grade or cost")
            items[i] = dict(**result, cost=cost, full=100. * (result["score"] == 100))
    keys = tuple(sorted(cells["base", "direct"]))
    if (Counter(q[1] for q in keys) != {n: 50 for n in EXAM} or set(cells) != set(CELLS)
            or any(set(cell) != set(keys) or any(set(item) != {0, 1, 2} for item in cell.values())
                   for cell in cells.values())):
        raise ValueError("Incomplete or unpaired data")
    return keys, cells


def curves(scores, costs):
    result = {}
    for a in CORE:
        def metric(budgets, anchor=3000):
            xs, ys = [np.column_stack([data[a, b] for b in budgets]) for data in (costs, scores)]
            return area(xs, ys, anchor)
        result[a] = dict(E2=metric(ALL[:2]), E3=metric(ALL), tools=metric(ALL[1:]),
                         at10k=metric(ALL, 10000), at20k=metric(ALL, 20000))
        if a != "recipe":
            result[a].update(short=metric((*SHORT[:-1], *ALL)), extended=metric((*SHORT, *ALL)))
    return result


def draws(keys, cells, name, topic):
    group = [q for q in keys if q[1] == name]
    w = repository_weights(keys, name, topic)
    points = {}
    for field in ("score", "cost", "output"):
        values = np.array([[sum(t[field] for t in cells[c][q].values()) / 3 for c in CELLS] for q in group])
        points[field] = dict(zip(CELLS, (w @ values).T))
    stats = curves(points["score"], points["cost"])
    for a, d in curves(points["score"], points["output"]).items():
        stats[a]["output_only"] = d["E3"]
    scores = {f"{a}/{b}": v for (a, b), v in points["score"].items()}
    costs = {f"{a}/{b}": v for (a, b), v in points["cost"].items()}
    for a, b in (*METHOD, *SEARCH):
        for budget in (*ALL, *SHORT):
            i, j = f"{a}/{budget}", f"{b}/{budget}"
            if i in scores and j in scores:
                scores[f"{a} vs {b}/{budget}"] = scores[i] - scores[j]
                costs[f"{a} vs {b}/{budget}"] = costs[i] - costs[j]
    for a, b in METHOD:
        stats[f"{a} vs {b}"] = {k: stats[a][k] - stats[b][k] for k in stats[b]}
    for a, b in SEARCH[:2]:
        scores[f"{a} interaction"] = scores[f"{a} vs {b}/k5"] - scores["long vs base/k5"]
    scores["training at twenty vs five"] = scores["long vs base/k20"] - scores["long vs base/k5"]
    return {"scores": scores, "costs": costs, **stats}


def summarize(data):
    return {kind: {k: interval(v) for k, v in entries.items()} for kind, entries in data.items()}


def pooled(data):
    """Average nonlinear expertise after computing it for each fixed repository."""
    return {group: {k: np.mean([v[group][k] for v in data.values()], axis=0) for k in fields}
            for group, fields in next(iter(data.values())).items()}


def analyze(keys, cells):
    results = {}
    for topic in (False, True):
        sample = {n: draws(keys, cells, n, topic) for n in EXAM}
        results["topics" if topic else "overall"] = summarize(pooled(sample))
        if not topic:
            results["repositories"] = {n: summarize(v) for n, v in sample.items()}
    results["responses"] = {}
    for (a, b), cell in cells.items():
        all_rows = [r for trials in cell.values() for r in trials.values()]
        results["responses"][f"{a}/{b}"] = {field: float(np.mean([r[field] for r in all_rows]))
                                             for field in all_rows[0]}
    return results


if __name__ == "__main__":
    results = analyze(*load(DOC / "measurements.csv"))
    (DOC / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    print("E3", {a: results["overall"][a]["E3"] for a in CORE})
