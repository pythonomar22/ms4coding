"""Paired developer-question comparisons and the fixed decision on advancing the third stage."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import chain
from statistics import fmean

import numpy as np

from ..confirm import audit, statistics as replication
from ..publication.records import ALL, read
from ..publication.tables import area, interval, repository_weights, weights
from .development import PANELS, checked
from .lessons import ARMS
from .source import ADAPTERS, DOC

PATH = DOC / "development.csv"
MODELS = ("parent", *ARMS)
FIELDS = ("score", "cost", "output", "empty", "capped", "repetitive")


def design(panel, extra):
    for arm in MODELS:
        budgets = ALL if panel == "new" or arm == "parent" or (arm == "selected" and extra) else ALL[:2]
        for b in budgets:
            yield arm, b


def repetitive(text):
    """Descriptive only. At least 75% of visible 80-character windows have occurred earlier."""
    count = len(text) - 79
    return int(len(text) >= 4000 and len({text[i:i + 80] for i in range(count)}) * 4 <= count)


def record(q, i, arm, b, t):
    return dict(split=q[0], repo=q[1], topic=q[2], question=q[3], trial=i, arm=arm, budget=b,
                **{k: t[k] for k in FIELDS})


def parent():
    earlier = read(arms=("long",), inspect_dev=lambda t, g: {"repetitive": repetitive(t["answer"])})["long"]
    keys, panel = replication.load(replication.DOC / "measurements.csv")
    for b in ALL:
        flags = {(q["id"], t["rollout"]): repetitive(t["answer"])
                 for _, t, q in audit.trials("confirm", "long", b)}
        for q in keys:
            for i, t in panel["long", b][q].items():
                yield record(q, i, "parent", b, dict(t, repetitive=flags[q[3], i]))
        for q, trials in earlier[b].items():
            for i, t in enumerate(trials):
                yield record(q, i, "parent", b, t)


def fresh(extra):
    for panel, splits in PANELS.items():
        for a, b in design(panel, extra):
            if a == "parent":
                continue
            for split in splits:
                for name in ADAPTERS:
                    for path, t, q in checked(name, split, a, b):
                        g = audit.result(path, t, q)
                        row = dict(score=g["score"], cost=t["output_tokens"] + t["input_tokens"] / 6,
                                   output=t["output_tokens"], empty=int(not t["answer"].strip()),
                                   capped=int(t["calls"][-1]["finish_reason"] == "length"),
                                   repetitive=repetitive(t["answer"]))
                        yield record((split, name, q["topic"], q["id"]), t["rollout"], a, b, row)


def load(rows, panel):
    cells = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["split"] not in PANELS[panel]:
            continue
        q = r["split"], r["repo"], r["topic"], r["question"]
        cell = cells[r["arm"], r["budget"]][q]
        i = int(r["trial"])
        if i in cell:
            raise ValueError("Repeated trial")
        cell[i] = {k: float(r[k]) for k in FIELDS}
    keys = tuple(sorted(cells["parent", "direct"]))
    expected = {"confirm": (50, 50), "dev": (42, 43), "dev-b": (41, 36)}
    for s in PANELS[panel]:
        if tuple(sum(q[:2] == (s, n) for q in keys) for n in ADAPTERS) != expected[s]:
            raise ValueError("Missing development questions")
    if (set(cells) != set(design(panel, ("selected", "k20") in cells))
            or any(set(c) != set(keys) or any(set(v) != {0, 1, 2} for v in c.values()) for c in cells.values())):
        raise ValueError("Incomplete comparison")
    return keys, cells


def summarize(keys, cells, topic=False):
    scores, costs = {}, {}
    w = weights(keys, topic)
    for cell, c in cells.items():
        for field, table in (("score", scores), ("cost", costs)):
            table[cell] = np.array([fmean(r[field] for r in c[q].values()) for q in keys])
    out = {}
    for arm in MODELS:
        budgets = [b for b in ALL if (arm, b) in cells]
        d = {b: w @ scores[arm, b] for b in budgets}
        d.update({b + "_cost": w @ costs[arm, b] for b in budgets})
        for i in range(2, len(budgets) + 1):
            values = []
            for name in sorted({q[1] for q in keys}):
                mask = np.array([q[1] == name for q in keys])
                wr = repository_weights(keys, name, topic)
                xs, ys = [wr @ np.column_stack([table[arm, b][mask] for b in budgets[:i]]) for table in (costs, scores)]
                values.append(area(xs, ys, 3000))
            d[f"E{i}"] = np.mean(values, axis=0)
        out[arm] = d
    for a, b in (("selected", "parent"), ("ordinary", "parent"), ("selected", "ordinary")):
        out[f"{a} vs {b}"] = {k: v - out[b][k] for k, v in out[a].items() if k in out[b]}
    return {a: {k: interval(v) for k, v in d.items()} for a, d in out.items()}


def passes(result, older=False):
    d = result["selected vs parent"]
    direct = d["direct"][0] > 0 if older else d["direct"][0] >= 3
    return bool(direct and d["k5"][0] >= -3 and "E3" in d and d["E3"][0] >= 0 and d["k20"][0] >= -3)


def analyze(data):
    out = {}
    for panel in PANELS:
        keys, cells = load(data, panel)
        out[panel] = dict(overall=summarize(keys, cells), topics=summarize(keys, cells, True),
                          repositories={n: summarize(tuple(q for q in keys if q[1] == n), cells) for n in ADAPTERS})
        counts = out[panel]["responses"] = {}
        for (arm, b), cell in cells.items():
            trials = [t for q in keys for t in cell[q].values()]
            counts[f"{arm}/{b}"] = dict(n=len(trials), **{
                k: sum(int(t[k]) for t in trials) for k in ("capped", "empty", "repetitive")})
    out["check_old_k20"] = passes(out["new"]["overall"])
    out["advance"] = (None if out["check_old_k20"] and "E3" not in out["old"]["overall"]["selected"]
                      else out["check_old_k20"] and passes(out["old"]["overall"], older=True))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help="Verify raw artifacts and export the numeric CSV")
    parser.add_argument("--extra", action="store_true", help="Include older twenty-call trials after qualification")
    args = parser.parse_args()
    if args.measure:
        data = list(chain(parent(), fresh(args.extra)))
        analyze(data)
        with PATH.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    with PATH.open() as f:
        result = analyze(list(csv.DictReader(f)))
    (DOC / "development.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print("New panel", result["new"]["overall"]["selected vs parent"])
    print("Old k20 required", result["check_old_k20"], "Advance", result["advance"])
