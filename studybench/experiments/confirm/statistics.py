"""Resample questions or whole topics within each fixed repository. Never sample individual rollouts."""
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean

import numpy as np

from ..publication.tables import area, interval, repository_weights, weights
from .evaluate import ARMS, GRID, SHORT_MODES
from .freeze import DOC
from .status import TRAIN

MATCHED = (("long", "base"), ("code", "base-code"), ("book", "base-book"))
PAIRS = (*MATCHED, ("long", "sheet"), ("long", "base-code"), ("code", "long"),
         ("base-book", "base-code"), ("base-code", "base"), ("base-code", "sheet"),
         *(("book", a) for a in ("code", "long", "base", "sheet", "base-code")))


def load(path):
    data = defaultdict(lambda: defaultdict(dict))
    with path.open() as f:
        for row in csv.DictReader(f):
            key = ("confirm", row["repo"], row["topic"], row["question"])
            cell = data[row["arm"], row["budget"]][key]
            i = int(row["trial"])
            if i in cell:
                raise ValueError("Duplicate rollout")
            trial = {k: float(v) for k, v in row.items() if k not in
                     ("repo", "topic", "question", "arm", "budget", "trial", "execution", "repeated")}
            if row["repeated"]:
                trial["repeat"] = float(row["repeated"])
            if row["execution"] != "unmeasured":
                trial["runs"] = 100. * (row["execution"] == "ran")
                trial["execution_credit"] = trial["score"] * (row["execution"] == "ran")
            trial["cost"] = trial["prompt"]/6 + trial["output"]
            trial["perfect"] = 100. * (trial["score"] == 100)
            cell[i] = trial
    required = {(a, b) for b, arms in GRID.items() for a in arms}
    if set(data) != required:
        raise ValueError("Unexpected or missing cells")
    keys = tuple(sorted(data["book", "k5"]))
    if len(keys) != 100 or any(sum(q[1] == n for q in keys) != 50 for n in TRAIN) or len({q[3] for q in keys}) != 100:
        raise ValueError("Missing or unbalanced questions")
    if any(set(c) != set(keys) or any(set(v) != {0, 1, 2} for v in c.values()) for c in data.values()):
        raise ValueError("Incomplete pair")
    return keys, data


def values(c, keys, field="score"):
    return np.array([fmean(r[field] for r in c[q].values()) for q in keys])


@lru_cache(maxsize=16)
def balanced(keys, topic=False):
    """Equal repository weight even in sensitivity slices with unequal numbers of questions."""
    sizes = Counter(q[1] for q in keys)
    factors = [len(keys) / (len(sizes) * sizes[q[1]]) for q in keys]
    return weights(keys, topic) * factors


def compare(a, b, keys, field="score"):
    x = values(a, keys, field) - values(b, keys, field)
    return {"questions": interval(balanced(keys) @ x), "topics": interval(balanced(keys, True) @ x),
            **{n: interval(weights(sub) @ (values(a, sub, field) - values(b, sub, field))) for n in TRAIN
               if (sub := tuple(q for q in keys if q[1] == n))}}


def describe(c, keys):
    vals = {field: float(values(c, keys, field).mean()) for field in next(iter(c[keys[0]].values()))
            if field != "repeat"}
    vals["ci"] = interval(weights(keys) @ values(c, keys))
    named = [q for q in keys if c[q][0]["names"]]
    if named:
        vals["recall_questions"] = len(named)
        vals["name_recall"] = float(100 * np.mean(values(c, named, "recalled") / values(c, named, "names")))
    all_names = [t["score"] for q in keys for t in c[q].values() if t["recalled"] == t["names"] >= 3]
    vals["all_names_trials"] = len(all_names)
    vals["all_names_credit"] = fmean(all_names) if all_names else None
    return vals


def points(data, arm, mode):
    direct = "long" if ARMS[arm].trained else "sheet" if arm == "sheet" else "base"
    modes = {"all": ("direct", "brief", "cap", "text"), "extended": ("direct", *SHORT_MODES)}
    first = [data[direct, m] for m in modes.get(mode, (mode,))]
    return first, [data[arm, b] for b in ("k5", "k20") if (arm, b) in data]


def expertise_draws(data, arm, keys, mode="direct", topic=False, token_field="cost"):
    direct, tools = points(data, arm, mode)
    estimates = defaultdict(list)
    for repo in TRAIN:
        group = tuple(q for q in keys if q[1] == repo)
        if not group:
            continue
        w = repository_weights(keys, repo, topic)
        cost, credit = (w @ np.column_stack([values(c, group, f) for c in direct + tools])
                        for f in (token_field, "score"))
        for i in range(1, len(tools) + 1):
            n = len(direct) + i
            estimates[f"E{i+1}"].append(area(cost[:, :n], credit[:, :n], 3000))
        estimates["tools"].append(area(cost[:, len(direct):], credit[:, len(direct):], 3000))
    return {k: np.mean(v, axis=0) for k, v in estimates.items()}


def curves(data, keys, mode, topic=False, token_field="cost"):
    draws = {a: expertise_draws(data, a, keys, mode, topic, token_field) for a in ARMS}
    results = {a: {label: interval(v) for label, v in d.items()} for a, d in draws.items()}
    for a, b in PAIRS:
        results[f"{a} vs {b}"] = {k: interval(draws[a][k] - v) for k, v in draws[b].items()
                                   if k in draws[a] and (k != "tools" or "E3" in draws[b])}
    return results


def summarize(keys, data):
    table = {}
    for (a, b), c in data.items():
        table[f"{a}/{b}"] = {"both": describe(c, keys),
                             **{n: describe(c, tuple(q for q in keys if q[1] == n)) for n in TRAIN}}
    paired = {}
    for budget, arms in GRID.items():
        for a, b in PAIRS:
            if a in arms and b in arms:
                paired[f"{a} vs {b}/{budget}"] = compare(data[a, budget], data[b, budget], keys)
    interactions = {}
    for budget in ("k5", "k20"):
        adapter = {k: values(data[a, budget], keys) - values(data[b, budget], keys)
                   for k, a, b in [("raw", "code", "base-code"), ("book", "book", "base-book"),
                                   ("original", "long", "base")]}
        interactions[budget] = {f"{i} vs {j}": interval(weights(keys) @ (adapter[i] - adapter[j]))
                                for i, j in (("raw", "original"), ("book", "original"), ("book", "raw"))}
    for a in GRID["k20"]:
        paired[f"{a}/k20 vs k5"] = compare(data[a, "k20"], data[a, "k5"], keys)
    for a in GRID["direct"]:
        paired[f"{a}/predict vs text"] = compare(data[a, "predict"], data[a, "text"], keys)
    prompt = {a: values(data[a, "predict"], keys) - values(data[a, "text"], keys) for a in GRID["direct"]}
    for field in ("runs", "execution_credit", "full_claims", "perfect", "cost", "initial", "shown", "lost_shown"):
        for budget in ("direct", "k5", "k20"):
            for a, b in (*MATCHED, ("long", "sheet"), ("book", "code")):
                if a in GRID[budget]:
                    paired[f"{a} vs {b}/{budget}/{field}"] = compare(data[a, budget], data[b, budget], keys, field)
    return {"cells": table, "contrasts": paired,
            "change_in_adapter_gain": interactions,
            "change_in_adapter_gain_with_predictions": interval(weights(keys) @ (prompt["long"] - prompt["base"])),
            "expertise": {mode: curves(data, keys, mode) for mode in ("direct", *SHORT_MODES, "all", "extended")},
            "output_only": curves(data, keys, "direct", token_field="output"),
            "topics": curves(data, keys, "direct", topic=True),
            "repositories": {n: curves(data, tuple(q for q in keys if q[1] == n), "direct") for n in TRAIN}}


def sensitivity(keys, data):
    panel = json.loads((DOC / "panel.json").read_text())
    initial, repeat = (np.array([[data[a, "k5"][q][0][f] for q in keys] for a in ("book", "code")])
                       for f in ("score", "repeat"))
    filtered = {"judge": {"n": initial.size, "mae": float(np.abs(initial - repeat).mean()),
                          "first_delta": interval(weights(keys) @ (initial[0] - initial[1])),
                          "repeat_delta": interval(weights(keys) @ (repeat[0] - repeat[1]))}}
    for label, criteria in {
        "stronger_blind_at_most_40": lambda q: data["book", "k5"][q][0]["guess"] <= 40,
        "at_most_60pct_shared_lines": lambda q: panel[q[1]]["selected"][q[3]]["prior_lines"] <= .6,
    }.items():
        sub = tuple(q for q in keys if criteria(q))
        if sub:
            filtered[label] = {"n": len(sub), "per_repo": Counter(q[1] for q in sub),
                               "score": interval(balanced(sub) @ values(data["book", "k5"], sub)),
                               "paired": compare(data["book", "k5"], data["code", "k5"], sub),
                               "training": {b: compare(data["long", b], data["base", b], sub)
                                            for b in ("direct", "k5", "k20")}}
    return filtered


def executions(path):
    counts = defaultdict(Counter)
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["execution"] != "unmeasured":
                counts["/".join(row[k] for k in ("arm", "budget", "repo"))][row["execution"]] += 1
    return counts


def deadlines(keys, data):
    """Post hoc. Count credit only if a complete answer fit an allowance, retaining every trial."""
    out = {}
    for limit in (10000, 20000, 25000, 30000, 40000, 50000, 60000):
        credit, cells = {}, {}
        for a in GRID["k5"]:
            c = data[a, "k5"]
            finished = np.array([[t["cost"] <= limit and not t["empty"] and not t["capped"]
                                  for t in c[q].values()] for q in keys])
            scores = np.array([[t["score"] for t in c[q].values()] for q in keys])
            credit[a] = (scores * finished).mean(axis=1)
            cells[a] = {"finished_pct": float(100 * finished.mean()), "credit": float(credit[a].mean())}
        out[limit] = {"cells": cells, **{f"{a} vs {b}": interval(weights(keys) @ (credit[a] - credit[b]))
                                         for a, b in PAIRS}}
    return out


def historical(keys, data):
    """Independent draws on the earlier development questions, preserving their original weighting."""
    with (DOC / "historical.csv").open() as f:
        old = {(r["split"], r["repo"], r["topic"], r["question"]): r for r in csv.DictReader(f)}
    if len(old) != 162:
        raise ValueError("Incomplete A/B panel")
    columns = [field.split("/") for field in next(iter(old.values())) if "/" in field]
    rng = np.random.default_rng(6112026)
    baseline = {}
    for split in ("pooled", "dev", "dev-b"):
        k = tuple(sorted(q for q in old if split == "pooled" or q[0] == split))
        w = weights(k).copy()
        rng.shuffle(w[1:])
        def earlier_scores(budget):
            return {a: w @ np.array([float(old[q][f"{a}/{b}"]) for q in k]) for a, b in columns if b == budget}

        prior = earlier_scores("k5")
        arms = {a: a.replace("long_", "").replace("_", "-") for a in prior}
        fresh = {a: weights(keys) @ values(data[arms[a], "k5"], keys) for a in prior}
        baseline[split] = {"n": len(k), "prior": {a: interval(v) for a, v in prior.items()},
                           "change": {a: interval(fresh[a] - v) for a, v in prior.items()},
                           "change_in_gain": interval(fresh["long_book"] - fresh["long_code"]
                                                      - prior["long_book"] + prior["long_code"])}
        for b in ("direct", "k20"):
            earlier = earlier_scores(b)
            baseline[split][b] = {a: {"prior": interval(v),
                                      "change": interval(weights(keys) @ values(data[arms[a], b], keys) - v)}
                                  for a, v in earlier.items()}
    return baseline


if __name__ == "__main__":
    keys, data = load(DOC / "measurements.csv")
    summary = summarize(keys, data)
    summary["execution_counts"] = executions(DOC / "measurements.csv")
    summary["five_call_allowances"] = deadlines(keys, data)
    summary["sensitivity"] = sensitivity(keys, data)
    summary["historical"] = historical(keys, data)
    (DOC / "results.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    print(summary["cells"]["book/k5"]["both"]["ci"], summary["contrasts"]["book vs code/k5"])
