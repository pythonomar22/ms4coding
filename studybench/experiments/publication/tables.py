"""Recompute score, cost and sensitivity from saved trials. Run as a module, redirect stdout to JSON.

The estimates keep all rollouts for each question. The percentile intervals resample questions
within repositories or (as a sensitivity check) resample exact topic labels within repositories.
They condition on the observed repositories, adapters, study material, sheets and judge.
"""
import json
from collections import defaultdict
from functools import lru_cache
from statistics import fmean, stdev

import numpy as np

from .records import ALL, DEV, EXAM, FIRST, ROOT, read, require

N = 10000


def interval(a):
    """Row 0 is the original sample. The remaining rows are paired resamples."""
    return [float(a[0]), *map(float, np.quantile(a[1:], [.025, .975]))]


@lru_cache(maxsize=20)
def weights(keys, topic=False):
    """Question frequencies per draw. A topic draw keeps its size, then renormalizes within repository."""
    rng = np.random.default_rng(20261211)
    w = np.empty((N + 1, len(keys)))
    w[0] = 1
    groups = defaultdict(list)
    for i, (_, cb, label, _) in enumerate(keys):
        groups[cb].append((i, label))
    for members in groups.values():
        idx, labels = zip(*members)
        group = np.unique(labels, return_inverse=True)[1] if topic else np.arange(len(idx))
        n = int(max(group) + 1)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=N)[:, group]
        w[1:, idx] = counts / counts.sum(axis=1, keepdims=True) * len(idx)
    return w / len(keys)


@lru_cache(maxsize=24)
def repository_weights(keys, repo, topic=False):
    """Take one stratum from a shared draw so equal-size repositories do not reuse random indices."""
    mask = np.array([k[1] == repo for k in keys])
    if not mask.any():
        raise ValueError(f"No observations for {repo}")
    return weights(keys, topic)[:, mask] * (len(keys) / mask.sum())


def mean(cell, q, field="score"):
    return fmean(x[field] for x in cell[q])


def contrast(cells, budget, plus, minus, repo=None, split=None, field="score"):
    """Mean within-question linear contrast, with uncertainty for the pooled comparison."""
    arms = [cells[n][budget] for n in [*plus, *minus]]
    keys = tuple(sorted(q for q in arms[0] if (not repo or q[1] == repo) and (not split or q[0] == split)))
    for a in arms:
        require(set(keys) == {q for q in a if (not repo or q[1] == repo) and (not split or q[0] == split)},
                "Unpaired contrast")
    diff = np.array([sum(mean(cells[n][budget], q, field) for n in plus)
                     - sum(mean(cells[n][budget], q, field) for n in minus) for q in keys])
    result = {"n": len(keys), "paired": interval(weights(keys) @ diff), "paired_sd": stdev(diff)}
    if not repo and not split:
        result["by_topic"] = interval(weights(keys, True) @ diff)
        result["by_repository"] = {cb: float(np.mean(diff[[q[1] == cb for q in keys]])) for cb in sorted({k[1] for k in keys})}
        if keys[0][0] != "test":
            result["by_set"] = {s: float(np.mean(diff[[q[0] == s for q in keys]])) for s in ("dev", "dev-b")}
    return result


def area(costs, scores, anchor):
    """Vectorized Appendix C, including dominated operating points and ties."""
    order = np.argsort(costs, axis=1)
    tail = np.minimum(1., anchor / np.take_along_axis(costs, order, axis=1))
    best = np.maximum.accumulate(np.take_along_axis(scores, order, axis=1), axis=1)
    return (best * -np.diff(tail, axis=1, append=0.)).sum(axis=1)


def curves(cells, repos, topic=False, sensitivity=False):
    """Recompute the mean cost and score of each point within each bootstrap draw."""
    results = {}
    for name, arm in cells.items():
        if not all(b in arm for b in FIRST):
            continue
        budgets = ALL if "k20" in arm else FIRST
        rows = defaultdict(list)
        panel = tuple(sorted(arm["direct"]))
        for cb in repos:
            keys = tuple(q for q in panel if q[1] == cb)
            if not keys:
                continue
            w = repository_weights(panel, cb, topic)
            require(all(set(keys) == {q for q in arm[b] if q[1] == cb} for b in budgets), "incomplete curve")
            cost, output, score = (w @ np.array([[mean(arm[b], q, f) for b in budgets] for q in keys])
                                   for f in ("cost", "output", "score"))
            rows["E2"].append(area(cost[:, :2], score[:, :2], 3000))
            rows["open"].append(area(cost[:, 1:], score[:, 1:], 3000))
            rows["output_only"].append(area(output, score, 3000))
            rows["direct_only"].append(area(cost[:, :1], score[:, :1], 3000))
            if len(budgets) == 3:
                for anchor in (3000, 10000, 20000, 30000, 50000, 100000):
                    label = "E3" if anchor == 3000 else f"E3_at_{anchor}"
                    rows[label].append(area(cost, score, anchor))
                if sensitivity:
                    for anchor in ANCHORS:
                        for label, i in (("three", 0), ("tools", 1)):
                            rows[label, anchor].append(area(cost[:, i:], score[:, i:], anchor))
        results[name] = {k: np.mean(v, axis=0) for k, v in rows.items()}
    return results


ANCHORS = [3000, 4000, 5000, 7500, *range(10000, 50001, 2500)]


def sensitivity(data):
    selected = {n: data[n] for n in ("base", "sheet", "recipe")}
    draws = curves(selected, EXAM, sensitivity=True)
    return {f"{label}_{other}": [
        [anchor, *interval(draws["recipe"][label, anchor] - draws[other][label, anchor])] for anchor in ANCHORS]
            for label in ("three", "tools") for other in ("base", "sheet")}


def summary(arm):
    out = {}
    for b, cell in arm.items():
        rows = [x for r in cell.values() for x in r]
        out[b] = {"questions": len(cell), "answers": len(rows),
                  **{f: fmean(x[f] for x in rows) for f in ("score", "cost", "output", "tools")},
                  **{f: sum(x[f] for x in rows) for f in ("empty", "capped", "paid", "elided")},
                  "nonempty_score": fmean(x["score"] for x in rows if not x["empty"])}
    return out


def review(exam):
    data = read(exam)
    repos = EXAM if exam else DEV
    result = {"trials": sum(len(r) for arm in data.values() for cell in arm.values() for r in cell.values()),
              "observed": {n: summary(c) for n, c in data.items()}}
    result["per_repository"] = {cb: {
        name: summary({b: {q: v for q, v in arm[b].items() if q[1] == cb} for b in arm})
        for name, arm in data.items() if any(q[1] == cb for q in next(iter(arm.values())))}
        for cb in repos}
    if not exam:
        # The book is unavailable closed book by design. Carry the actual direct result of that same checkpoint.
        for name, a in data.items():
            if "direct" not in a:
                a["direct"] = data[name.split("_")[0]]["direct"]
    a = curves(data, repos)
    result["expertise"] = {n: {k: interval(v) for k, v in arm.items()} for n, arm in a.items()}
    pairs = ([("recipe", "base"), ("recipe", "sheet"), ("recipe", "recite"), ("recipe", "f2"),
              ("recite", "f2")] if exam else
             [("long_book", "base"), ("long_book", "sheet"), ("long_book", "long"),
              ("long_book", "base_book"), ("long_book", "recipe_book"), ("long_book", "long_code"),
              ("long_code", "base_code"), ("base_book", "base_code"), ("base_code", "base"),
              ("base_questions", "base_code"), ("base_book", "base_questions"), ("base_book", "base_notes"),
              ("base_notes", "base_code"), ("base_two_pages", "base_book"), ("base_three_pages", "base_book"),
              ("long", "base"), ("quote", "recite"), ("quote_book", "quote"), ("recite_book", "recite"),
              ("recipe_book", "recipe"), ("long", "recipe")])
    diffs = result["differences"] = {}
    for m, r in pairs:
        label = f"{m} - {r}"
        diffs[label] = {b: contrast(data, b, [m], [r]) for b in ALL if b in data[m] and b in data[r]}
        diffs[label]["expertise"] = {k: interval(v - a[r][k]) for k, v in a[m].items() if k in a[r]
                                     and (k == "E2" or ("k20" in data[m]) == ("k20" in data[r]))}
    if exam:
        result["sensitivity"] = sensitivity(data)
        # What common score would a hypothetical cheap alternative have to earn to erase the gap?
        result["tie_at_3000"] = {}
        for n in ("base", "sheet"):
            points = [r[n]["k5"] for r in result["per_repository"].values()]
            slope = 1 - fmean(3000 / v["cost"] for v in points)
            score = (a["recipe"]["E3"][0] - a[n]["open"][0])/slope
            require(all(v["cost"] > 3000 and v["score"] > score for v in points), "tie formula outside interval")
            result["tie_at_3000"][n] = float(score)
        by_topic = curves(data, repos, True)
        for k in ["open", "E3"]:
            diffs["recipe - base"][k + "_by_topic"] = interval(by_topic["recipe"][k] - by_topic["base"][k])
        diffs["gain from 5 to 20, recipe - base"] = contrast(
            {n+b: {"step": data[n][b]} for n in ("recipe", "base") for b in ("k5", "k20")},
            "step", ["recipek20", "basek5"], ["recipek5", "basek20"])
    else:
        for tool in ["code", "book"]:
            diffs["change in adapter advantage with " + tool] = contrast(
                data, "k5", ["long_" + tool, "base"], ["base_" + tool, "long"])
        diffs["interaction, studied keys x adapter"] = contrast(
            data, "k5", ["long_book", "base_code"], ["base_book", "long_code"])
        for m, r in [("long_then_quote", "long_book"), ("quote_then_long", "long_book"),
                     ("long_then_quote", "quote_then_long")]:
            diffs[m + " - " + r + " (commerce)"] = {
                b: contrast(data, b, [m], [r], repo="commerce") for b in FIRST}
        c = curves({name: data[name] for name in ["long_book", "long_then_quote", "quote_then_long"]}, ["commerce"])
        for m in ["long_then_quote", "quote_then_long"]:
            diffs[m + " - long_book (commerce)"]["E2"] = interval(c[m]["E2"] - c["long_book"]["E2"])
        quote = result["per_repository"]["commerce"]["long_then_quote"]
        top = quote["direct"]["score"]
        increment = 3000 / quote["k5"]["cost"] * (quote["k5"]["score"] - top)
        result["commerce_quoting"] = {"long_E2": float(c["long_book"]["E2"][0]),
                                      "break_even_cost": float(3000 * top / (c["long_book"]["E2"][0] - increment)),
                                      "E2_at_3000_if_score_holds": top + increment}
    # Exact check against the frozen tables, excluding any superseded OpenBot aggregates.
    file = "2026-12-09-exam11-k20" if exam else "2026-12-11-dev-notebook-three-budgets-corrected"
    expected = json.loads((ROOT / f"docs/pooled/{file}.json").read_bytes())["all"]["arms"]
    for label, e in expected.items():
        n = {"the recipe": "recipe", "no study": "base", "cheatsheet": "sheet",
             "long": "long", "no study + notebook": "base_book", "long + notebook": "long_book"}[label]
        for b in ALL:
            require(abs(e[b] - summary(data[n])[b]["score"]) < 1e-8, n + " " + b)
        for k in ("E2", "E3"):
            require(abs(e[k][0] - a[n][k][0]) < 1e-8, n + " " + k)
    return result


if __name__ == "__main__":
    print(json.dumps({"exam": review(True), "development": review(False)}, indent=2))
