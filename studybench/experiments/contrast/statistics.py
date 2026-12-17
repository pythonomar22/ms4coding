"""Analyze public practice outcomes. Pair arms by decision and resample primary files."""
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean

import numpy as np

from ..publication.tables import interval, weights
from .predict import ARMS, REPEATS
from .source import ADAPTERS, DOC


def supply(pretests):
    rows = {}
    for n in ADAPTERS:
        tests = [r for r in pretests if r["repo"] == n]
        train = [r for r in tests if r["split"] == "study" and int(r["mistake"])]
        held = [r for r in tests if r["split"] == "diagnostic" and int(r["mistake"])]
        files = len({r["file"] for r in tests})
        held_files = len({r["file"] for r in held})
        if len(tests) != len({(r["file"], r["line"]) for r in tests}):
            raise ValueError("Repeated source location")
        ok = len(tests) >= 50 and files >= 10 and len(train) >= 12 and len(held) >= 12 and held_files >= 5
        rows[n] = dict(sufficient=ok, decisions=len(tests), files=files,
                       malformed=sum(int(r["format_error"]) for r in tests),
                       relation_errors=sum(int(r["relation_error"]) for r in tests),
                       training=len(train), diagnostic=len(held), diagnostic_files=held_files,
                       overlap=sum(int(r["selects_ordinary"]) for r in held))
    return rows


@lru_cache(maxsize=12)
def file_weights(keys):
    counts = Counter(q[1] for q in keys)
    return weights(keys, True) * [len(keys) / (len(counts) * counts[q[1]]) for q in keys]


def group(rows, expected, repeats):
    cells = defaultdict(dict)
    for r in rows:
        key = ("practice", r["repo"], r["file"], r["id"])
        index = (r["arm"], int(r["pair"]), int(r["repeat"]))
        if index in cells[key]:
            raise ValueError("Duplicate response")
        cells[key][index] = r
    grid = {(a, i, j) for a in ARMS for i in range(2) for j in range(repeats)}
    if set(cells) != set(expected):
        raise ValueError("Wrong decisions")
    for item, trials in cells.items():
        by_pair = [{int(v["changed"]) for k, v in trials.items() if k[1] == i} for i in (0, 1)]
        if set(trials) != grid or by_pair not in ([{0}, {1}], [{1}, {0}]):
            raise ValueError("Incomplete diagnostic")
        if any(int(v["selects_ordinary"]) != int(expected[item]["selects_ordinary"]) for v in trials.values()):
            raise ValueError("Inconsistent control")
    return cells


def estimates(cells, keys):
    if not keys:
        return {}
    w = file_weights(keys)
    draws, out = {}, {}
    for arm in ARMS:
        trials = [[r for k, r in cells[q].items() if k[0] == arm] for q in keys]

        def average(f, change=None):
            return w @ np.array([fmean(f(r) for r in rs if change is None or int(r["changed"]) == change)
                                 for rs in trials])

        draws[arm] = {s: average(lambda r: 100 * int(r[s])) for s in ("both", "relation", "format_error")}
        for i, label in enumerate(("unchanged", "changed")):
            draws[arm][label] = average(lambda r: 100 * int(r["both"]), i)
        out[arm] = {s: interval(v) for s, v in draws[arm].items()}
        out[arm]["prompt"] = average(lambda r: int(r["prompt"]))[0]
        out[arm]["cost"] = average(lambda r: int(r["prompt"])/6 + int(r["output"]))[0]
    for arm in ("none", "single", "ordinary", "source"):
        out["selected vs " + arm] = {k: interval(draws["selected"][k] - v) for k, v in draws[arm].items()}
    return out


def analyze(tests, trials, repeats=REPEATS):
    expected = {("practice", r["repo"], r["file"], r["id"]): r for r in tests
                if r["split"] == "diagnostic" and int(r["mistake"])}
    keys = tuple(sorted(expected))
    cells = group(trials, expected, repeats)
    inventory = supply(tests)
    overall = estimates(cells, keys)
    by_repo = {n: estimates(cells, tuple(q for q in keys if q[1] == n)) for n in ADAPTERS}
    different = tuple(q for q in keys if not int(expected[q]["selects_ordinary"]))
    passed = all(v["sufficient"] for v in inventory.values())
    if passed:
        gain, low, _ = overall["selected vs single"]["both"]
        passed = (gain >= 5 and low > 0 and overall["selected vs ordinary"]["both"][0] > 0
                  and overall["selected vs single"]["unchanged"][0] >= -5
                  and all(v["selected vs single"]["both"][0] > 0 for v in by_repo.values()))
    return dict(supply=inventory, observations=len(trials), overall=overall, by_repo=by_repo,
                differing_controls=len(different), different=estimates(cells, different), train=passed)


if __name__ == "__main__":
    def load(name):
        with (DOC / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    results = analyze(load("pretest"), load("transfer"))
    (DOC / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    print(results["supply"], "Advance to training?", results["train"])
