"""Audit which changed outputs were novel in both versions, with deterministic copying controls."""

import json
from collections import Counter, defaultdict

import numpy as np

from ..run import write_json
from . import agreement, rule_transfer
from . import version_lesson_eval as evaluation
from . import version_lessons as study
from .opening_query import ledger

METHODS = ("base", "examples", "lesson", "most_common", "nearest_old_input")
VERSIONS = study.VERSIONS


def scalar(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def features(x, path=()):
    if isinstance(x, dict):
        return {v for k, t in x.items() for v in features(t, (*path, k))}
    if isinstance(x, list):
        return {v for i, t in enumerate(x) for v in features(t, (*path, i))}
    return {(path, scalar(x))}


def copy(old, x, method):
    if method == "most_common":
        c = Counter(scalar(e["value"]) for e in old)
        return json.loads(min(c, key=lambda k: (-c[k], k)))
    f = features(x)

    def rank(e):
        g = features(e["input"])
        return (-len(f & g) / max(1, len(f | g)), scalar(e["input"]))

    return min(old, key=rank)["value"]


def measure(n):
    qs, arms, cfg = evaluation.design(n)
    folder = study.OUT / n
    native = {
        r["view"]: r
        for r in map(json.loads, (folder / "native.jsonl").read_text().splitlines())
    }
    originals = json.loads((study.portable.OUT / n / "source.json").read_text())
    rows = ledger(
        folder / "episodes.jsonl",
        rule_transfer.FIELDS,
        {(a, k, 0, i) for a in arms for k in qs for i in range(cfg["samples"])},
    )
    fscore = defaultdict(list)
    slots = defaultdict(list)
    for k, q in qs.items():
        observed = native[q["view"]]["old"]
        for j, change in enumerate(q["changed_slots"]):
            if not change:
                continue
            truth = {v: q["targets"][v][j] for v in VERSIONS}
            seen = [
                any(rule_transfer.match(truth[v], e["value"]) for e in observed[v])
                for v in VERSIONS
            ]
            stratum = ("neither_seen", "one_seen", "both_seen")[sum(seen)]
            for group in ("all", stratum):
                slots[group].append([q["family"], k, j])
            for method in METHODS:
                trials = []
                for v in VERSIONS:
                    other = next(t for t in VERSIONS if t != v)
                    if method in ("most_common", "nearest_old_input"):
                        value = copy(observed[v], originals[k]["args"][j], method)
                        trials.append(
                            [rule_transfer.match(value, truth[t]) for t in (v, other)]
                        )
                        continue
                    for edition in range(2 if method == "lesson" else 1):
                        arm = (
                            "base"
                            if method == "base"
                            else "examples-" + v
                            if method == "examples"
                            else f"lesson-{v}-{edition}"
                        )
                        for i in range(cfg["samples"]):
                            r = rows[arm, k, 0, i]
                            trials.append(
                                [
                                    rule_transfer.score(
                                        r["answer"],
                                        q["targets"][t],
                                        r["failed"] or r["capped"],
                                    )["hits"][j]
                                    for t in (v, other)
                                ]
                            )
                mean = 100 * np.mean(trials, axis=0)
                for group in ("all", stratum):
                    fscore[group, method, q["family"]].append(mean)
    result = {}
    for group, ids in slots.items():
        fams = sorted({x[0] for x in ids})
        result[group] = {
            "slots": len(ids),
            "families": fams,
            "scores": {
                m: np.mean(
                    [np.mean(fscore[group, m, f], axis=0) for f in fams], axis=0
                ).tolist()
                for m in METHODS
            },
        }
    return result


def main():
    per = {n: measure(n) for n in agreement.REPOS}
    pooled = {}
    for g in ("all", "neither_seen", "one_seen", "both_seen"):
        have = [v[g] for v in per.values() if g in v]
        pooled[g] = {
            "repositories": len(have),
            "slots": sum(r["slots"] for r in have),
            "operations": sum(len(r["families"]) for r in have),
            "scores": {
                m: np.mean([r["scores"][m] for r in have], axis=0).tolist()
                for m in METHODS
            }
            if have
            else {},
        }
    prior = json.loads((study.OUT / "analysis/decision.json").read_text())["methods"]
    for m in ("base", "examples", "lesson"):
        if not np.allclose(
            pooled["all"]["scores"][m],
            [prior[m][t]["estimate"] for t in ("matched", "swapped")],
        ):
            raise ValueError("Changed-slot endpoint differs from registered analysis")
    write_json(
        study.OUT / "analysis/novelty.json",
        {
            "repositories": per,
            "pooled": pooled,
            "score_columns": ["matched", "swapped"],
        },
    )
    print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
