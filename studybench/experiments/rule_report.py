"""Report paired complementary-guide effects, clustered by operation and source file."""

import json
from collections import Counter

import numpy as np

from ..expertise import expertise
from ..run import write_json
from . import agreement
from .explanation_pool import read
from .opening_query import ledger
from .rule_guides import OUT
from .rule_transfer import ARMS, FIELDS, design, score

METRICS = ("E2", "direct_credit", "direct_cost", "k5_credit", "k5_cost")
PAIRS = (
    ("mean_guides", "base"),
    ("mean_guides", "sheet"),
    ("assigned", "unassigned"),
    ("assigned", "base"),
    ("unassigned", "base"),
)


def endpoints(cells):
    # The AUC depends on both arms' actual mean costs. Each draw gets its own envelope.
    return np.array(
        [
            [expertise([(c0, p0), (c5, p5)]), p0, c0, p5, c5]
            for (p0, c0), (p5, c5) in cells
        ]
    )


def contrasts(point, draws):
    result = {}
    for a, b in PAIRS:
        key = f"{a} minus {b}"
        result[key] = {}
        for m, i in zip(METRICS, range(len(METRICS)), strict=True):
            r = {"delta": float(point[a][i] - point[b][i])}
            for cluster, d in draws.items():
                r[cluster] = np.percentile(
                    d[a][:, i] - d[b][:, i], [2.5, 97.5]
                ).tolist()
            result[key][m] = r
    return result


def repository(n):
    root = OUT / n
    qs, _, cfg = design(n)
    study = read(root / "study.json")
    families = sorted(study["sources"])
    sources = [study["sources"][f]["path"] for f in families]
    keys = {(a, k, b, i) for a in ARMS for k in qs for b in (0, 5) for i in (0, 1)}
    rows = ledger(root / "episodes.jsonl", FIELDS, keys)
    if rows.keys() != keys:
        raise ValueError(f"Only {len(rows)}/{len(keys)} episodes in {n}")
    cells = {a: [] for a in [*ARMS, "assigned", "unassigned"]}
    raw = {}
    for f in families:
        per = {}
        for a in ARMS:
            trials = [
                r
                for (arm, k, _, _), r in rows.items()
                if arm == a and qs[k]["family"] == f
            ]
            indices = []
            for b in (0, 5):
                sample = [r for r in trials if r["budget"] == b]
                if len(sample) != 8:
                    raise ValueError("Incomplete family")
                for r in sample:
                    rescored = score(
                        r["answer"],
                        qs[r["task"]]["expected"],
                        r["failed"] or r["capped"],
                    )
                    if (
                        not all(r[t] == v for t, v in rescored.items())
                        or abs(
                            r["cost"]
                            - (
                                sum(c[0] for c in r["calls"]) / 6
                                + sum(c[1] for c in r["calls"])
                            )
                        )
                        > 1e-6
                    ):
                        raise ValueError("Scoring or cost mismatch")
                indices.append(
                    [
                        100 * np.mean([r["credit"] for r in sample]),
                        np.mean([r["cost"] for r in sample]),
                    ]
                )
            per[a] = indices
        chosen = "A" if f in cfg["assignment"]["A"] else "B"
        per["assigned"] = per[chosen]
        per["unassigned"] = per["B" if chosen == "A" else "A"]
        for a, c in per.items():
            cells[a].append(c)
        raw[f] = {
            "assigned": chosen,
            "entry_written": f in cfg["present"][chosen],
            "conditions": {
                a: dict(zip(METRICS, endpoints([v])[0], strict=True))
                for a, v in per.items()
            },
        }
    cells = {a: np.array(x) for a, x in cells.items()}

    def aggregate(w):
        d = {a: endpoints(np.einsum("rf,fbm->rbm", w, x)) for a, x in cells.items()}
        d["mean_guides"] = (d["A"] + d["B"]) / 2
        return d

    point = {
        a: x[0]
        for a, x in aggregate(np.full((1, len(families)), 1 / len(families))).items()
    }
    draws = {}
    for label, ids in (("family", families), ("file", sources)):
        distinct = sorted(set(ids))
        reps = np.random.default_rng(agreement.seed("rule-ci", n, label)).multinomial(
            len(distinct), np.ones(len(distinct)) / len(distinct), size=5000
        )
        weights = reps[:, [distinct.index(x) for x in ids]]
        draws[label] = aggregate(weights / weights.sum(axis=1, keepdims=True))
    inv = {a: {} for a in ARMS}
    for a in ARMS:
        group = [v for v in rows.values() if v["arm"] == a]
        inv[a] = {
            "episodes": len(group),
            "unparsed": sum(not r["parsed"] for r in group),
            "capped": sum(bool(r["capped"]) for r in group),
            "failures": dict(Counter(r["failed"] for r in group if r["failed"])),
            "tool_calls": sum(r["tool_calls"] or 0 for r in group),
        }
    split = {}
    for label, eligible in (
        ("written", [f for f in families if raw[f]["entry_written"]]),
        ("omitted", [f for f in families if not raw[f]["entry_written"]]),
    ):
        if eligible:
            split[label] = {
                a: dict(
                    zip(
                        METRICS,
                        endpoints(
                            [x[[families.index(f) for f in eligible]].mean(axis=0)]
                        )[0],
                        strict=True,
                    )
                )
                for a, x in cells.items()
            }
    entries = [json.loads(l) for l in (root / "entries.jsonl").read_text().splitlines()]
    r = {
        "conditions": {a: dict(zip(METRICS, v, strict=True)) for a, v in point.items()},
        "contrasts": contrasts(point, draws),
        "episodes": inv,
        "per_family": raw,
        "entry_strata": split,
        "guide_tokens": {a: v["tokens"] for a, v in read(root / "guides.json").items()},
        "author_tokens": {
            arm: {
                t: sum(
                    call["usage"][t]
                    for e in entries
                    if e["family"] in cfg["assignment"][arm]
                    for call in e["calls"]
                )
                for t in ("input", "output")
            }
            for arm in ("A", "B")
        },
    }
    write_json(root / "result.json", r)
    return point, draws


def main():
    res = [repository(n) for n in agreement.REPOS]
    points = [v[0] for v in res]
    boots = [v[1] for v in res]
    pooled_keys = points[0].keys()
    pt = {a: np.mean([p[a] for p in points], axis=0) for a in pooled_keys}
    bs = {
        c: {a: np.mean([d[c][a] for d in boots], axis=0) for a in pooled_keys}
        for c in ("family", "file")
    }
    cs = contrasts(pt, bs)
    passed = (
        all(
            p["mean_guides"][0] > max(p["base"][0], p["sheet"][0])
            and p["mean_guides"][3] >= p["base"][3] - 5
            for p in points
        )
        and cs["mean_guides minus base"]["E2"]["family"][0] > 0
    )
    write_json(
        OUT / "analysis/decision.json",
        {
            "advance": bool(passed),
            "contrasts": cs,
            "pooled_conditions": {
                a: dict(zip(METRICS, v, strict=True)) for a, v in pt.items()
            },
        },
    )
    print("Advance", bool(passed), cs["mean_guides minus base"]["E2"], flush=True)


if __name__ == "__main__":
    main()
