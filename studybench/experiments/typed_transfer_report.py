"""Score every retained fresh typed-input question and explicitly weight source operations."""

from collections import Counter

import numpy as np

from ..run import write_json
from . import agreement, rule_report, rule_transfer
from . import typed_transfer as study
from .explanation_pool import read
from .opening_query import ledger

PAIRS = (
    ("combined", "base"),
    ("combined", "sheet"),
    ("combined", "source"),
    ("combined", "examples"),
    ("source", "base"),
    ("source", "sheet"),
    ("examples", "base"),
    ("examples", "source"),
)
METRICS = rule_report.METRICS


def values(terms):
    return dict(zip(METRICS, map(float, terms), strict=True))


def report(root=study.OUT, experiment=None):
    q, aids, cfg = experiment or study.design()
    keys = {
        (a, k, b, i)
        for a in aids
        for k in q
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    rows = ledger(root / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if set(rows) != keys:
        raise ValueError(f"Only {len(rows)} of {len(keys)} assessments")
    families = sorted({v["family"] for v in q.values()})
    files = {v["family"]: v["file"] for v in q.values()}
    source_files = sorted(set(files.values()))
    traced = {}
    byarm = {}
    inventory = {}
    for a in aids:
        byarm[a] = []
        for f in families:
            per = []
            for b in cfg["budgets"]:
                records = [
                    r
                    for (arm, k, budget, _), r in rows.items()
                    if arm == a and budget == b and q[k]["family"] == f
                ]
                for r in records:
                    recomputed = rule_transfer.score(
                        r["answer"],
                        q[r["task"]]["expected"],
                        r["capped"] or r["failed"],
                    )
                    c = sum(x[0] / 6 + x[1] for x in r["calls"])
                    seed = agreement.seed(
                        "rule-transfer-answer",
                        cfg["seed"],
                        study.NAME,
                        r["task"],
                        b,
                        r["sample"],
                    )
                    if (
                        abs(c - r["cost"]) > 1e-6
                        or r["seed"] != seed
                        or any(r[k] != v for k, v in recomputed.items())
                    ):
                        raise ValueError("Episode cost, seed or native score mismatch")
                per.append(
                    [
                        100 * np.mean([r["credit"] for r in records]),
                        np.mean([r["cost"] for r in records]),
                    ]
                )
            traced.setdefault(f, {})[a] = values(rule_report.endpoints([per])[0])
            byarm[a].append(per)
        rec = [r for r in rows.values() if r["arm"] == a]
        inventory[a] = {
            "episodes": len(rec),
            "capped": sum(bool(r["capped"]) for r in rec),
            "unparsed": sum(not r["parsed"] for r in rec),
            "failed": dict(Counter(r["failed"] for r in rec if r["failed"])),
            "tools": sum(r["tool_calls"] or 0 for r in rec),
        }
    clusters = np.random.default_rng(
        agreement.seed("typed-study-file-uncertainty")
    ).multinomial(
        len(source_files), np.ones(len(source_files)) / len(source_files), size=5000
    )
    weights = clusters[:, [source_files.index(files[f]) for f in families]]
    weights = weights / weights.sum(axis=1, keepdims=True)
    omit = np.array([[int(files[f] != p) for f in families] for p in source_files])
    all_weights = np.concatenate(
        (
            np.full((1, len(families)), 1 / len(families)),
            omit / omit.sum(axis=1, keepdims=True),
            weights,
        )
    )
    points = {
        a: rule_report.endpoints(np.einsum("rf,fbm->rbm", all_weights, byarm[a]))
        for a in aids
    }
    deltas = {}
    for a, b in PAIRS:
        d = points[a] - points[b]
        ci = np.quantile(d[1 + len(source_files) :], [0.025, 0.975], axis=0)
        deltas[a + " minus " + b] = {
            k: {"delta": float(d[0, i]), "file_95": ci[:, i].tolist()}
            for i, k in enumerate(METRICS)
        }
    comparisons = deltas["combined minus source"]
    clear = all(not x["failed"] for x in inventory.values())
    checks = {
        "beats_controls": points["combined"][0, 0]
        > max(points["base"][0, 0], points["sheet"][0, 0]),
        "observations_add_value": comparisons["E2"]["file_95"][0] > 0
        and comparisons["E2"]["delta"] > 0,
        "k5_retention": deltas["combined minus base"]["k5_credit"]["delta"] >= -5,
        "all_requests_completed": clear,
    }
    notes = ledger(
        study.OUT / "notes.jsonl",
        ["function", "arm"],
        {(k, a) for k in study.inputs() for a in study.ARMS},
    )
    result = {
        "operations": len(families),
        "files": source_files,
        "questions": len(q),
        "conditions": {a: values(v[0]) for a, v in points.items()},
        "contrasts": deltas,
        "combined_minus_source_omitting_file": {
            p: values(points["combined"][i + 1] - points["source"][i + 1])
            for i, p in enumerate(source_files)
        },
        "per_operation": traced,
        "inventory": inventory,
        "checks": {k: bool(v) for k, v in checks.items()},
        "next_replication": bool(all(checks.values())),
        "study_book_tokens": {
            a: len(study.render.TOKENIZER.encode_ordinary(t)) if t else 0
            for a, t in aids.items()
        },
        "note_author_tokens": {
            a: {
                m: sum(
                    c["usage"][m]
                    for (_, arm), r in notes.items()
                    if arm == a
                    for c in r["calls"]
                )
                for m in ("input", "output", "cut")
            }
            for a in study.ARMS
        },
        "schema_practice_generation": read(study.PRIOR / "summary-ordered.json")[
            "arms"
        ]["schema"]["usage"],
    }
    write_json(root / "result.json", result)
    print("Typed transfer", result["conditions"], result["checks"], flush=True)


if __name__ == "__main__":
    report()
