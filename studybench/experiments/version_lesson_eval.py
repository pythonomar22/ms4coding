"""Measure whether answers follow the study version on changed and unchanged input slots."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, budget_bounds, portable_behavior, rule_transfer
from ..train import dependence
from . import (
    version_lessons as study,
)
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

SEED = 291743
CONTEXT = "Answer for the version of the application your team is using. Use any supplied observations about its behavior.\n\n"


def design(n):
    folder = study.OUT / n
    questions = read(portable_behavior.OUT / n / "questions.json")
    nodes = {
        r["view"]: r
        for r in map(json.loads, (folder / "native.jsonl").read_text().splitlines())
        if r["reason"] == "eligible"
    }
    lessonkeys = {(k, ver, i) for k in nodes for ver in study.VERSIONS for i in (0, 1)}
    notes = ledger(folder / "lessons.jsonl", ["view", "version", "edition"], lessonkeys)
    if notes.keys() != lessonkeys:
        raise ValueError("Missing study editions")
    qs = {}
    arms = {"base": None}
    for node in nodes.values():
        for k, targets in node["questions"].items():
            v = questions[k]
            if v["expected"] != targets["targets"]["original"]:
                raise ValueError("Original answer changed")
            qs[k] = {**v, **targets, "question": CONTEXT + v["question"]}
            for ver in study.VERSIONS:
                arms.setdefault("examples-" + ver, {})[k] = (
                    "Old observed input/output pairs from this workflow:\n"
                    + study.beh.api.wire(node["old"][ver])
                )
                for i in (0, 1):
                    arms.setdefault(f"lesson-{ver}-{i}", {})[k] = notes[
                        v["view"], ver, i
                    ]["lesson"]
    cfg = {
        "model": MODEL,
        "seed": SEED,
        "samples": 2,
        "budgets": [0],
        "final_effort": 900,
        "window": 65536,
        "temperature": 1,
        "questions": dependence.digest(study.beh.api.wire(qs)),
        "contexts": {
            a: {k: dependence.digest(t) if t else None for k, t in by.items()}
            if by
            else None
            for a, by in arms.items()
        },
    }
    freeze(folder / "config.json", cfg)
    return qs, arms, cfg


def report(n, ex):
    qs, arms, cfg = ex
    folder = study.OUT / n
    expected = {(a, k, 0, i) for a in arms for k in qs for i in range(cfg["samples"])}
    rows = ledger(folder / "episodes.jsonl", rule_transfer.FIELDS, expected)
    if rows.keys() != expected:
        raise ValueError("Incomplete version evaluation")
    hits = {}
    inv = defaultdict(Counter)
    for (a, k, b, i), r in rows.items():
        flag = r["failed"] or r["capped"]
        pts = {
            v: rule_transfer.score(r["answer"], qs[k]["targets"][v], flag)
            for v in study.VERSIONS
        }
        if (
            r["seed"] != agreement.seed("rule-transfer-answer", SEED, n, k, b, i)
            or r["hits"] != pts["original"]["hits"]
            or abs(r["cost"] - sum(x / 6 + y for x, y in r["calls"])) > 1e-6
        ):
            raise ValueError("Incorrect native episode provenance")
        hits[a, k, i] = {v: t["hits"] for v, t in pts.items()}
        inv[a].update(
            total=1,
            failed=bool(r["failed"]),
            capped=r["capped"],
            unparsed=not pts["original"]["parsed"],
        )
    families = sorted({v["family"] for v in qs.values()})
    fn = {v["family"]: v["file"] for v in qs.values()}
    files = sorted(set(fn.values()))
    weights = np.random.default_rng(
        agreement.seed("two-version-bootstrap", n)
    ).multinomial(len(files), np.ones(len(files)) / len(files), size=5000)
    w = np.vstack((np.ones(len(files)), weights))[
        :, [files.index(fn[k]) for k in families]
    ]
    w /= w.sum(axis=1, keepdims=True)
    all_pts = {}
    unchanged = {}
    for method in ("base", "examples", "lesson"):
        byfam = defaultdict(lambda: defaultdict(list))
        same = []
        for i in range(cfg["samples"]):
            for k, q in qs.items():
                for edition in range(2 if method == "lesson" else 1):
                    assignments = {
                        v: (
                            "base"
                            if method == "base"
                            else (
                                "examples-" + v
                                if method == "examples"
                                else f"lesson-{v}-{edition}"
                            )
                        )
                        for v in study.VERSIONS
                    }
                    h = {v: hits[a, k, i] for v, a in assignments.items()}
                    f = byfam[q["family"]]
                    for j, changed in enumerate(q["changed_slots"]):
                        mono = [h[v][v][j] for v in study.VERSIONS]
                        cross = [
                            h[v][other][j]
                            for v, other in zip(
                                study.VERSIONS, reversed(study.VERSIONS), strict=True
                            )
                        ]
                        if not changed:
                            same.append((q["family"], 100 * np.mean(mono)))
                            continue
                        f["matched"].append(100 * np.mean(mono))
                        f["swapped"].append(100 * np.mean(cross))
                        f["both_versions_correct"].append(100 * int(all(mono)))
                        for vi, ver in enumerate(study.VERSIONS):
                            f[ver + "_matched"].append(100 * mono[vi])
                            f[ver + "_matched_minus_swapped"].append(
                                100 * (mono[vi] - cross[vi])
                            )
                    f["effective_cost"].append(
                        np.mean(
                            [rows[a, k, 0, i]["cost"] for a in assignments.values()]
                        )
                    )
        metrics = {
            m: w @ np.array([np.mean(byfam[f][m]) for f in families])
            for m in byfam[families[0]]
        }
        metrics["matched_minus_swapped"] = metrics["matched"] - metrics["swapped"]
        all_pts[method] = metrics
        supplied = {f for f, _ in same}
        unchanged[method] = {
            "operations": len(supplied),
            "matched_credit": float(
                np.mean(
                    [np.mean([s for g, s in same if g == f]) for f in sorted(supplied)]
                )
            )
            if supplied
            else None,
        }
    write_json(
        folder / "result.json",
        {
            "methods": {
                a: {m: budget_bounds.interval(v) for m, v in d.items()}
                for a, d in all_pts.items()
            },
            "inventory": inv,
            "unchanged_slots": unchanged,
        },
    )
    return all_pts


async def main(only):
    if not read(study.OUT / "analysis/supply.json")["advance"]:
        print("Insufficient two-version supply", flush=True)
        return
    exp = {n: design(n) for n in agreement.REPOS}
    if not only:
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                rule_transfer.run(n, sampler, folder=study.OUT / n, experiment=x)
                for n, x in exp.items()
            ]
        )
    per = {n: report(n, x) for n, x in exp.items()}
    one = per[agreement.REPOS[0]]
    pooled = {
        a: {m: np.mean([d[a][m] for d in per.values()], axis=0) for m in one[a]}
        for a in one
    }
    effects = {
        a: {m: budget_bounds.interval(v) for m, v in row.items()}
        for a, row in pooled.items()
    }
    difference = effects["lesson"]["matched_minus_swapped"]
    checks = {
        "version_specific": difference["estimate"] >= 20
        and difference["source_95"][0] > 0,
        "both_positive": all(
            d["lesson"]["matched_minus_swapped"][0] > 0 for d in per.values()
        ),
        "matched_accuracy": effects["lesson"]["matched"]["estimate"] >= 60,
    }
    write_json(
        study.OUT / "analysis/decision.json",
        {"methods": effects, "checks": checks, "qualifies": all(checks.values())},
    )
    print("Matched lesson advantage", difference, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
