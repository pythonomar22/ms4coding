"""Evaluate a previously frozen public source map against independent task annotations."""

import argparse
from collections import defaultdict
from functools import cache

import numpy as np

from ..practice import graph
from . import address_study as study
from . import agreement, locator_recall, paired_passages, practice_memory
from .explanation_pool import read
from .opening_query import freeze

METRICS = ("file_acquired", "pair_acquired", "file1", "file3", "pair1", "pair3")


@cache
def items(n):
    if n != "dspy":
        return locator_recall.design(n)["items"]
    questions = read(paired_passages.OUT / n / "questions.json")
    nodes = list(graph.load(n)["nodes"].values())
    result = {}
    for k, q in questions.items():
        targets, spans = locator_recall.evidence_targets(nodes, q)
        result[k] = {
            "question": q["question"],
            "targets": targets,
            "files": sorted({p for p, _, _ in spans}),
            "population": "upstream",
            "names_visible": any(
                locator_recall.literal(q["question"], s) for _, s in targets
            ),
        }
    return result


def predict(addresses, question, aliases):
    docs = {
        str(i): {"stem": p + " " + s + " " + aliases.get(p, "")}
        for i, (p, _, s) in enumerate(addresses)
    }
    ranked = practice_memory.rank(docs, question)
    found = set()
    result = []
    for i, score in ranked:
        path, line, symbol = addresses[int(i)]
        if score <= 0 or len(result) == 3:
            break
        if path not in found:
            result.append([path, line, symbol])
            found.add(path)
    return result


def measurements(addresses, selected, item):
    pairs = {(p, s.rsplit(".", 1)[-1]) for p, s in item["targets"]}
    paths = set(item["files"])
    if not paths:
        raise ValueError("No annotated source files")

    def flags(rows):
        return any(p in paths for p, _, s in rows), any(
            (p, s) in pairs for p, _, s in rows
        )

    acq, pair_acq = flags(addresses)
    one, pair_one = flags(selected[:1])
    three, pair_three = flags(selected)
    return {
        "file_acquired": acq,
        "pair_acquired": pair_acq,
        "file1": one,
        "file3": three,
        "pair1": pair_one,
        "pair3": pair_three,
        "hits": sorted({p for p, _, s in selected if p in paths}),
    }


def cell(group, seed):
    if not group:
        return {"n": 0}
    fgroups = defaultdict(list)
    for row in group:
        fgroups[row["family"]].append(row)
    ordered = sorted(fgroups)
    rng = np.random.default_rng(seed)
    bootstrap = rng.integers(len(ordered), size=(5000, len(ordered)))
    sizes = np.array([len(fgroups[f]) for f in ordered])
    point = {m: sum(r[m] for r in group) / len(group) for m in METRICS}
    intervals = {}
    for m in METRICS:
        sums = np.array([sum(r[m] for r in fgroups[f]) for f in ordered])
        samples = sums[bootstrap].sum(axis=1) / sizes[bootstrap].sum(axis=1)
        intervals[m] = np.quantile(samples, [0.025, 0.975]).tolist()
    return {
        "n": len(group),
        "source_files_as_clusters": len(ordered),
        "rates": point,
        "file_cluster_95": intervals,
        "file3_given_acquired": point["file3"] / point["file_acquired"]
        if point["file_acquired"]
        else None,
        "pair3_given_acquired": point["pair3"] / point["pair_acquired"]
        if point["pair_acquired"]
        else None,
        "families_retrieved": sum(any(r["file3"] for r in fgroups[f]) for f in ordered),
        "unique_files_retrieved": len({p for r in group for p in r["hits"]}),
    }


def report(arm):
    results = {}
    for n in study.REPOS:
        root = study.OUT / n
        cfg = read(root / "config.json")
        addresses = read(root / "addresses.json")
        if study.digest(addresses) != cfg["addresses_sha256"]:
            raise ValueError("Source address index changed")
        aliases = read(root / "aliases.json") if arm == "aliases" else {}
        rows = {}
        for k, item in items(n).items():
            selected = predict(addresses, item["question"], aliases)
            rows[k] = {
                **measurements(addresses, selected, item),
                "selected": selected,
                "population": item["population"],
                "family": min(item["files"]),
                "named": item["names_visible"],
            }
        freeze(root / f"{arm}-predictions.json", rows)
        cells = {}
        populations = sorted({v["population"] for v in rows.values()})
        for pop in ["explanatory", *populations]:
            for visible, name in ((None, "all"), (True, "named"), (False, "unnamed")):
                group = [
                    r
                    for r in rows.values()
                    if (
                        r["population"] == pop
                        or pop == "explanatory"
                        and r["population"] != "practice"
                    )
                    and (visible is None or r["named"] == visible)
                ]
                cells[pop + "-" + name] = cell(
                    group, agreement.seed("address-study-ci", n, pop, name)
                )
        results[n] = cells
        freeze(root / f"{arm}-summary.json", cells)
    pri = {n: results[n]["explanatory-unnamed"] for n in agreement.REPOS}
    acquire = all(v["rates"]["file_acquired"] >= 0.5 for v in pri.values())
    retrieve = all(
        v["rates"]["file3"] >= 0.25
        and v["families_retrieved"] >= 3
        and v["unique_files_retrieved"] >= 3
        for v in pri.values()
    )
    promote_alias = None
    if arm == "aliases":
        raw = read(study.OUT / "analysis/raw-screen.json")["primary"]
        delta = [v["rates"]["file3"] - raw[n]["rates"]["file3"] for n, v in pri.items()]
        promote_alias = acquire and retrieve and min(delta) >= 0 and sum(delta) > 0
    freeze(
        study.OUT / f"analysis/{arm}-screen.json",
        {
            "primary": pri,
            "acquisition_passed": acquire,
            "retrieval_passed": retrieve,
            "advance_alias": promote_alias,
        },
    )
    print(
        arm,
        {n: (v["n"], v["rates"], v["families_retrieved"]) for n, v in pri.items()},
        "acquire",
        acquire,
        "retrieve",
        retrieve,
        "advance alias",
        promote_alias,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("raw", "aliases"), default="raw")
    report(p.parse_args().arm)
