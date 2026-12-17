"""Verify the separate third-stage experiment and export anonymous numerical records."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from export import ROOT, write

DOC = ROOT / "docs/contrast"


def records(stem):
    with (DOC / (stem + ".csv")).open() as stream:
        yield from csv.DictReader(stream)


def practice():
    """Retain the unit needed for the paired resampling, with one row per site and arm."""
    tests = list(records("pretest"))
    keys = {k: j for j, k in enumerate(sorted((r["repo"], r["file"], r["id"]) for r in tests))}
    files = {k: j for j, k in enumerate(sorted({k[:2] for k in keys}))}
    if len(keys) != len(tests) or len(keys) != 444:
        raise ValueError("Incomplete pretests")

    def site(r):
        k = r["repo"], r["file"], r["id"]
        return dict(repo=k[0], split=r["split"], file=files[k[:2]], site=keys[k])

    for r in tests:
        yield dict(site(r), phase="pretest", arm="parent", mistake=int(r["mistake"]),
                   coincides=int(r["selects_ordinary"]), malformed=int(r["format_error"]))

    preferences = defaultdict(dict)
    for r in records("assignment"):
        k = site(r)["site"], r["arm"]
        i = int(r["reverse"]), int(r["exchange"])
        if i in preferences[k]:
            raise ValueError("Duplicate likelihood")
        preferences[k][i] = float(r["logp"])
    for phase in ("transfer", "retention", "visible"):
        cases = defaultdict(dict)
        for r in records(phase):
            k = site(r)["site"], r["arm"]
            i = int(r["pair"]), int(r["repeat"])
            if i in cases[k]:
                raise ValueError("Duplicate prediction")
            cases[k][i] = r
        for k, trials in sorted(cases.items()):
            if set(trials) != {(p, j) for p in (0, 1) for j in range(3)}:
                raise ValueError("Incomplete exercise")
            group = list(trials.values())
            first = group[0]
            if (any(site(r) != site(first) for r in group)
                    or sorted(sum(int(trials[p, j]["changed"]) for j in range(3)) for p in (0, 1)) != [0, 3]):
                raise ValueError("Inconsistent exercise or pair")
            data = dict(site(first), arm=k[1], phase=phase,
                        both=sum(int(r["both"]) for r in group),
                        different=sum(int(r["both"])*int(r["changed"]) for r in group),
                        relation=sum(int(r["relation"]) for r in group),
                        prompt=sum(int(r["prompt"]) for r in group),
                        output=sum(int(r["output"]) for r in group),
                        malformed=sum(int(r["format_error"]) for r in group))
            if phase != "transfer":
                data["empty"] = sum(int(r["empty"]) for r in group)
                data["capped"] = sum(int(r["capped"]) for r in group)
            if phase == "retention":
                v = preferences.pop(k)
                if set(v) != {(i, j) for i in (0, 1) for j in (0, 1)}:
                    raise ValueError("Incomplete likelihood comparison")
                data["margin"] = math.fsum(v[i, 0]-v[i, 1] for i in (0, 1))/2
            yield data
    if preferences:
        raise ValueError("Extra likelihood scores")


def continuations():
    # These two iterators check saved trial metadata, grades and answer hashes.
    # They perform no sampling, grading, or updates to the experiment directories.
    sys.path.insert(0, str(ROOT))
    from studybench.experiments.contrast import selection
    rows = list(selection.parent()) + list(selection.fresh(False))
    archived = selection.analyze(rows)
    if len(rows) != 6102 or archived["advance"] or archived["check_old_k20"]:
        raise ValueError("Revisit the selection decision")
    out = []
    for label, splits in (("controls", ("confirm",)), ("development", ("dev", "dev-b"))):
        panel = [r for r in rows if r["split"] in splits]
        def key(r):
            return r["split"], r["repo"], r["topic"], r["question"]
        items = {q: i for i, q in enumerate(sorted({key(r) for r in panel}))}
        for r in panel:
            out.append(dict(set=label, repo=r["repo"], item=items[key(r)], trial=r["trial"],
                            model=r["arm"], policy=r["budget"], score=r["score"], cost=r["cost"],
                            empty=int(float(r["empty"])), capped=int(float(r["capped"]))))
    write("continuations.csv.gz", out, tuple(out[0]))
    return archived


if __name__ == "__main__":
    # Check that the anonymous reduction matches the original implementation.
    ref = continuations()
    write("practice.csv.gz", list(practice()), (
        "repo", "split", "file", "site", "phase", "arm", "both", "different", "malformed",
        "empty", "capped", "mistake", "coincides", "margin", "relation", "prompt", "output"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import analyze
    import numpy as np
    all_scores = analyze.continuation_scores()
    for name, panel in (("controls", "new"), ("development", "old")):
        result = all_scores[name]
        for arm, measures in ref[panel]["overall"].items():
            for field, values in measures.items():
                np.testing.assert_allclose(result[arm][field], values, atol=1e-8)
    scores = analyze.practice_scores()
    for arm, fields in json.loads((DOC / "results.json").read_text())["overall"].items():
        for field in ("prompt", "cost"):
            if field in fields:
                np.testing.assert_allclose(scores["transfer"][field][arm][0], fields[field], atol=1e-8)
        for field in ("both", "format_error", "changed", "unchanged", "relation"):
            np.testing.assert_allclose(scores["transfer"][field][arm], fields[field], atol=1e-8)
    for phase in ("retention", "visible", "assignment"):
        for split, results in json.loads((DOC / (phase + ".json")).read_text()).items():
            panel = ("retention" if phase == "assignment" else phase) + "/" + split
            fields = ("accuracy",) if phase == "assignment" else ("both", "format_error", "empty", "relation")
            for field in fields:
                for arm, values in results[field].items():
                    np.testing.assert_allclose(scores[panel][field][arm], values, atol=1e-8)
    print("Verified practice and third-stage outcomes against the original analyses.")
