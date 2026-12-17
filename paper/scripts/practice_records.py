"""Replay source grouping and compare archived requests with final exams, offline.

This step reads the study archive, including material outside the training
mixture. It never builds new prompts, contacts a model or executes a solution.
Only counts and similarities go in the numerical supplement.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict

from exams import EXAMS, verify
from export import ROOT, write

sys.path.insert(0, str(ROOT))
from studybench.practice import graph
from studybench.practice import units as source_units
from studybench.train import study_exam, study_notes, study_work


def grams(text):
    text = " ".join(text.lower().split())
    return {text[i : i + 8] for i in range(len(text) - 7)}


def exam_requests():
    """Use the same anonymous identifiers as questions.csv.gz."""
    by_repo = defaultdict(list)
    for panel, counts in EXAMS.items():
        base = ROOT / "testsets" / ("original" if panel == "released" else "")
        item = 0
        for repo in sorted(counts):
            with (base / f"{repo}.jsonl").open() as stream:
                qs = sorted(map(json.loads, stream), key=lambda q: q["id"])
            assert len(qs) == counts[repo]
            for q in qs:
                row = {"set": panel, "repo": repo, "item": item}
                by_repo[repo].append((row, grams(q["question"]), verify(repo, q)))
                item += 1
    return by_repo


def compare(records, requests):
    # Index only the exams and stream each larger practice bank once. The
    # maxima for wording and for citations can refer to different exercises.
    by_gram, by_line = defaultdict(list), defaultdict(list)
    n = len(requests)
    for i, (_, wording, evidence) in enumerate(requests):
        for g in wording:
            by_gram[g].append(i)
        for loc in evidence:
            by_line[loc].append(i)
    best_text = [0.0] * n
    best_lines = [0] * n
    pooled = set()
    for q in records:
        wording = grams(q["question"])
        lines = study_exam.cited(q)
        pooled.update(lines)
        for i, common in Counter(k for g in wording for k in by_gram.get(g, ())).items():
            union = len(wording) + len(requests[i][1]) - common
            best_text[i] = max(best_text[i], common / union)
        for i, common in Counter(k for loc in lines for k in by_line.get(loc, ())).items():
            best_lines[i] = max(best_lines[i], common)
    for i, (row, _, lines) in enumerate(requests):
        yield dict(
            **row,
            practice=len(records),
            text=best_text[i],
            distinct=len(lines),
            single=best_lines[i],
            pooled=len(lines & pooled),
        )


def commerce_example(g, units, records):
    """Verify the graph weights, selection and cited ranges in the worked example."""
    seed = "examples/telecom/api/agent_config.py:1-89"
    shopper = "shopping-agent/core/shopping_agent/config.py:1-135"
    merchant = "merchant-agent/core/merchant_agent/config.py:1-220"
    questions = [q for q in records if q["id"] == seed + "#1"]
    (q,) = questions
    assert q["units"] == [seed, shopper, merchant]
    assert [(e["path"], e["start"], e["end"]) for e in q["evidence"]] == [
        (seed.split(":")[0], 8, 8),
        (seed.split(":")[0], 54, 64),
        (seed.split(":")[0], 82, 89),
        (merchant.split(":")[0], 53, 66),
        (merchant.split(":")[0], 68, 77),
        (merchant.split(":")[0], 79, 88),
    ]
    eligible = {u["id"] for u in units}
    locate = {k: source_units.unit_of("commerce", n["path"], n["start"]) for k, n in g["nodes"].items()}
    weights = Counter()
    for kind, edges in g["edges"].items():
        if kind == "contains":
            continue
        for a, b, count in edges:
            if g["nodes"][a]["path"] == g["nodes"][b]["path"]:
                continue
            for left, right in ((a, b), (b, a)):
                if locate[left] == seed and locate[right] in eligible:
                    weights[locate[right]] += count
    assert weights == {
        shopper: 4,
        merchant: 4,
        "examples/telecom/api/main.py:1-79": 3,
        "examples/telecom/api/merchant.py:1-42": 3,
        "examples/demo_common/host.py:1-221": 2,
    }


def inspect(repo, records):
    g = graph.load(repo)
    units = study_notes.ordered(repo)
    if repo == "commerce":
        commerce_example(g, units, records)
    limit = 400 if repo == "openclaw" else len(units)
    candidates = {}
    for width in (3, 5):
        for group in study_exam.groups(repo, width)[:limit]:
            key = study_exam.gid(group, width)
            assert key not in candidates
            candidates[key] = group
    used = {q["group"] for q in records}
    assert used <= candidates.keys()
    sizes = Counter()
    first, later = set(), set()
    for q in records:
        group = candidates[q["group"]]
        assert [u["id"] for u in group] == q["units"]
        spans = q["evidence"]
        wide = study_exam.wide(q)
        assert 1 <= len(spans) <= (12 if wide else 7)
        assert 500 <= len(q["question"]) <= 1700 and len(q["points"]) >= 3
        assert all(
            any(
                u["path"] == s["path"] and u["lines"][0] <= s["start"] <= s["end"] <= u["lines"][1]
                for u in group
            )
            for s in spans
        )
        k = len({s["path"] for s in spans})
        if wide:
            assert k >= 3
        if q.get("round", 1) == 1:
            first.update(study_exam.cited(q))
        else:
            later.update(study_exam.cited(q))
            assert k >= min(2, len(group))
        sizes[k] += 1
    narrow = len({q["group"] for q in records if not study_exam.wide(q)})
    files = sum(x["kind"] == "file" for x in g["nodes"].values())
    return {
        "repo": repo,
        "files": files,
        "definitions": len(g["nodes"]) - files,
        "units": len(units),
        "seeds": limit,
        "narrow": narrow,
        "wide": len(used) - narrow,
        "questions": len(records),
        "one": sizes[1],
        "two": sizes[2],
        "three_plus": sum(v for k, v in sizes.items() if k >= 3),
        "first": len(first),
        "added": len(later - first),
    }


def solutions(repo, records):
    """Distinguish archive flags from the solutions selected in stage 1."""
    eligible = {
        q["id"]
        for q in records
        if q.get("round", 1) == 1 and int(q["id"].rsplit("#", 1)[1]) < (4 if study_exam.wide(q) else 3)
    }
    attempts, passed, selected, solved = set(), Counter(), set(), set()
    with (ROOT / "runs/study" / repo / "worked.jsonl").open() as stream:
        # study_set iterates by question and sample. Workers can finish out of order.
        for w in sorted(map(json.loads, stream), key=lambda row: (row["id"], row["sample"])):
            key = w["id"], w["sample"]
            assert key not in attempts and key[0] in eligible and key[1] in (0, 1)
            attempts.add(key)
            if not w["runs"]:
                continue
            assert w["mutants"] in ("caught", "changed", "none")
            assert w["repairs"] in (0, 1, 2)
            passed[w["mutants"]] += 1
            passed["repaired"] += int(w["repairs"] > 0)
            passed["main_unaffected"] += int(w.get("main") == "unaffected")
            if repo == "openbot" and not study_work.sound(w):
                continue
            if repo == "openclaw" and key[0] in solved:
                continue
            selected.add(key)
            solved.add(key[0])
    return {
        "eligible": len(eligible),
        "attempts": len(attempts),
        "caught": passed["caught"],
        "changed": passed["changed"],
        "none": passed["none"],
        "repaired": passed["repaired"],
        "main_unaffected": passed["main_unaffected"],
        "tools": len(selected),
        "closed": len(solved),
    }


def rebuild(repo):
    """Optional slow check of the graph inputs without replacing the saved files."""
    saved, built = graph.load(repo), graph.build(repo)
    assert saved["edges"] == built["edges"]
    assert saved["nodes"].keys() == built["nodes"].keys()
    flags = 0
    for key, current in built["nodes"].items():
        old = saved["nodes"][key]
        if old != current:
            # The current index differs on some public flags. They do not enter
            # any cut, seed rank or group weight.
            assert old | {"public": current["public"]} == current
            flags += 1
    assert source_units.cut(repo) == source_units.load(repo)
    print(repo, "links and source boundaries match. Changed visibility flags:", flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reindex", action="store_true", help="Also reparse each source tree in memory")
    args = parser.parse_args()
    stats, overlap = [], []
    for repo, requests in exam_requests().items():
        if args.reindex:
            rebuild(repo)
        with (ROOT / "runs/study" / repo / "questions.jsonl").open() as stream:
            records = list(map(json.loads, stream))
        stats.append(inspect(repo, records) | solutions(repo, records))
        overlap.extend(compare(records, requests))
        print("Verified", repo, stats[-1]["questions"], "practice questions.")
    write("source_groups.csv.gz", stats, tuple(stats[0]))
    write("practice_overlap.csv.gz", overlap, tuple(overlap[0]))


if __name__ == "__main__":
    main()
