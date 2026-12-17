"""Check the final exam bundles against their pinned source and export only counts.

This local step does not run the generator, the agent, or any solution. The
numerical supplement needs neither the questions nor the repository files.
"""
from collections import Counter
import csv
from functools import cache
import gzip
import hashlib
import json

from export import PAPER, ROOT, write

RELEASED = {
    "dspy": "c814c8da2d49aa892930a9d4408f087707720d9e6f84511de7479d0854580325",
    "openclaw": "d08f953f9480623a54762fae9fa8b35a9538b375692c4d058895aeba5a1dc50f",
}
EXAMS = {"released": {"dspy": 30, "openclaw": 20},
         "four": {"commerce": 50, "openbot": 50, "dspy": 50, "openclaw": 50}}


@cache
def source(repo, filename):
    root = (ROOT / "codebases" / repo).resolve()
    path = (root / filename).resolve()
    assert path.is_relative_to(root)
    return path.read_text(errors="replace").split("\n")


def verify(repo, q):
    spans = q["evidence"]
    span_ids = {s["span_id"] for s in spans}
    assert len(span_ids) == len(spans) and spans
    covered = set()
    for s in spans:
        body = source(repo, s["path"])
        start, end = s["start_line"], s["end_line"]
        assert 1 <= start <= end <= len(body)
        lines = s["excerpt"].split("\n")
        assert len(lines) == end-start+1
        for i, line in enumerate(lines, start):
            prefix, separator, text = line.partition(": ")
            assert separator and int(prefix) == i and text.rstrip() == body[i-1].rstrip()
            covered.add((s["path"], i))
    assert q["question"].strip() and q["gold_answer"].strip()
    claims = q["rubric"]
    assert len({c["claim_id"] for c in claims}) == len(claims)
    assert sum(c["weight"] for c in claims) == 100
    for c in claims:
        assert c["claim_type"] in ("core", "supporting")
        assert c["weight"] > 0 and c["span_ids"] and set(c["span_ids"]) <= span_ids
    return covered


def audit():
    bundles = {}
    prompts = set()
    for panel, counts in EXAMS.items():
        directory = ROOT / "testsets" / ("original" if panel == "released" else "")
        for repo, n in counts.items():
            raw = (directory / (repo + ".jsonl")).read_bytes()
            if panel == "released":
                assert hashlib.sha256(raw).hexdigest() == RELEASED[repo]
            qs = sorted(map(json.loads, raw.splitlines()), key=lambda x: x["id"])
            assert len({q["id"] for q in qs}) == len(qs) == n
            entries = []
            for q in qs:
                text = " ".join(q["question"].split())
                assert text not in prompts
                prompts.add(text)
                entries.append((q, verify(repo, q)))
            bundles[panel, repo] = entries
    for repo in RELEASED:
        assert len({frozenset(q["topic"] for q, _ in bundles[panel, repo]) for panel in EXAMS}) == 1
    output = []
    for panel, counts in EXAMS.items():
        other = "four" if panel == "released" else "released"
        topics = {t: k for k, t in enumerate(sorted({(repo, q["topic"]) for repo in counts
                                                     for q, _ in bundles[panel, repo]}))}
        item = 0
        for repo in sorted(counts):
            matches = [lines for q, lines in bundles.get((other, repo), [])]
            bounds = Counter(q["topic"] for q, _ in bundles[panel, repo]).values()
            assert max(bounds)-min(bounds) <= 1
            for q, lines in bundles[panel, repo]:
                evidence = q["evidence"]
                core = [c for c in q["rubric"] if c["claim_type"] == "core"]
                output.append(dict(set=panel, repo=repo, item=item, topic=topics[repo, q["topic"]],
                                   claims=len(q["rubric"]), core=len(core), core_points=sum(c["weight"] for c in core),
                                   spans=len(evidence), files=len({s["path"] for s in evidence}),
                                   lines=sum(s["end_line"]-s["start_line"]+1 for s in evidence),
                                   distinct=len(lines),
                                   overlap=max((len(lines & other_lines) for other_lines in matches), default="")))
                item += 1
    with gzip.open(PAPER / "analysis/measurements.csv.gz", "rt") as stream:
        keys = {(r["set"], r["repo"], int(r["item"]), int(r["topic"])) for r in csv.DictReader(stream)
                if r["set"] in EXAMS}
    assert len(keys) == len(output) == 250
    assert keys == {(r["set"], r["repo"], r["item"], r["topic"]) for r in output}
    for panel, repos in EXAMS.items():
        items = [r for r in output if r["set"] == panel]
        print(panel, "spans", sum(r["spans"] for r in items), "verified lines", sum(r["lines"] for r in items))
    write("questions.csv.gz", output, tuple(output[0]))


if __name__ == "__main__":
    audit()
