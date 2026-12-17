"""How much of a development question's deciding code one lexical search would put on screen (no model, no grading).

usage: python -m studybench.experiments.notebook.retrieval_probe [--codebases commerce,openbot] [--window 30]
           [--chars 7600] [--calls 1,2,3,5]
-> per codebase and per index, the share of the deciding spans (at least half their lines) inside the top-ranked
   windows that fit in one tool result of `chars` characters, and in 2, 3 and 5 such results

The question is the query, as written. The indexes differ in the text a window of code is found by:
  code       the window's own lines
  +notes     and the study notes' facts, situations and questions written about lines that overlap it
  +questions and the practice questions whose evidence overlaps it (the model's own questions as keys: doc2query)
  +both
BM25 over identifier-aware tokens (an identifier, and its snake and camel parts). The deciding spans are the
development questions' `evidence`: evaluation material, a measurement only.
"""
import argparse
import collections
import json
import math
import re
import statistics
import subprocess

from ...config import CODEBASES, ROOT

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOP = frozenset("the a an of to in is it and or for on that this with as be are was at by from not if but i my we "
                 "our you your do does what when which how can will would should have has had there their then so "
                 "its into about than also only one two each any all no yes me they them he she".split())


def tokens(text: str) -> list[str]:
    out = []
    for word in WORD.findall(text):
        low = word.lower()
        if low in STOP or len(low) < 2:
            continue
        out.append(low)
        parts = [p.lower() for piece in word.split("_") for p in PART.findall(piece)]
        if len(parts) > 1:
            out.extend(p for p in parts if len(p) > 1 and p not in STOP)
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in out]


def windows(name: str, size: int) -> list[dict]:
    """Every tracked text file cut into windows of `size` lines: {"path", "start", "end", "text"}."""
    root = ROOT / "codebases" / name
    files = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True).stdout.split("\0")
    out = []
    for f in filter(None, files):
        p = root / f
        try:
            if p.stat().st_size > 1_500_000:
                continue
            lines = p.read_text(errors="strict").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for start in range(1, len(lines) + 1, size):
            chunk = lines[start - 1:start - 1 + size]
            out.append({"path": f, "start": start, "end": start + len(chunk) - 1, "text": "\n".join(chunk)})
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(docs)
        self.lengths = [len(d) for d in docs]
        self.mean = statistics.fmean(self.lengths) or 1.0
        self.postings = collections.defaultdict(list)
        for i, d in enumerate(docs):
            for t, c in collections.Counter(d).items():
                self.postings[t].append((i, c))

    def rank(self, query: list[str]) -> list[int]:
        scores = collections.defaultdict(float)
        for t, qc in collections.Counter(query).items():
            hits = self.postings.get(t)
            if not hits:
                continue
            idf = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, c in hits:
                scores[i] += idf * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.mean))
        return sorted(scores, key=lambda i: -scores[i])


def keys(name: str, chunks: list[dict]) -> tuple[list[str], list[str]]:
    """Per window: the notes' text about lines that overlap it, and the practice questions whose evidence does."""
    by_path = collections.defaultdict(list)
    for i, c in enumerate(chunks):
        by_path[c["path"]].append(i)
    notes, questions = [[] for _ in chunks], [[] for _ in chunks]

    def over(path, lo, hi):
        return [i for i in by_path.get(path, ()) if chunks[i]["start"] <= hi and chunks[i]["end"] >= lo]

    folder = ROOT / "runs" / "study" / name
    for n in map(json.loads, open(folder / "notes.jsonl")):
        for f in n["facts"]:
            for i in over(n["path"], f["start"], f["end"]):
                notes[i].append(" ".join((f.get("symbol") or "", f["fact"], f.get("situation") or "", f.get("question") or "")))
    for q in map(json.loads, open(folder / "questions.jsonl")):
        for i in {i for e in q["evidence"] for i in over(e["path"], e["start"], e["end"])}:
            questions[i].append(q["question"])
    return ["\n".join(x) for x in notes], ["\n".join(x) for x in questions]


def covered(evidence: list[dict], shown: list[dict]) -> float:
    """Share of the spans with at least half their lines inside the windows shown (on_screen's count)."""
    hit = 0
    for e in evidence:
        lines = set(range(e["start_line"], e["end_line"] + 1))
        seen = set().union(*(lines & set(range(c["start"], c["end"] + 1)) for c in shown if c["path"] == e["path"]))
        hit += 2 * len(seen) >= len(lines)
    return hit / len(evidence)


def fitting(chunks: list[dict], order: list[int], chars: int, results: int) -> list[dict]:
    """The top-ranked windows that fit in `results` tool results of `chars` characters each (lines are numbered)."""
    out, room, used = [], chars, 1
    for i in order:
        cost = len(chunks[i]["text"]) + 8 * (chunks[i]["end"] - chunks[i]["start"] + 1) + len(chunks[i]["path"]) + 30
        if cost > room:
            if used == results:
                break
            used, room = used + 1, chars
        room -= cost
        out.append(chunks[i])
    return out


def main(a) -> None:
    calls = [int(c) for c in a.calls.split(",")]
    for name in a.codebases.split(","):
        assert name in CODEBASES
        chunks = windows(name, a.window)
        notes, questions = keys(name, chunks)
        code = [tokens(c["path"] + "\n" + c["text"]) for c in chunks]
        indexes = {"code": code,
                   "+notes": [c + tokens(n) for c, n in zip(code, notes)],
                   "+questions": [c + tokens(q) for c, q in zip(code, questions)],
                   "+both": [c + tokens(n) + tokens(q) for c, n, q in zip(code, notes, questions)]}
        dev = [q for d in ("a", "b") for q in map(json.loads, open(ROOT / "devsets" / d / f"{name}.jsonl"))]
        print(f"== {name}: {len(chunks):,} windows of {a.window} lines in {len({c['path'] for c in chunks}):,} files; "
              f"{sum(map(bool, notes)):,} with notes, {sum(map(bool, questions)):,} with practice questions; "
              f"{len(dev)} development questions")
        for label, docs in indexes.items():
            index = BM25(docs)
            orders = [index.rank(tokens(q["question"])) for q in dev]
            row = [statistics.fmean(covered(q["evidence"], fitting(chunks, o, a.chars, n)) for q, o in zip(dev, orders))
                   for n in calls]
            files = statistics.fmean(len({e["path"] for e in q["evidence"]} & {chunks[i]["path"] for i in o[:10]}) /
                                     len({e["path"] for e in q["evidence"]}) for q, o in zip(dev, orders))
            print(f"  {label:11s} " + " | ".join(f"{n} result{'s' if n > 1 else ' '} {100 * v:5.1f}%" for n, v in zip(calls, row)) +
                  f" | deciding files among the top 10 windows' {100 * files:5.1f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--codebases", default="commerce,openbot")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--chars", type=int, default=7600)
    p.add_argument("--calls", default="1,2,3,5")
    main(p.parse_args())
