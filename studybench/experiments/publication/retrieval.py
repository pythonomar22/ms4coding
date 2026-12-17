"""Offline controls for the search tool on development sets a and b. No answer generation.

Use the deployed tokenizer, BM25, page packing, and 15-line windows. Ask how many annotated
spans have at least half their lines visible (mean over questions). The alternatives measure
retrieval only. The development labels never enter an index or a ranker.
"""
from collections import defaultdict
import hashlib
import json
import random
import subprocess
from statistics import fmean

from ...notebook import Notebook, study_keys, windows
from .records import CODEBASES, DEV, ROOT, require


def questions(cb):
    require(cb in DEV, "development only")
    return [json.loads(line) for s in "ab"
            for line in (ROOT / "devsets" / s / f"{cb}.jsonl").read_bytes().splitlines()]


def hit(span, line_numbers):
    a, b = span["start_line"], span["end_line"]
    return 2 * sum(i in line_numbers.get(span["path"], ()) for i in range(a, b+1)) >= b-a+1


def scored(book, qs, rank=None):
    """Per question and number of pages, one bit per evidence span."""
    out = {}
    for q in qs:
        order = (rank or book.rank)(q["question"])
        pages = book.pages(order, 5)
        seen, scores = defaultdict(set), {}
        for n in range(1, 6):
            for i in pages[n-1] if n <= len(pages) else ():
                c = book.chunks[i]
                seen[c["path"]].update(range(c["start"], c["start"] + len(c["lines"])))
            if n in (1, 2, 5):
                scores[n] = [int(hit(e, seen)) for e in q["evidence"]]
        out[q["id"]] = scores
    return out


def summarize(bits):
    return {str(k): 100 * fmean(fmean(z[k]) for z in bits.values()) for k in (1, 2, 5)}


def shuffled(keys, seed):
    """Break key-to-passage alignment, preserving the incidence matrix and the two text pools."""
    rng = random.Random(seed)
    pools = defaultdict(list)
    for k in keys:
        pools[k["id"].startswith("note:")].append(k["text"])
    for texts in pools.values():
        rng.shuffle(texts)
    return [{**k, "text": pools[k["id"].startswith("note:")].pop()} for k in keys]


def rotate(book, seed):
    """Within each file, rotate the entire key bundle among keyed windows. Leave source text fixed."""
    group = defaultdict(list)
    for i, keys in enumerate(book.keyed):
        if keys:
            group[book.chunks[i]["path"]].append(i)
    rng = random.Random(seed)
    out = []
    for path, indexes in group.items():
        step = rng.randrange(1, len(indexes)) if len(indexes) > 1 else 0
        for j, i in enumerate(indexes):
            line = book.chunks[indexes[(j+step) % len(indexes)]]["start"]
            out.append({"id": f"bundle-{i}", "spans": [(path, line, line)],
                        "text": "\n".join(k["text"] for k in book.keyed[i])})
    return out


def fold(path):
    return hashlib.sha256(path.encode()).digest()[0] % 4


def without_fold(keys, part):
    """Every file loses its expanded terms once, independently of any development annotation."""
    return [{**key, "spans": [s for s in key["spans"] if fold(s[0]) != part]} for key in keys]


def holdout(qs, bits):
    """Count a span only in the fold where its file's keys have been removed.
    The mixed list below is a matched-span stress test, not one deployable results page.
    """
    return {q["id"]: {k: [bits[fold(e["path"])][q["id"]][k][j] for j, e in enumerate(q["evidence"])]
                       for k in (1, 2, 5)} for q in qs}


def blend(primary, fallback):
    """One raw hit after every three expanded hits, skipping repeated windows. Diagnostic only."""
    out, seen = [], set()
    a, b = iter(primary), iter(fallback)
    while len(out) < 500:
        stream = b if len(out) % 4 == 3 else a
        i = next((j for j in stream if j not in seen), None)
        if i is None:
            break
        out.append(i)
        seen.add(i)
    out.extend(j for j in primary if j not in seen)
    return out


def material(cb):
    require(cb in DEV, "development only")
    root, folder = ROOT / "codebases" / cb, ROOT / "runs" / "study" / cb
    rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    require(rev == CODEBASES[cb].commit, "checkout changed")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True)
    return windows(root, hidden=CODEBASES[cb].hidden), study_keys(folder), questions(cb)


def run(cb, *, panel=None):
    chunks, keys, previous = material(cb)
    qs = previous if panel is None else panel
    folder = ROOT / "runs" / "study" / cb
    rounds = {q["id"]: q.get("round", 1) for q in map(json.loads, (folder/"questions.jsonl").read_bytes().splitlines())}
    notes = [k for k in keys if k["id"].startswith("note:")]
    paths = {q["path"] for q in map(json.loads, (folder/"notes.jsonl").read_bytes().splitlines())}
    require(len({k["id"] for k in keys}) == len(keys), "duplicate study key")
    full, raw = Notebook(chunks, keys), Notebook(chunks, [])
    raw_ranks = {q["question"]: raw.rank(q["question"]) for q in qs}
    raw_bits, full_bits = scored(raw, qs, raw_ranks.get), scored(full, qs)
    out = {"n": len(qs), "windows": len(chunks), "keyed": sum(map(bool, full.keyed)),
           "facts": len(notes), "practice": len(rounds), "files_with_notes": len(paths),
           "evidence_in_files_pct": 100 * fmean(fmean(e["path"] in paths for e in q["evidence"]) for q in qs),
           "raw": summarize(raw_bits), "full": summarize(full_bits),
           "raw_in_noted_files": summarize(scored(Notebook([c for c in chunks if c["path"] in paths], []), qs))}
    for label, subset in (("notes", notes), ("questions", [k for k in keys if k["id"] in rounds]),
                          ("through_round_1", [k for k in keys if rounds.get(k["id"], 0) <= 1]),
                          ("through_round_2", [k for k in keys if rounds.get(k["id"], 0) <= 2]),
                          ("through_round_3", [k for k in keys if rounds.get(k["id"], 0) <= 3])):
        out[label] = summarize(scored(Notebook(chunks, subset), qs))
    for label, make in [("shuffled", lambda seed: shuffled(keys, seed)), ("rotated", lambda seed: rotate(full, seed))]:
        out[label] = [summarize(scored(Notebook(chunks, make(seed)), qs)) for seed in range(3)]
    dropped, mixed = [], []
    for part in range(4):
        book = Notebook(chunks, without_fold(keys, part))
        orders = {q["question"]: book.rank(q["question"]) for q in qs}
        dropped.append(scored(book, qs, orders.get))
        mixed.append(scored(book, qs, lambda query: blend(orders[query], raw_ranks[query])))
    out["file_masked"] = summarize(holdout(qs, dropped))
    out["file_masked_blend"] = summarize(holdout(qs, mixed))
    out["full_blend"] = summarize(scored(full, qs, lambda query: blend(full.rank(query), raw_ranks[query])))
    return out


if __name__ == "__main__":
    print(json.dumps({cb: run(cb) for cb in DEV}, indent=2))
