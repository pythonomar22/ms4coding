"""Diagnostic: if the adapter's opening move named places as it does now but took their locations from the code
(a grep for each symbol it names) instead of from memory, how much evidence would the same number of reads show,
and in how many lines? usage: grep_sim.py <codebase> <dev set a|b> <run> [lines around a definition]"""
import collections, glob, json, re, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from studybench.practice import graph, units
from studybench.train import search_probe
PLACE = re.compile(r"(?:`([^`]+)` in )?([\w./@+\-\[\]]+\.\w+) \(lines (\d+)-(\d+)\)")
name, dev, run = sys.argv[1], sys.argv[2], sys.argv[3]
PAD = int(sys.argv[4]) if len(sys.argv) > 4 else 10
nodes = [n for n in graph.load(name)["nodes"].values() if n["kind"] != "file"]
by_qual, by_name = collections.defaultdict(list), collections.defaultdict(list)
for n in nodes: by_qual[n["qual"]].append(n); by_name[n["name"]].append(n)
qs = {}
for l in open(ROOT / "devsets" / dev / f"{name}.jsonl"):
    q = json.loads(l); qs[q["id"]] = q
rows = []; kinds = collections.Counter()
for f in glob.glob(str(ROOT / "runs" / run / "trials" / name / "nostudy" / "k5" / "*.json")):
    t = json.load(open(f)); q = qs[t["question_id"]]
    ev = q["evidence"] if isinstance(q["evidence"], list) else eval(q["evidence"])
    spans = [(e["path"], e["start_line"], e["end_line"]) for e in ev]
    first = next((m for m in t["messages"] if m["role"] == "assistant"), {})
    actual = search_probe.requested(first)
    sim = []
    for m in PLACE.finditer(first.get("reasoning_content") or ""):
        qual, path, lo, hi = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        cands = (by_qual.get(qual) or by_name.get(qual.split(".")[-1].split("(")[0]) or []) if qual else []
        same = [n for n in cands if n["path"] == path]
        if same: kinds["symbol found in the file it named"] += 1; pick = same[:1]
        elif len(cands) == 1: kinds["symbol found in another file (one definition)"] += 1; pick = cands
        elif cands: kinds["symbol defined in several files, none the one named"] += 1; pick = []
        elif qual: kinds["no such symbol"] += 1; pick = []
        else: kinds["place without a symbol"] += 1; pick = []
        if pick:
            n = pick[0]; sim.append((n["path"], max(1, n["start"] - PAD), min(n["end"], n["start"] + 119) + PAD))
        else:
            sim.append((path, lo, hi) if hi - lo < 150 else (path, lo, lo + 149))  # as recalled, a window of its lines
    lines = lambda ws: sum(min(hi, lo + 199) - lo + 1 for _, lo, hi in ws)
    rows.append((search_probe.shown(spans, actual)[1] / len(spans), lines(actual), len(actual),
                 search_probe.shown(spans, sim)[1] / len(spans), lines(sim), len(sim)))
n = len(rows)
print(f"{run} {name} set {dev}: {n} answers")
print(f"  as read:   evidence shown {statistics.fmean(r[0] for r in rows):.0%} in {statistics.fmean(r[2] for r in rows):.1f} reads, {statistics.fmean(r[1] for r in rows):.0f} lines")
print(f"  named places read where the code defines them: evidence shown {statistics.fmean(r[3] for r in rows):.0%} in {statistics.fmean(r[5] for r in rows):.1f} reads, {statistics.fmean(r[4] for r in rows):.0f} lines")
tot = sum(kinds.values()); print("  places named:", {k: f"{v / tot:.0%}" for k, v in kinds.most_common()})
