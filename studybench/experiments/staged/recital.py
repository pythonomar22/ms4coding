"""Diagnostic (development sets, measuring only; 2026-12-05, kept on 12-06): what does a studied adapter recite when
it answers closed book? Each "- fact" line of its thinking is matched to the nearest studied note
(runs/study/<codebase>/notes.jsonl): is it one, word for word; is that note about the lines that decide the
question; and where does the thinking's first line point.

usage: python -m studybench.experiments.staged.recital <codebase> <run dir name> [<run dir name> ...]
-> one line a measure, over the runs' closed-book trials (no grading is read)

Why it stayed: the share recited word for word is what a lower sampling temperature raises (commerce, five epochs:
65% at 1.0, 78% at 0.3) and what more training raises (OpenBot: 17%, 49%, 75% after one, two, three epochs), in
step with the closed-book score both times, while where the recital points does not move. It costs no grading, so
it is the monitor for anything meant to make the notes better known.
"""
import collections, difflib, glob, json, re, statistics as st, sys
cb, runs = sys.argv[1], sys.argv[2:]  # run from the repository root
facts = [dict(f, path=n["path"]) for n in map(json.loads, open(f"runs/study/{cb}/notes.jsonl")) for f in n["facts"]]
words = lambda s: set(re.findall(r"[A-Za-z_][A-Za-z_0-9]+", s.lower()))
fw = [words(f["fact"]) for f in facts]
qs = {(q := json.loads(l))["id"]: q for d in "ab" for l in open(f"devsets/{d}/{cb}.jsonl")}
def near(text):
    w = words(text); best = max(range(len(facts)), key=lambda i: len(w & fw[i]) / max(1, len(w | fw[i])))
    return best, difflib.SequenceMatcher(None, text.strip(), facts[best]["fact"].strip()).ratio()
rows = collections.defaultdict(list)
for run in runs:
    for f in glob.glob(f"runs/{run}/trials/{cb}/nostudy/direct/*.json"):
        t = json.load(open(f)); q = qs[t["question_id"]]; th = t["messages"][-1].get("reasoning_content") or ""
        ev = [dict(e, start=e["start_line"], end=e["end_line"]) for e in q["evidence"]]; files = {e["path"] for e in ev}
        lead = th.split("\n", 1)[0]
        named = set(re.findall(r"[\w./-]+\.(?:py|ts|tsx|js|json|md|toml|yaml|yml)", lead))
        rows["lead names a deciding file"].append(bool(named & files)); rows["deciding files named in the lead"].append(len(named & files) / len(files))
        rows["files named in the lead"].append(len(named)); rows["of them deciding"].append(len(named & files) / len(named) if named else 0)
        bullets = re.findall(r"^- (.+)$", th, re.M)
        rows["facts recited"].append(len(bullets))
        hit = 0
        for b in bullets:
            body = b.split(": ", 1)[-1]; i, r = near(body); f = facts[i]
            rows["recited fact is a studied one, word for word (ratio>=0.9)"].append(r >= .9); rows["... roughly (>=0.6)"].append(r >= .6)
            if r >= .6:
                on = any(e["path"] == f["path"] and not (e["end"] < f["start"] or f["end"] < e["start"]) for e in ev)
                rows["a studied fact recited is about deciding lines"].append(on); hit += on
                rows["... about a deciding file"].append(f["path"] in files)
        rows["answers reciting at least one fact about deciding lines"].append(hit > 0)
        cover = [any(f["path"] == e["path"] and not (e["end"] < f["start"] or f["end"] < e["start"]) for f in facts) for e in ev]
        rows["evidence spans some studied fact is about"].append(sum(cover) / len(cover))
        rows["thinking characters after the recital"].append(len(th.split("\n- ")[-1].split("\n", 1)[-1]) if bullets else len(th))
print(cb, runs, len(rows["facts recited"]), "closed-book answers")
for k, v in rows.items():
    print(f"  {k}: {st.mean(v):.2f}" if max(v) > 1 else f"  {k}: {st.mean(v):.0%}")
