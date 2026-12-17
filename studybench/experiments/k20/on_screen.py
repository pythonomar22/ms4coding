"""What each system has in front of it when it answers a development question, and what it makes of it.

usage: python -m studybench.experiments.k20.on_screen --arm "NAME=runs/a:nostudy,runs/b:nostudy" ... [--budget k20]
-> per arm, over its runs' trials at that budget: calls used, the mix of tools, distinct files read, results that
   fail or come back empty, empty answers, the share of the questions' deciding spans that the reads returned (and
   that reads or grep lines together showed), and, where the trials are graded, the judge's mean score overall and
   by how much of the deciding code was on screen

No model is called and nothing is graded. The deciding spans are the development questions' `evidence`
(evaluation material: a measurement, never a training signal), so this reads development runs only. A span counts
as on screen when at least half its lines are inside what read_file returned (search_probe.returned: the window
shown, not the window asked for); the wider count adds the lines grep printed. Scores by bucket say whether two
systems differ in what they find or in what they write from the same find.
"""
import argparse
import collections
import glob
import json
import re
import statistics
from pathlib import Path

from ...config import EXAMS, JUDGE, ROOT
from ...judges import judge_dirname
from ...train.search_probe import returned, span

GREP_LINE = re.compile(r"^(\S+?):(\d+):")
BUCKETS = ((0.0, 0.0, "none"), (0.0001, 0.4999, "under half"), (0.5, 0.9999, "half or more"), (1.0, 1.0, "all"))


def grep_lines(messages: list[dict]) -> dict[str, set[int]]:
    """path -> the line numbers grep results printed."""
    asked = {c["id"] for m in messages if m["role"] == "assistant" for c in m.get("tool_calls") or []
             if c["function"]["name"] == "grep"}
    out = collections.defaultdict(set)
    for m in messages:
        if m["role"] == "tool" and m.get("tool_call_id") in asked:
            for line in (m.get("content") or "").splitlines():
                hit = GREP_LINE.match(line)
                if hit:
                    out[hit.group(1).removeprefix("./")].add(int(hit.group(2)))
    return out


def on_screen(evidence: list[dict], messages: list[dict]) -> tuple[float, float]:
    """(share of the spans at least half inside the reads, the same counting grep's lines too)."""
    reads, grepped = returned(messages), grep_lines(messages)
    by_read = wide = 0
    for path, lo, hi in map(span, evidence):
        lines = set(range(lo, hi + 1))
        seen = set().union(*(lines & set(range(s, e + 1)) for p, s, e in reads if p == path))
        by_read += 2 * len(seen) >= len(lines)
        wide += 2 * len(seen | (lines & grepped.get(path, set()))) >= len(lines)
    return by_read / len(evidence), wide / len(evidence)


def failing(content: str) -> bool:
    head = (content or "")[:300].lower()
    return any(s in head for s in ("no matches", "no files match", "does not exist", "outside the tracked", "not executed")) \
        or head.startswith("error")


def read(arm: list[tuple[str, str]], budget: str) -> list[dict]:
    """One row a trial: what was done, what was on screen, and the judge's score where there is one."""
    rows, questions = [], {}
    for run, condition in arm:
        grades = ROOT / run / "grades" / judge_dirname(JUDGE)
        for f in sorted(glob.glob(str(ROOT / run / "trials" / "*" / condition / budget / "*.json"))):
            t = json.loads(Path(f).read_text())
            key = t.get("exam", "test"), t["codebase"]
            if key[0] == "test":
                raise ValueError("on_screen reads development runs only: the exams' behaviour is not looked into")
            if key not in questions:
                questions[key] = {(q := json.loads(line))["id"]: q for line in open(EXAMS[key[0]] / f"{key[1]}.jsonl")}
            evidence = questions[key][t["question_id"]].get("evidence") or []
            calls = [c for m in t["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]
            results = [m for m in t["messages"] if m["role"] == "tool"]
            g = grades / Path(f).relative_to(ROOT / run / "trials")
            narrow, wide = on_screen(evidence, t["messages"]) if evidence else (None, None)
            rows.append({"codebase": t["codebase"], "question": t["question_id"], "calls": t["tool_calls"],
                         "kinds": collections.Counter(c["function"]["name"] for c in calls),
                         "files": len({p for p, _, _ in returned(t["messages"])}),
                         "failing": sum(failing(m.get("content")) for m in results), "results": len(results),
                         "empty": not (t["answer"] or "").strip(), "cut": t["calls"][-1]["finish_reason"] == "length",
                         "cost": t["input_tokens"] / 6 + t["output_tokens"], "answer_tokens": t["calls"][-1]["completion_tokens"],
                         "spans": narrow, "spans_wide": wide,
                         "score": json.loads(g.read_text())["score"] if g.exists() else None})
    return rows


def show(name: str, rows: list[dict]) -> str:
    mean = statistics.fmean
    kinds = sum((r["kinds"] for r in rows), collections.Counter())
    n = sum(kinds.values()) or 1
    seen = [r for r in rows if r["spans"] is not None]
    graded = [r for r in seen if r["score"] is not None]
    lines = [f"{name}: {len(rows)} trials | calls {mean(r['calls'] for r in rows):.1f} | read {100 * kinds['read_file'] / n:.0f}% "
             f"grep {100 * kinds['grep'] / n:.0f}% glob {100 * kinds['glob'] / n:.0f}% | distinct files read "
             f"{mean(r['files'] for r in rows):.1f} | failing or empty results {100 * sum(r['failing'] for r in rows) / max(1, sum(r['results'] for r in rows)):.0f}% "
             f"| empty answers {sum(r['empty'] for r in rows)} (cut at the cap {sum(r['cut'] for r in rows)}) | cost {mean(r['cost'] for r in rows):,.0f} "
             f"| answer tokens (median) {statistics.median(r['answer_tokens'] for r in rows):,.0f}",
             f"   deciding spans on screen: by reads {100 * mean(r['spans'] for r in seen):.1f}%, with grep's lines "
             f"{100 * mean(r['spans_wide'] for r in seen):.1f}%"]
    if graded:
        parts = []
        for lo, hi, label in BUCKETS:
            bucket = [r for r in graded if lo <= r["spans_wide"] <= hi]
            parts.append(f"{label}: {mean(r['score'] for r in bucket):.1f} ({len(bucket)})" if bucket else f"{label}: - (0)")
        written = [r for r in graded if not r["empty"]]
        lines.append(f"   score {mean(r['score'] for r in graded):.1f} ({len(graded)} graded; of answers written "
                     f"{mean(r['score'] for r in written):.1f}) | by spans on screen (reads and grep) -> " + "; ".join(parts))
    return "\n".join(lines)


def paired(a: list[dict], b: list[dict]) -> str:
    """The first arm less the second, question by question: score, and spans on screen."""
    def by_question(rows, key):
        out = collections.defaultdict(list)
        for r in rows:
            if r[key] is not None:
                out[r["codebase"], r["question"]].append(r[key])
        return {q: statistics.fmean(v) for q, v in out.items()}
    parts = []
    for key, label, scale in (("score", "score", 1), ("spans_wide", "spans on screen", 100)):
        x, y = by_question(a, key), by_question(b, key)
        both = sorted(set(x) & set(y))
        if both:
            parts.append(f"{label} {scale * statistics.fmean(x[q] - y[q] for q in both):+.1f} over {len(both)} questions")
    # among the questions where the two had as much of the deciding code on screen (within a tenth), the score's gap
    xs, ys, xc, yc = by_question(a, "score"), by_question(b, "score"), by_question(a, "spans_wide"), by_question(b, "spans_wide")
    level = [q for q in set(xs) & set(ys) & set(xc) & set(yc) if abs(xc[q] - yc[q]) <= 0.1]
    if level:
        parts.append(f"score where both saw as much (within a tenth; {len(level)} questions) "
                     f"{statistics.fmean(xs[q] - ys[q] for q in level):+.1f}")
    return "; ".join(parts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, metavar="NAME=run:condition,...")
    p.add_argument("--budget", default="k20")
    a = p.parse_args()
    arms = {}
    for item in a.arm:
        name, runs = item.split("=", 1)
        arms[name] = read([tuple(r.rsplit(":", 1)) for r in runs.split(",")], a.budget)
    for name, rows in arms.items():
        print(show(name, rows))
    names = list(arms)
    for other in names[1:]:
        print(f"{names[0]} less {other}: {paired(arms[names[0]], arms[other])}")
