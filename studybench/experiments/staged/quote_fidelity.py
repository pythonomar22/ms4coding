"""What an adapter that quotes the source closed book quotes, against the files (development runs; no model, no grading).

usage: python -m studybench.experiments.staged.quote_fidelity RUN [RUN ...] [--budget direct]
-> over the runs' trials: how many blocks of code the final thinking quotes and how many lines; of the quoted lines,
   the share that are a line of the range the block names, word for word (and, for the rest, of a line anywhere in
   that file); the share of the question's deciding spans that lie at least half inside a quoted range, and inside
   lines quoted word for word; and the judge's score by that last share, where the trials are graded

The blocks are those `sft --code` teaches: a line "path (lines a-b):" and the lines after it, up to the next such
line or the first line that is not code's (a bullet, a blank line followed by prose). The deciding spans are the
development questions' `evidence`: a measurement, never a training signal.
"""
import argparse
import glob
import json
import re
import statistics
from pathlib import Path

from ...config import CODEBASE_DIR, EXAMS, JUDGE, ROOT
from ...judges import judge_dirname

HEAD = re.compile(r"^(\S+) \(lines (\d+)-(\d+)\):\s*$")


def blocks(thinking: str) -> list[tuple[str, int, int, list[str]]]:
    """(path, first line, last line, the lines quoted under it)."""
    out, lines = [], thinking.split("\n")
    i = 0
    while i < len(lines):
        head = HEAD.match(lines[i])
        if not head:
            i += 1
            continue
        want = int(head.group(3)) - int(head.group(2)) + 1
        body, i = [], i + 1
        while i < len(lines) and not HEAD.match(lines[i]) and len(body) < want:
            body.append(lines[i])
            i += 1
        out.append((head.group(1), int(head.group(2)), int(head.group(3)), body))
    return out


def main(a) -> None:
    rows, files, questions = [], {}, {}

    def source(name: str, path: str) -> list[str]:
        if (name, path) not in files:
            p = CODEBASE_DIR / name / path
            files[name, path] = p.read_text(errors="replace").splitlines() if p.is_file() else []
        return files[name, path]

    for run in a.runs:
        grades = ROOT / "runs" / run / "grades" / judge_dirname(JUDGE)
        for f in sorted(glob.glob(str(ROOT / "runs" / run / "trials" / "*" / "nostudy" / a.budget / "*.json"))):
            t = json.loads(Path(f).read_text())
            key = t.get("exam", "test"), t["codebase"]
            if key[0] == "test":
                raise ValueError("development runs only")
            if key not in questions:
                questions[key] = {(q := json.loads(line))["id"]: q for line in open(EXAMS[key[0]] / f"{key[1]}.jsonl")}
            evidence = questions[key][t["question_id"]]["evidence"]
            quoted = blocks(t["messages"][-1].get("reasoning_content") or "")
            exact = near = total = 0
            said: dict[str, set[str]] = {}  # path -> the lines quoted for it, as text
            for path, lo, hi, body in quoted:
                true = source(t["codebase"], path)
                window, anywhere = {l.strip() for l in true[lo - 1:hi]}, {l.strip() for l in true}
                for line in filter(str.strip, body):
                    total += 1
                    exact += line.strip() in window
                    near += line.strip() in anywhere
                    said.setdefault(path, set()).add(line.strip())
            named = verbatim = 0
            for e in evidence:
                span = set(range(e["start_line"], e["end_line"] + 1))
                inside = set().union(*(span & set(range(lo, hi + 1)) for p, lo, hi, _ in quoted if p == e["path"]))
                named += 2 * len(inside) >= len(span)
                # (a deciding line counts when its text is among the lines quoted for its file; blank lines apart)
                written = [l.strip() for l in source(t["codebase"], e["path"])[e["start_line"] - 1:e["end_line"]] if l.strip()]
                verbatim += bool(written) and 2 * sum(l in said.get(e["path"], ()) for l in written) >= len(written)
            g = grades / Path(f).relative_to(ROOT / "runs" / run / "trials")
            rows.append({"blocks": len(quoted), "lines": total, "exact": exact, "near": near,
                         "named": named / len(evidence), "verbatim": verbatim / len(evidence),
                         "tokens": t["calls"][-1]["completion_tokens"],
                         "score": json.loads(g.read_text())["score"] if g.exists() else None})
    mean = statistics.fmean
    lines = sum(r["lines"] for r in rows) or 1
    print(f"{len(rows)} trials | blocks quoted {mean(r['blocks'] for r in rows):.1f}, lines {mean(r['lines'] for r in rows):.0f} "
          f"(answer turn {statistics.median(r['tokens'] for r in rows):,.0f} tokens) | of the quoted lines: a line of the "
          f"named range, word for word {100 * sum(r['exact'] for r in rows) / lines:.0f}%; of that file anywhere "
          f"{100 * sum(r['near'] for r in rows) / lines:.0f}%")
    print(f"   deciding spans at least half inside a named range {100 * mean(r['named'] for r in rows):.0f}%; "
          f"at least half quoted word for word {100 * mean(r['verbatim'] for r in rows):.0f}%")
    graded = [r for r in rows if r["score"] is not None]
    if graded:
        parts = []
        for lo, hi, label in ((0, 0, "none"), (0.0001, 0.4999, "under half"), (0.5, 1, "half or more")):
            b = [r["score"] for r in graded if lo <= r["verbatim"] <= hi]
            parts.append(f"{label}: {mean(b):.1f} ({len(b)})" if b else f"{label}: - (0)")
        print(f"   score {mean(r['score'] for r in graded):.1f} | by deciding spans quoted word for word -> " + "; ".join(parts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--budget", default="direct")
    main(p.parse_args())
