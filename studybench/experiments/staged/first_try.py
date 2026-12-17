"""The verified answers generated on 2026-12-05 that are fit to study, as a file of their own.

usage: python -m studybench.experiments.staged.first_try <codebase> [--source worked-more.jsonl] [--old worked.jsonl]
           [--out worked-first.jsonl]
-> runs/study/<codebase>/worked-first.jsonl (then: study_work --annotate --out worked-first.jsonl, sft --answers-file)

A reader of twelve of the new rows against the source (NOTES.md, 12-05) found the sandbox's pass not enough: two
write-ups contradicted the code, and what was wrong sat mostly in rows that had needed a repair (four of seven,
against one of five that passed at once): comments left from the repair, a `try` around the repository's own calls
that always falls back to a stand-in. So of the rows `source` has and `old` has not, one is kept when its program
ran and passed at the first try and has no `except` that catches whatever comes (bare, or ImportError, TypeError,
AttributeError, NameError, Exception: the fallback by trial; an `except` that names the repository's own error,
to assert it was raised, stays). The rule is the pipeline's own: no model reads the rows.
"""
import argparse
import collections
import json
import re

from ...train.study_exam import OUT

FALLBACK = re.compile(r"^[ \t]*except\s*(?:\(?\s*(?:ImportError|ModuleNotFoundError|TypeError|AttributeError|NameError|"
                      r"Exception|BaseException)\b[^:\n]*)?:", re.M)


def fit(row: dict) -> str:
    """Why a row is not kept ('' when it is)."""
    if not row["runs"]:
        return "the program did not pass"
    if row.get("repairs"):
        return "the program needed a repair"
    if FALLBACK.search(row.get("program") or ""):
        return "an except that catches whatever comes"
    return ""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--source", default="worked-more.jsonl")
    p.add_argument("--old", default="worked.jsonl")
    p.add_argument("--out", default="worked-first.jsonl")
    a = p.parse_args()
    folder = OUT / a.codebase
    old = {(r["id"], r["sample"]) for r in map(json.loads, open(folder / a.old))}
    new = [r for r in map(json.loads, open(folder / a.source)) if (r["id"], r["sample"]) not in old]
    why = collections.Counter(fit(r) or "kept" for r in new)
    kept = [r for r in new if not fit(r)]
    (folder / a.out).write_text("".join(json.dumps(r) + "\n" for r in kept))
    print(f"{len(new)} new rows: {dict(why.most_common())}; {len(kept)} rows on {len({r['id'] for r in kept})} questions -> {folder / a.out}")
