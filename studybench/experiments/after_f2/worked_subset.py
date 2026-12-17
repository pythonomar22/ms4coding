"""The control for a derived recipe: the worked answers of exactly the rows a derived file is studied for, so that
`sft --worked --derived <out> --moves` studies the same questions' final turns in their worked form and every other
worked answer as far as its opening move. Against recitation it shows what fewer final turns cost; against the
derived recipe, what the derived form costs. No model.

usage: python -m studybench.experiments.after_f2.worked_subset <codebase> <derived label> <out label> [--settled]
-> runs/study/<codebase>/<out label>.jsonl
"""
import argparse
import json

from ...train import study_forward
from ...train.study_exam import OUT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("derived", help="label of the derived file, e.g. forward-fit")
    p.add_argument("out", help="label of the file to write, e.g. worked-303")
    p.add_argument("--settled", action="store_true", help="as sft --settled: leave out rows whose thinking leaves a "
                   "value to the program")
    a = p.parse_args()
    folder = OUT / a.codebase
    lines = lambda r: "\n".join((r["messages"][-1].get("reasoning_content") or "").splitlines()[1:-2])  # noqa: E731
    keys = {(r["id"], r["sample"]) for r in map(json.loads, open(folder / f"{a.derived}.jsonl")) if r["runs"]
            and not (a.settled and study_forward.DEFERS.search(lines(r)))}
    rows = [r for r in map(json.loads, open(folder / "worked.jsonl")) if (r["id"], r["sample"]) in keys and r["runs"]]
    (folder / f"{a.out}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[{a.codebase}] {len(rows)} worked rows of the {len(keys)} that {a.derived} is studied for -> {a.out}.jsonl")
