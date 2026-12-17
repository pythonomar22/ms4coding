"""A map of the codebase from the model's own study notes, to be put in the prompt as the cheatsheet is.

usage: python -m studybench.experiments.notebook.study_map <codebase> RUN [RUN ...]
-> runs/<RUN>/cheatsheets/<codebase>.{json,md}: one line a studied unit: its path and lines, the first sentence
   of the model's summary of it, and the names its notes are about. `run.py --conditions cheatsheet` then gives
   it to the model at the head of every question ("You studied this repository earlier and wrote these notes").

The user's question of 12-10: would a map the system has at test time raise accuracy? Nothing but the notes the
model wrote is in it. It is as long as the study is wide (commerce 11,000 tokens, OpenBot 22,000), which is paid on
every call.
"""
import json
import re
import sys

from ...config import CODEBASES, ROOT


def study_map(name: str) -> str:
    notes = sorted(map(json.loads, open(ROOT / "runs" / "study" / name / "notes.jsonl")),
                   key=lambda n: (n["path"], n["lines"][0]))
    lines = []
    for n in notes:
        first = re.split(r"(?<=[.!?])\s", n["summary"].strip(), maxsplit=1)[0]
        names = ", ".join(dict.fromkeys(f["symbol"] for f in n["facts"] if f.get("symbol")))
        lines.append(f"{n['path']} ({n['lines'][0]}-{n['lines'][1]}): {first}" + (f" [{names}]" if names else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    name, runs = sys.argv[1], sys.argv[2:]
    text = study_map(name)
    for run in runs:
        folder = ROOT / "runs" / run / "cheatsheets"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(json.dumps({"answer": text, "codebase": name, "commit": CODEBASES[name].commit,
                                                         "source": "study_map: the notes' summaries"}))
        (folder / f"{name}.md").write_text(text)
    print(f"{name}: {len(text):,} characters in {text.count(chr(10)) + 1} lines -> {', '.join(runs)}")
