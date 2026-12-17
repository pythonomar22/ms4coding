"""Retrieve short passages from the existing 50-call cheatsheet."""

import json
import re
import time

from ..config import CODEBASES, ROOT
from . import agreement, practice_memory
from ..train import dependence, render

LIMIT = 200


def token_count(text):
    return len(render.TOKENIZER.encode_ordinary(text))


def passages(text):
    # Split long lines only where required. Keep original line breaks inside each passage.
    def units():
        for line in text.splitlines(keepends=True):
            if token_count(line) <= LIMIT:
                yield line
                continue
            for word in re.findall(r"\S+\s*|\s+", line):
                while token_count(word) > LIMIT:
                    hi = min(len(word), LIMIT)
                    while token_count(word[:hi]) > LIMIT:
                        hi //= 2
                    yield word[:hi]
                    word = word[hi:]
                yield word

    result, part = [], ""
    for unit in units():
        if part.strip() and token_count(part + unit) > LIMIT:
            result.append(part.strip())
            part = ""
        part = (part + unit) if part.strip() else unit.lstrip()
    if part.strip():
        result.append(part.strip())
    if (
        "".join("".join(result).split()) != "".join(text.split())
        or any(token_count(s) > LIMIT for s in result)
        or len(result) < 2
    ):
        raise ValueError("Invalid partition of the original cheatsheet")
    return {f"passage-{i:04}": {"stem": s} for i, s in enumerate(result)}


def sheets(name, tasks, shuffled=False):
    saved = ROOT / "runs/direct-k5/cheatsheets"
    text = (saved / (name + ".md")).read_text()
    study = json.loads((saved / (name + ".json")).read_text())
    if (
        study["commit"] != CODEBASES[name].commit
        or text.strip() != study["answer"].strip()
    ):
        raise ValueError("The archived study and full sheet differ")
    bank = passages(text)
    timing, assignments = {}, {}
    for task in tasks:
        begin = time.perf_counter_ns()
        assignments[task.id] = practice_memory.retrieve(bank, task.question)
        timing[task.id] = time.perf_counter_ns() - begin
    if shuffled:
        order = sorted(
            assignments, key=lambda k: (agreement.seed("memory-placebo-v1", name, k), k)
        )
        assignments = {
            k: assignments[order[(i + 1) % len(order)]] for i, k in enumerate(order)
        }
    notes, manifest = {}, {}
    for k, indices in assignments.items():
        notes[k] = "\n\n".join(bank[ix]["stem"] for ix in indices)
        manifest[k] = {
            "records": indices,
            "sheet_sha256": dependence.digest(notes[k]),
            "visible_tokens": token_count(notes[k]),
        }
    return notes, manifest, timing, dependence.digest(text)
