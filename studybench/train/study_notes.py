"""Study notes: Inkling 2 Mini reads every unit of a codebase and writes down what an expert must know about it.

usage: python -m studybench.train.study_notes <codebase> [--limit N] [--effort 0.5] [--concurrency 512]
-> runs/study/<codebase>/{notes.jsonl, calls.jsonl}

One call per source unit (practice/units.py: a file, cut at definitions into at most 400 lines; tests excluded), the
unit's code in view. The reply is a summary and a list of facts, each with the definition and lines it is about, the
behaviour stated exactly, and the same thing asked twice: as a user would ask it (no code names) and as a direct
technical question. Unlike the catalog's facts (practice/catalog.py) these are not run or mutation-tested: they cost
one call per unit instead of a probe per decision, so they cover the whole codebase, happy paths and wiring included.
A fact is kept only if its definition and lines are really in the unit and its user-voiced question names no code.
Units are taken most-referenced file first, so --limit N studies the code the rest of the codebase leans on most.
Resumable: units already in notes.jsonl are skipped.
"""
import argparse
import asyncio
import collections
import json
import re

from ..config import ROOT
from ..practice import graph, model, units
from ..practice.corpus import CORPORA, header

OUT = ROOT / "runs" / "study"
PER_LINES = 25      # one fact per this many lines of the unit ...
FACTS = (4, 12)     # ... within these bounds
PROMPT = """{header}

You are studying this codebase to become an expert on it. Later you will answer hard questions from its users, \
without the code in front of you. Below is one piece of its source: `{path}`, lines {start}-{end}.

```
{code}
```

Write your study notes for this piece as one JSON object:
{{"summary": "...", "facts": [{{"symbol": "...", "start_line": 0, "end_line": 0, "fact": "...", "situation": "...", \
"question": "..."}}, ...]}}

- "summary": two or three sentences on what this code is for and how the rest of the codebase uses it.
- "facts": the {n} things an expert must know about how this code behaves, the ones nobody could guess: what each \
entry point does with its inputs, defaults and what overrides them, the order things happen in, limits, which error \
is raised when and with what message, what comes back for empty or missing input, what is cached, copied or shared, \
side effects. One behaviour per fact, from different parts of the piece.
  - "symbol": the function, class or method the fact is about, as named in the code (e.g. `Ledger.stage`).
  - "start_line", "end_line": the lines that decide it.
  - "fact": the behaviour, stated exactly in one to three sentences, with the real names, values and messages. \
Check it against the code first and write only the conclusion: no hedging, no second thoughts.
  - "situation": the same thing as a user, operator or integrator of the product would ask it, in the first person \
("I set ... and I see ..."): what they did, what they saw or expected, ending in a question. Two to four sentences. \
No file, function, class or variable names: describe the behaviour.
  - "question": a direct technical question about it that names the code.
State only what the code shown establishes; do not guess about code you cannot see."""
SCHEMA = {"type": "object", "required": ["summary", "facts"],
          "properties": {"summary": {"type": "string"}, "facts": {"type": "array"}}}
KEYS = ("symbol", "start_line", "end_line", "fact", "situation", "question")
REPLY_NOW = "\n\nNo tools are available: reply now with the JSON object only."


def ordered(name: str) -> list[dict]:
    """The codebase's non-test units, most-referenced file first (ties by path)."""
    G = graph.load(name)
    path_of = {key: node["path"] for key, node in G["nodes"].items()}
    referrers = collections.defaultdict(set)
    for kind, edges in G["edges"].items():
        if kind == "contains":
            continue
        for source, target, *_ in edges:
            if source in path_of and target in path_of and path_of[source] != path_of[target]:
                referrers[path_of[target]].add(path_of[source])
    rows = [u for u in map(json.loads, CORPORA[name].out("units.jsonl").read_text().splitlines()) if not u["test"]]
    return sorted(rows, key=lambda u: (-len(referrers[u["path"]]), u["path"], u["lines"][0]))


def kept(unit: dict, code: str, fact: dict, names: str = "") -> dict | None:
    """The fact, cleaned, or None when it does not check out against the unit. `names`: further text in which its
    symbol may be found (study_dense.py: the definitions around the unit, which may start above it)."""
    if not isinstance(fact, dict) or not all(isinstance(fact.get(k), str) and fact[k].strip() for k in KEYS if "line" not in k):
        return None
    try:
        start, end = int(fact["start_line"]), int(fact["end_line"])
    except (KeyError, TypeError, ValueError):
        return None
    lo, hi = unit["lines"]
    leaf = fact["symbol"].strip("`() ").rsplit(".", 1)[-1]
    if not (lo <= start <= end <= hi) or not leaf or not re.search(rf"\b{re.escape(leaf)}\b", code + "\n" + names):
        return None
    stem = unit["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
    named = [w for w in (leaf, stem) if re.search(r"[_.]|[a-z][A-Z]", w) and re.search(rf"\b{re.escape(w)}\b", fact["situation"])]
    if named or unit["path"] in fact["situation"]:
        return None  # the user-voiced question gives the location away
    return {"symbol": fact["symbol"].strip("`() "), "start": start, "end": end,
            **{k: fact[k].strip() for k in ("fact", "situation", "question")}}


async def study(name: str, limit: int, effort: float, concurrency: int) -> None:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    todo = ordered(name)[:limit or None]
    done = {json.loads(line)["unit"] for line in open(out / "notes.jsonl")} if (out / "notes.jsonl").exists() else set()
    todo = [u for u in todo if u["id"] not in done]
    llm, log = model.writer(concurrency), model.call_log(out / "calls.jsonl", "study.notes")
    print(f"[{name}] {len(todo)} units to study ({len(done)} done)", flush=True)
    counts = collections.Counter()

    async def one(unit: dict):
        lo, hi = unit["lines"]
        lines = units.lines_of(name, unit["path"])[lo - 1:hi]
        code = "\n".join(f"{lo + i:5d}  {line}" for i, line in enumerate(lines))
        n = max(FACTS[0], min(FACTS[1], len(lines) // PER_LINES))
        prompt = PROMPT.format(header=header(name), path=unit["path"], start=lo, end=hi, code=code, n=n)

        async def check(obj: dict) -> list[str]:
            good = [f for f in map(lambda f: kept(unit, code, f), obj["facts"]) if f]
            return [] if len(good) >= min(3, n) else [
                f"only {len(good)} of the facts are usable: each needs every key, a symbol and lines that are in the "
                "code shown, and a situation that names no file, function, class or variable"]
        async with llm.throttle:
            obj, problems = await model.ask(llm, prompt, SCHEMA, check, log, unit["id"], rounds=1, effort=effort,
                                            reply_now=REPLY_NOW)
        if obj is None or problems:
            counts["failed"] += 1
            return
        facts = [f for f in map(lambda f: kept(unit, code, f), obj["facts"]) if f]
        counts["units"] += 1
        counts["facts"] += len(facts)
        counts["dropped"] += len(obj["facts"]) - len(facts)
        with open(out / "notes.jsonl", "a") as f:
            f.write(json.dumps({"unit": unit["id"], "path": unit["path"], "lines": unit["lines"],
                                "summary": obj["summary"].strip(), "facts": facts}) + "\n")
        if counts["units"] % 50 == 0:
            print(f"[{name}] {counts['units']} units, {counts['facts']} facts kept, {counts['dropped']} dropped, "
                  f"{counts['failed']} units failed", flush=True)

    await asyncio.gather(*(one(u) for u in todo))
    print(f"[{name}] done: {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("--limit", type=int, default=0, help="study only the N most-referenced units (0: all)")
    p.add_argument("--effort", type=float, default=0.5)
    p.add_argument("--concurrency", type=int, default=512)
    a = p.parse_args()
    asyncio.run(study(a.codebase, a.limit, a.effort, a.concurrency))
