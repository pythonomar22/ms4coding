"""Dense study notes: Inkling 2 Mini goes through every unit of a codebase a window at a time and writes down each
behaviour of the window as one short fact.

usage: python -m studybench.train.study_dense <codebase> [--window 60] [--per-lines 6] [--effort 0.99]
           [--concurrency 32] [--limit N]
-> runs/study/<codebase>/{notes-dense-raw.jsonl, notes-dense.jsonl, calls-dense.jsonl} (one row a window, in the
   form of notes.jsonl: the facts as written and checked against the unit, and those of them that are studied)

Why (2026-12-05): a studied adapter recites its notes word for word at closed book, and a development claim earns
twice the credit when a fact about its lines was recited; with the right facts recalled for it, by hand, the
closed-book score rises 6.8 points and the five-call score 3.3. But study_notes.py writes one fact for 25 lines (788
for commerce's 22,953), a summary of 17 lines each, where an exam claim is one precise behaviour of ten: a question
has six or seven facts about its ten deciding places. Here the unit is in view as before and the facts are asked for
one window of it at a time (cut where a definition starts, at most `--window` lines), one for every `--per-lines`
lines, each a single behaviour in a sentence: short enough that a dozen can be recalled in the tokens six cost now.
A fact is kept on study_notes.py's terms (its definition and lines are in the unit, its user-voiced question names
no code) and on three more that the audit of 12-05 asked for (`fit`; 67 facts read against the source, 63 held, and
three of the four that did not were true only of the window they were written from): it does not speak of the
window ("this range", "the excerpt", "line 42"), it does not cite the last lines of a window that ends inside a
function (what follows the cut was not weighed: "the item is skipped" with an `elif` two lines on), and its lines
are not import lines alone. A way of asking that names line numbers is left out (the fact stays). The facts as
written are kept in notes-dense-raw.jsonl and `fit` makes notes-dense.jsonl from them, when a run ends and with
`--refilter`, so a rule can change without the notes being written again. (A first form of the third rule also
dropped facts whose lines are comments or docstrings alone, 84 of commerce's: they state what the authors say
the code is for, which an expert knows, and in OpenBot's commented files they were most of some windows.)
A fact whose symbol is not a name in the code takes the name of the innermost definition around its lines
(`named`): inside a long function (a file of route handlers, 60 lines at a time) the model labels a fact with
what the lines do ("POST /sessions"), and study_notes.py's rule then turned away every fact of such a window
(OpenBot's first run: 75 of 270 replies left with two usable facts or none, 45 of them in one file). Such a
definition may start above the unit shown, so its name counts as in the code (study_notes.kept's `names`).
Resumable: windows already written are skipped.
"""
import argparse
import asyncio
import collections
import json
import re

from ..practice import graph, model, units
from ..practice.corpus import CORPORA, header
from . import study_notes

PROMPT = """{header}

You are studying this codebase to become an expert on it. Later you will answer hard questions from its users, \
without the code in front of you. Below is one piece of its source: `{path}`, lines {start}-{end}.

```
{code}
```

Write your study notes for lines {a}-{b} of it (the rest is there so that you can follow them) as one JSON object:
{{"facts": [{{"symbol": "...", "start_line": 0, "end_line": 0, "fact": "...", "situation": "...", "question": "..."}}, ...]}}
{cut}
- "facts": every behaviour of lines {a}-{b} that a question could turn on, at least {n} of them. Go through the lines \
in order and leave nothing out: what each function or method returns or does for each kind of input, every branch \
and the condition that takes it, every default and what overrides it, the order things happen in, every limit and \
constant with its value, every error with when it is raised and its message, what comes back for empty or missing \
input, what is cached, copied, changed in place or shared, side effects, and what is called in other code and with \
what. One behaviour per fact: a second behaviour is a second fact.
  - "symbol": the function, class or method the fact is about, as named in the code (e.g. `Ledger.stage`).
  - "start_line", "end_line": the lines that decide it.
  - "fact": the behaviour in one sentence (two at most), exact, with the real names, values and messages: the \
condition and what happens. Check it against the code first and write only the conclusion: no hedging.
  - "situation": the same thing as a user, operator or integrator of the product would ask it, in the first person \
("I set ... and I see ..."): what they did, what they saw or expected, ending in a question. Two or three sentences. \
No file, function, class or variable names: describe the behaviour.
  - "question": a direct technical question about it that names the code.
State only what the code shown establishes; do not guess about code you cannot see."""
CUT = ("\nLine {b} is inside `{qual}`, which goes on to line {end}: weigh what follows before you say what it does or "
       "does not do, and leave its later lines to their own notes.\n")
SCHEMA = {"type": "object", "required": ["facts"], "properties": {"facts": {"type": "array"}}}
FACTS = (3, 14)  # facts asked of a window, at least and at most
SHORT = 10       # a unit's last window under this many lines is joined to the one before
EDGE = 3         # a fact citing the last lines of a window cut inside a function, as near its end as this, is dropped
SCOPED = re.compile(r"\b(this|these|the provided|the shown|the given|the above) (range|region|excerpt|window|lines|"
                    r"snippet|piece|block)\b|\bexcerpt\b|\bbeyond these lines\b|\bfor later use\b|"
                    r"\bthe line (above|below)\b|\blines? \d+", re.I)
CITED = re.compile(r"\s*\((?:at |on |see )?lines? \d+(?:\s*(?:[-–]|to|and)\s*\d+)?\)", re.I)
IMPORT = re.compile(r"\s*(import\b|from\s+\S+\s+import\b|export\s+(\*|\{)|__all__\b)")
COMMENT = re.compile(r"\s*(#|//|/\*|\*)")


def windows(lo: int, hi: int, starts: list[int], most: int) -> list[tuple[int, int]]:
    """Line ranges covering lo..hi of at most `most` lines (a little over for a unit's last), cut where a definition starts when one does within the
    next `most` lines (the last such line, as units.chunks cuts a file) and after `most` lines when none does (a
    long definition or table is studied in several windows; the unit stays in view)."""
    out, start, cuts = [], lo, sorted(s for s in set(starts) if lo < s <= hi)
    while hi - start + 1 > most:
        fits = [c for c in cuts if start < c <= start + most]
        cut = fits[-1] if fits else start + most
        out.append((start, cut - 1))
        start = cut
    out.append((start, hi))
    if len(out) > 1 and hi - start + 1 < SHORT:  # a few last lines go with the window before them
        out[-2:] = [(out[-2][0], hi)]
    return out


def imports_only(lines: list[str]) -> bool:
    """Whether these source lines are import lines (and re-exports), with nothing but blank lines and comments
    between them."""
    closer, seen = "", False
    for line in lines:
        s = line.strip()
        if closer:  # in a parenthesised or braced import
            closer = "" if closer in s else closer
        elif not s or COMMENT.match(line):
            continue
        elif IMPORT.match(line):
            seen, closer = True, ")" if "(" in s and ")" not in s else "}" if "{" in s and "}" not in s else ""
        else:
            return False
    return seen


def fit(fact: dict, source: list[str], window: tuple[int, int], cut_inside: bool) -> dict | None:
    """The fact as it is studied, or None (see the module's text). `source`: the file's lines; `cut_inside`: the
    window's last line is inside a function that goes on after it."""
    text = CITED.sub("", fact["fact"]).strip()
    if SCOPED.search(text) or (cut_inside and fact["end"] > window[1] - EDGE) \
            or imports_only(source[fact["start"] - 1:fact["end"]]):
        return None
    ways = {k: "" if SCOPED.search(CITED.sub("", fact[k])) else CITED.sub("", fact[k]).strip() for k in ("situation", "question")}
    return {**fact, "fact": text, **ways} if any(ways.values()) else None


def named(fact, code: str, G: dict, path: str):
    """The fact with its symbol made a name of the code: its own when that is one, else the innermost definition
    around its first line (unchanged when there is none, or the fact is malformed: study_notes.kept decides)."""
    try:
        leaf, line = fact["symbol"].strip("`() ").rsplit(".", 1)[-1], int(fact["start_line"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return fact
    if leaf and re.search(rf"\b{re.escape(leaf)}\b", code):
        return fact
    around = [n for n in G["nodes"].values() if n["path"] == path and n["kind"] != "file" and n["start"] <= line <= n["end"]]
    return {**fact, "symbol": max(around, key=lambda n: n["start"])["qual"]} if around else fact


def inside_function(G: dict, path: str, line: int) -> dict | None:
    """The innermost function or method of the file that starts at or before `line` and ends after it."""
    over = [n for n in G["nodes"].values() if n["path"] == path and n["kind"] in ("function", "method")
            and n["start"] <= line < n["end"]]
    return max(over, key=lambda n: n["start"]) if over else None


def refilter(name: str) -> None:
    """notes-dense.jsonl from notes-dense-raw.jsonl: the facts that `fit` keeps."""
    raw = study_notes.OUT / name / "notes-dense-raw.jsonl"
    G, rows, counts = graph.load(name), [], collections.Counter()
    for row in map(json.loads, raw.read_text().splitlines()):
        source, window = units.lines_of(name, row["path"]), tuple(row["lines"])
        cut = bool(inside_function(G, row["path"], window[1]))
        kept = [f for f in (fit(f, source, window, cut) for f in row["facts"]) if f]
        counts.update(facts=len(row["facts"]), kept=len(kept), **{f"without a {k}": sum(not f[k] for f in kept) for k in ("situation", "question")})
        rows.append({**row, "facts": kept})
    raw.with_name("notes-dense.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[{name}] refiltered: {dict(counts)}", flush=True)


async def study(name: str, a) -> None:
    out = study_notes.OUT / name / "notes-dense-raw.jsonl"
    G = graph.load(name)
    starts = collections.defaultdict(list)
    for n in G["nodes"].values():
        if n["kind"] != "file":
            starts[n["path"]].append(n["start"])
    todo = [(u, w) for u in study_notes.ordered(name) for w in windows(*u["lines"], starts[u["path"]], a.window)]
    done = {json.loads(line)["unit"] for line in open(out)} if out.exists() else set()
    todo = [(u, w) for u, w in todo if f"{u['path']}:{w[0]}-{w[1]}" not in done][:a.limit or None]
    llm, log = model.writer(a.concurrency), model.call_log(out.with_name("calls-dense.jsonl"), "study.dense")
    print(f"[{name}] {len(todo)} windows to study ({len(done)} done)", flush=True)
    counts = collections.Counter()

    async def one(unit: dict, window: tuple[int, int]):
        (lo, hi), (wa, wb) = unit["lines"], window
        code = "\n".join(f"{lo + i:5d}  {line}" for i, line in enumerate(units.lines_of(name, unit["path"])[lo - 1:hi]))
        n = max(FACTS[0], min(FACTS[1], (wb - wa + 1) // a.per_lines))
        cut = inside_function(G, unit["path"], wb)
        prompt = PROMPT.format(header=header(name), path=unit["path"], start=lo, end=hi, code=code, a=wa, b=wb, n=n,
                               cut=CUT.format(b=wb, qual=cut["qual"], end=cut["end"]) if cut else "")
        around = "\n".join(n["qual"] for n in G["nodes"].values()  # a definition may start above the unit shown
                           if n["path"] == unit["path"] and n["kind"] != "file" and n["start"] <= hi and lo <= n["end"])
        good = lambda obj: [f for f in (study_notes.kept(unit, code, named(f, code, G, unit["path"]), around) for f in obj["facts"])  # noqa: E731
                            if f and wa - 3 <= f["start"] and f["end"] <= wb + 3]

        async def check(obj: dict) -> list[str]:
            return [] if len(good(obj)) >= min(3, n) else [
                f"only {len(good(obj))} of the facts are usable: each needs every key, a symbol that is in the code "
                f"shown, lines inside {wa}-{wb}, and a situation that names no file, function, class or variable"]
        async with llm.throttle:
            obj, problems = await model.ask(llm, prompt, SCHEMA, check, log, f"{unit['path']}:{wa}-{wb}", rounds=1,
                                            effort=a.effort, reply_now=study_notes.REPLY_NOW)
        if obj is None or problems:
            counts["failed"] += 1
            return
        facts = good(obj)
        counts["windows"] += 1
        counts["facts"] += len(facts)
        counts["dropped"] += len(obj["facts"]) - len(facts)
        with open(out, "a") as f:
            f.write(json.dumps({"unit": f"{unit['path']}:{wa}-{wb}", "of": unit["id"], "path": unit["path"],
                                "lines": [wa, wb], "facts": facts}) + "\n")
        if counts["windows"] % 50 == 0:
            print(f"[{name}] {counts['windows']} windows, {counts['facts']} facts kept, {counts['dropped']} dropped, "
                  f"{counts['failed']} windows failed", flush=True)

    await asyncio.gather(*(one(u, w) for u, w in todo))
    refilter(name)
    print(f"[{name}] DENSE-DONE: {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("--window", type=int, default=60, help="lines of a unit studied at a time, at most")
    p.add_argument("--per-lines", type=int, default=6, help="one fact asked for this many lines of the window")
    p.add_argument("--effort", type=float, default=0.99)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="only the first N windows (a trial run)")
    p.add_argument("--refilter", action="store_true", help="only make notes-dense.jsonl again from the facts as written")
    a = p.parse_args()
    refilter(a.codebase) if a.refilter else asyncio.run(study(a.codebase, a))
