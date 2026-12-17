"""Aimed opening moves: for each practice question, which part of the question each deciding place decides.

usage: python -m studybench.train.study_aim <codebase> [--rounds 2] [--effort 0.99] [--concurrency 32] [--limit N]
-> runs/study/<codebase>/{aims.jsonl, calls-aims.jsonl}: {"id", "places": [...], "aspects": [...]} (resumable)

Why (2026-12-05): everything measured on commerce comes back to aim. An adapter's opening move opens half of an
unseen question's deciding files; of two answers to one question the better is the one whose reads showed more of
the deciding code (r = 0.63 within a question, against 0.01 for the length of its thinking); and with the deciding
code handed to it the same adapter scores 80% where it scores 65%. More questions, seven times the described
behaviours with their places, the facts recalled by hand: none moved it. The move itself is made with no reasoning:
its thinking is a list of places ("The code that decides this: `f` in a.py (lines 1-9); ..."), written straight
after the question. An exam question asks several things (a development question rests on ten ranges in three
files), and a list written in one breath names the two or three places the question's wording brings to mind.
Here the teacher (the model with the deciding code in view, at maximum effort) says for each place the move reads
what in the question it decides, in the question's own words; study_set (`aims`) then writes the move's thinking
thing by thing ("how many recent orders come back, and in what order: `f` in a.py (lines 1-9); ..."), so that on
a new question the student goes through what is asked and recalls a place for each.
A clause is kept only if it could be written from the question alone (`fits`): no path, and no code name (a word
with an underscore, a dot or an inner capital, or anything in backquotes) that the question does not use; and, from
the audit of 12-05 (53 clauses read against the source: 4 gave away what only the code tells, 3 of them an
outcome, and one said its place decides nothing), no outcome set against another ("..., not reminder text", "but
not after staging", "instead of"), no run of four words taken from the cited lines that the question does not
have (a docstring's own phrase), and no "nothing"/"none". A clause that is turned away leaves its place bare in
the move (the place is still read: it is the question's evidence). `--refilter` applies the rule to the rows on
file.
"""
import argparse
import asyncio
import collections
import json
import re

from ..practice import model, units
from ..practice.corpus import CORPORA, header
from . import study_exam, study_notes

PROMPT = """{header}

A user of this codebase asked:

<question>
{question}
</question>

An expert answering it opens these places first, in this order:

{places}

Here they are:

{code}

For each place, in the same order, say what in the question it decides: one short clause (at most 15 words) in the \
question's own terms, such as "how many recent orders come back, and in what order" or "what happens when the id is \
unknown". It must be something a person who has read only the question could write down before opening any code: do \
not say what the code does, and use no name, value or message that appears only in the code.

Reply with one JSON object: {{"aspects": ["...", ...]}} holding exactly {n} clauses."""
SCHEMA = {"type": "object", "required": ["aspects"], "properties": {"aspects": {"type": "array"}}}
CODE_NAME = re.compile(r"`[^`]*`|\b\w+[_.]\w+\b|\b[a-z]+[A-Z]\w*\b|/")
OUTCOME = re.compile(r",\s*(but\s+)?not\b|\bbut not\b|\binstead of\b", re.I)
EMPTY = re.compile(r"\s*(nothing|none|irrelevant|n/a)\b", re.I)
WORDS = 22  # a clause longer than this is turned away (15 are asked for)
RUN = 4     # words in a row that a clause may not share with the cited lines unless the question has them too


def places(name: str, spans: list[dict], tidy: bool = True) -> list[tuple[dict, str]]:
    """(span, where it is in words) for the spans an expert's opening move shows, in the order the move names them
    (study_exam.first_turn)."""
    move = study_exam.first_turn(name, spans, tidy=tidy)
    read = [json.loads(c["function"]["arguments"]) for c in move["tool_calls"]]
    shown = [s for s in spans if any(s["path"] == w["path"] and w["start_line"] <= s["start"] <= w["end_line"] for w in read)]
    shown = sorted(shown, key=lambda s: (s["path"], s["start"]))
    return list(zip(shown, (text for _, text in study_exam.located(name, shown))))


def runs_of(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {tuple(words[i:i + RUN]) for i in range(len(words) - RUN + 1)}


def fits(aspect, question: str, cited: str = "") -> bool:
    """Whether the clause could have been written from the question alone (`cited`: the lines of its place)."""
    if not isinstance(aspect, str) or not aspect.strip() or len(aspect.split()) > WORDS:
        return False
    if OUTCOME.search(aspect) or EMPTY.match(aspect) or (runs_of(aspect) & runs_of(cited)) - runs_of(question):
        return False
    return all(m.group(0).strip("`") in question for m in CODE_NAME.finditer(aspect))


def tidy(aspect: str) -> str:
    """A clause as it is written into a move: no closing stop, and no capital on a plain first word."""
    a = aspect.strip().rstrip(".;:").strip()
    return a[:1].lower() + a[1:] if a[:1].isupper() and a[1:2].islower() else a


def lead(aspects: list[str], named: list[str]) -> str:
    """The opening move's thinking, thing by thing."""
    return study_exam.LEAD + "; ".join(f"{tidy(a)}: {p}" if a else p for a, p in zip(aspects, named)) + "."


def aimed(thinking: str, aim: dict) -> str:
    """A move's thinking as study_exam writes it (the lead, then places apart by "; ") with each place the aim
    covers led by what it decides; a place it does not cover (one the teacher looked up besides, or one whose lines
    have changed since) stays as it is, and so does a thinking that is not such a list."""
    if not thinking.startswith(study_exam.LEAD) or not thinking.endswith("."):
        return thinking
    said = {place: tidy(aspect) for place, aspect in zip(aim["places"], aim["aspects"]) if aspect}
    items = thinking[len(study_exam.LEAD):-1].split("; ")
    return study_exam.LEAD + "; ".join(f"{said[i]}: {i}" if i in said else i for i in items) + "."


def cited_lines(name: str, span: dict) -> str:
    return "\n".join(units.lines_of(name, span["path"])[span["start"] - 1:span["end"]])


def refilter(name: str) -> None:
    """Apply `fits` to the rows on file: a clause it turns away is emptied (its place stays bare in the move)."""
    out = study_notes.OUT / name / "aims.jsonl"
    questions = {q["id"]: q for q in map(json.loads, open(study_notes.OUT / name / "questions.jsonl"))}
    rows, counts = [], collections.Counter()
    for r in map(json.loads, out.read_text().splitlines()):
        q = questions[r["id"]]
        where = places(name, q["evidence"])
        if [text for _, text in where] != r["places"]:
            counts["places changed"] += 1
            continue
        got = [x if x and fits(x, q["question"], cited_lines(name, s)) else "" for x, (s, _) in zip(r["aspects"], where)]
        counts.update(rows=1, clauses=len(got), kept=len(got) - got.count(""))
        rows.append({**r, "aspects": got})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[{name}] refiltered: {dict(counts)}", flush=True)


async def study(name: str, a) -> None:
    out = study_notes.OUT / name / "aims.jsonl"
    questions = [q for q in map(json.loads, open(study_notes.OUT / name / "questions.jsonl")) if q.get("round", 1) <= a.rounds]
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    todo = [q for q in questions if q["id"] not in done][:a.limit or None]
    llm, log = model.writer(a.concurrency), model.call_log(out.with_name("calls-aims.jsonl"), "study.aims")
    print(f"[{name}] {len(todo)} questions to aim ({len(done)} done)", flush=True)
    counts = collections.Counter()

    async def one(q: dict):
        where = places(name, q["evidence"])
        if not where:
            counts["no place"] += 1
            return
        code = "\n\n".join(f"{i}. {text}\n```\n" + "\n".join(
            f"{n:5d}  {line}" for n, line in enumerate(units.lines_of(name, s["path"])[max(0, s["start"] - 4):s["end"] + 3],
                                                       max(1, s["start"] - 3))) + "\n```" for i, (s, text) in enumerate(where, 1))
        prompt = PROMPT.format(header=header(name), question=q["question"], n=len(where), code=code,
                               places="\n".join(f"{i}. {text}" for i, (_, text) in enumerate(where, 1)))

        cited = [cited_lines(name, s) for s, _ in where]
        bad = lambda got: [i for i, (x, c) in enumerate(zip(got, cited), 1) if not fits(x, q["question"], c)]  # noqa: E731

        async def check(obj: dict) -> list[str]:
            got = obj["aspects"]
            if len(got) != len(where):
                return [f"{len(got)} clauses for {len(where)} places: give exactly one for each place, in order"]
            return [f"clauses {bad(got)} cannot be written from the question alone or are too long: at most 15 words, in "
                    "the question's own terms; no path, no name or phrase taken from the code that the question does "
                    "not use, and no outcome (say what is asked, not what happens)"] if bad(got) else []
        async with llm.throttle:
            obj, problems = await model.ask(llm, prompt, SCHEMA, check, log, q["id"], rounds=1, effort=a.effort,
                                            reply_now=study_notes.REPLY_NOW)
        if obj is None or len(obj["aspects"]) != len(where):
            counts["failed"] += 1
            return
        got = ["" if i in bad(obj["aspects"]) else x.strip() for i, x in enumerate(obj["aspects"], 1)]
        counts["aimed"] += 1
        counts["clauses"] += len(got)
        counts["turned away"] += got.count("")
        with open(out, "a") as f:
            f.write(json.dumps({"id": q["id"], "places": [text for _, text in where], "aspects": got}) + "\n")
        if counts["aimed"] % 200 == 0:
            print(f"[{name}] {dict(counts)}", flush=True)

    await asyncio.gather(*(one(q) for q in todo))
    print(f"[{name}] AIMS-DONE: {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("--rounds", type=int, default=2, help="the writings of the practice exam that are aimed")
    p.add_argument("--effort", type=float, default=0.99)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (a trial run)")
    p.add_argument("--refilter", action="store_true", help="only apply the keeping rule to the rows on file")
    a = p.parse_args()
    refilter(a.codebase) if a.refilter else asyncio.run(study(a.codebase, a))
