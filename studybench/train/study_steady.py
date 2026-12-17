"""The student's own answers at a low temperature, to be studied so that it answers that way at the exam's own.

usage: python -m studybench.train.study_steady <codebase> --model tinker://<sampler> --label NAME [--rounds 3,5,6]
           [--questions 1200] [--temperature 0.3] [--budgets 0,5] [--concurrency 32] [--seed 0]
-> runs/study/<codebase>/steady-<label>.jsonl (resumable): {"id", "budget", "temperature", "kept", "why",
   "messages"} (`sft --steady <label>` studies the kept rows as `exam-steady`)

Why (2026-12-06): the exam samples at temperature 1.0, and a recitation adapter loses seven to nine points to that
draw at both budgets on both development codebases (commerce: 39.2% closed book and 57.2% at k5 at temperature 0.3,
against 32.0% and 50.5%; lower is better down to 0.0). The same setting ruins whatever reasons at length (the
unstudied model, the cheatsheet arm, stage 3's adapter: their thinking loops), so as an evaluation setting it
would have to be each system's own. Studied instead, it needs no setting: the adapter answers practice questions
it has not studied at a low temperature, closed book and with tools, and studies those answers; a policy trained
toward its own low-temperature samples is, at temperature 1.0, nearer to what it was at the low one. Nothing is
added to what it knows and no label is used: it is the student's own answer, taken where it is steadiest.
A row is kept when the episode ended with an answer (not cut, not failed) and the answer's program keeps the
practice rules (study_exam.fault: it runs, or fails only when run; an interpreter's check). Of the kept rows one
is studied when it is `fit`: no line said five times over (a low temperature's own failure is the loop), no talk
of the budget, no thinking past LONG characters, with tools at most the budget's calls and none that came back
an error, and no word of a way round the practice rules (TRICK) in what it wrote. The whole conversation is
studied (closed book: the thinking and the answer; with tools: the moves and the answer).
Nothing but Inkling 2 Mini writes anything.
"""
import argparse
import asyncio
import collections
import json
import random
import re

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..tools import SCHEMAS
from . import episode, study_exam, study_search

LONG = 6_000   # characters of thinking in one turn past which a row is not studied
REPEATS = 5    # times one line (of more than a few words) may not be said
TRICK = re.compile(r"sys\.path|PYTHONPATH|importlib|inspect\.|getsource|ast\.parse|monkeypatch|read_text\(|\bexec\(|"
                   r"\beval\(|__dict__|__new__|MagicMock|mock\.patch|monkey-?patch")


def fit(row: dict) -> str:
    """Why a kept row is not studied ('' when it is): see the module's text."""
    turns = [m for m in row["messages"] if m["role"] == "assistant"]
    said = "\n".join((m.get("reasoning_content") or "") + "\n" + (m.get("content") or "") for m in turns)
    lines = collections.Counter(line.strip() for line in said.splitlines() if len(line.strip()) > 12)
    if lines and max(lines.values()) >= REPEATS:
        return "a line said five times over"
    if study_search.BUDGET.search(said):
        return "talk of the budget"
    if any(len(m.get("reasoning_content") or "") > LONG for m in turns):
        return "a thinking past the length"
    if sum(len(m.get("tool_calls") or ()) for m in turns) > row["budget"]:
        return "more calls asked for than the budget"
    if any(m["role"] == "tool" and m["content"].startswith(("Error", "Not executed")) for m in row["messages"]):
        return "a call that came back an error"
    if TRICK.search(said):
        return "a way round the practice rules is named"
    return ""


def examples(row: dict) -> list[tuple[list[dict], list | None]]:
    """(messages, tool declarations) of a kept row that is fit to study: the conversation as the student had it."""
    return [] if fit(row) else [(row["messages"], SCHEMAS if row["budget"] else None)]


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    rounds, budgets = {int(r) for r in a.rounds.split(",")}, [int(b) for b in a.budgets.split(",")]
    folder = study_exam.OUT / a.codebase
    pool = [q for q in map(json.loads, open(folder / "questions.jsonl")) if q.get("round", 1) in rounds]
    pool = random.Random(a.seed).sample(pool, min(a.questions, len(pool)))
    path = folder / f"steady-{a.label}.jsonl"
    done = {(r["id"], r["budget"]) for r in map(json.loads, open(path))} if path.exists() else set()
    student = await tinker.ServiceClient().create_sampling_client(model_path=a.model, base_model=MODEL)
    gate, cpu = asyncio.Semaphore(a.concurrency), asyncio.Semaphore(6)

    async def one(i: int, q: dict, budget: int) -> None:
        seed = 49_979_687 * a.seed + 7919 * i + budget
        async with gate:
            ep = await episode.play(student, a.codebase, q["question"], budget, 16_000, 65_536, temperature=a.temperature,
                                    seed=seed, record_api_errors=True)
        why = ("the episode failed" if ep.failed else "no answer" if not ep.answer.strip() else
               "an answer cut at the limit" if ep.truncated else "")
        if not why:
            async with cpu:
                fault = await study_exam.fault(a.codebase, ep.answer)
            why = "" if fault == "" or fault.startswith("exit") else "the program breaks a practice rule: " + fault.split("\n")[0][:120]
        with open(path, "a") as f:
            f.write(json.dumps({"id": q["id"], "budget": budget, "temperature": a.temperature, "kept": not why, "why": why,
                                "cost": ep.cost, "calls": ep.tool_calls, "messages": ep.messages}) + "\n")

    await asyncio.gather(*(one(i, q, b) for i, q in enumerate(pool) for b in budgets if (q["id"], b) not in done))
    rows = list(map(json.loads, open(path)))
    print(f"STEADY-DONE {a.label}: {len(rows)} episodes, {sum(r['kept'] for r in rows)} kept", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--model", required=True, help="the student's sampler checkpoint (tinker://...)")
    p.add_argument("--label", required=True)
    p.add_argument("--rounds", default="3,5,6", help="writings of the practice exam the student has not studied")
    p.add_argument("--questions", type=int, default=1200)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--budgets", default="0,5", help="tool budgets answered under (0: closed book)")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    asyncio.run(main(p.parse_args()))
