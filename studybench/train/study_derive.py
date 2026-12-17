"""Derived answers: the worked answers' questions and reads, answered again by the base model told to work the answer
out from the code before writing it, with its own reasoning kept as the thinking the student studies.

usage: python -m studybench.train.study_derive <codebase> [--samples 10] [--effort 700] [--concurrency 30] [--limit N]
           [--out derived.jsonl]
-> runs/study/<codebase>/derived.jsonl (resumable; `sft --derived derived` studies it in place of the worked answers'
   with-tools final turns)

Why (NOTES.md, 2026-11-30): with the evidence on screen the studied adapters earn 0.63-0.70 of a claim's credit where
the unstudied model earns 0.85-0.88, and with every needed line in view f2 (whose answers kept the teacher's own
reasoning) scores 6-10 points above recitation (whose answers' thinking is a working written after the answer). The
unstudied model's better answers list what is asked, run the question's inputs through the lines read, and check every
call against what the code shows.

The conversation is the worked row's own (the exam's prompt, the one opening move, its reads, and the exam's "You have
used all N tool calls" where the move spent the budget). The teacher, the same base model, answers in exactly that
state, with the tools offered as the student will have them and one instruction only it sees (DERIVE: context
distillation, what is learned is the reasoning). A sample in which it goes on searching is not used: what is kept is
reasoning by which the model itself judged it had what it needed, so nothing in it says it cannot look further. The
first version (derived-v1, audited 2026-11-30) told the teacher it could not read more, and its reasoning taught
exactly that ("No tools left", guessing what it had not read) to a student with calls to spare.

Kept only at the first try (a repair would leave reasoning that does not match the program), and only if: the program
passes the worked answers' checks (study_work.checked: the repository's own code, asserts that run and check
something, a mutant of the question's evidence and of its main file caught); the reasoning is 600-8,000 characters,
uses code names from the reads, and says nothing of a budget, the tools, the instruction, the teacher's own notes or a
guess from memory (UNFIT); the answer has one program, no line numbers, no predicted output, nothing after the
program. The explanation is then written after the run from its real output (study_work's WRITE_UP, as the worked
answers' were; the teacher's own prose carried errors no check sees), and the final turn is the teacher's reasoning,
that explanation and the program. Nothing is edited: a sample is used whole or not at all.
"""
import argparse
import asyncio
import collections
import hashlib
import json
import re

import tinker
from dotenv import load_dotenv
from tinker import types

from ..agent import ANSWER_NOW
from ..config import MODEL, ROOT
from ..tools import SCHEMAS
from . import render, study_work
from .study_exam import OUT, howto

DERIVE = ("\n\nBefore you write the answer, work it out in your reasoning from the code you have read:\n"
          "1. List each thing the question asks you to explain, show or check.\n"
          "2. For each one, find the lines that decide it and run the question's own inputs and steps through them, "
          "one at a time, to the exact value, state or message they produce.\n"
          "3. For every repository name your program will import, construct or call, check its module and its "
          "parameters or fields against the code you have read.\n"
          "4. Then answer: the behaviour and the rule in the code that produces it, then one program whose asserts "
          "check each thing from step 1.\n"
          "Keep the reasoning to what decides the answer.")
THINKING = (600, 8000)  # characters of reasoning kept: a few lines is not a derivation, and the student copies the
                        # length (the useful part of the unstudied model's best answers is about 6-9K characters)
GROUNDED = 3          # code names (dotted, snake_case or camelCase, 6+ characters) from the reads the reasoning uses
AFTER_WORDS = 60      # words allowed after the program
NAME = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\b")
# what the reasoning may not say (found in derived-v1 by an audit): a budget or the tools (the student would learn to
# stop searching), the teacher-only instruction or notes, a run nobody made, a guess from memory
UNFIT = re.compile(
    r"\b(the|my|these|those) (instructions?|protocol)\b|\bstep [1-4]\b|\bas instructed\b|\binstructions? says?\b|"
    r"\bno (more )?tools? (left|now|available|allowed)\b|\btools? (are |is )?not (allowed|available)\b|"
    r"\b(no|out of) (more )?(tool calls?|reads|calls) (left|remaining|now)\b|"
    r"\bused (all|up|\d+|my|the) (\w+ )?(tool )?calls\b|\bcan(no|')t (call|use|read|check|look|open|search|grep|verify|see more)\b|"
    r"\b(final )?answer now\b|\bwithout calling tools\b|\b(not|never) allowed to\b|"
    r"\b(example|note|hint|recipe) in (the|my) (system )?prompt\b|\bthe (system )?prompt (says|tells|asks|expects)\b|"
    r"\bthe notes? (say|says|above|already)\b|\bthe example (program|output|recipe)s?\b|\bdocs section\b|"
    r"\btop-level packages\b|\bbun run\b|\bpython program\.py\b|\bplaced at the root\b|\bhow a program runs\b|"
    r"\b(recall|guess|reconstruct|write)\w* (it |this |them )?from memory\b|\bI recall\b|\brecall typical\b|"
    r"\b(the|this) run (shows|showed)\b|\bprinted output\b|\bwhen (I|we) ran\b|\bI ran (it|the)\b", re.I)
PREDICTED = re.compile(r"\b(expected|predicted|sample) output\b|^\s*output:|\bwhat the program printed\b|\bnot run\b|"
                       r"\blines? \d+|\.(py|ts|tsx|js):\d+", re.I | re.M)


def grounded(thinking: str, reads: str) -> int:
    """How many distinct code names in the reasoning (dotted, snake_case or camelCase, 6+ characters) appear in
    what the reads showed."""
    names = {n for n in NAME.findall(thinking) if len(n) >= 6 and ("_" in n or "." in n or n[1:] != n[1:].lower())}
    return sum(n in reads for n in names)


def problem(thinking: str, content: str, reads: str) -> str:
    """Why a sample's text is not fit to study ('' when it is); the program is checked separately."""
    if not THINKING[0] <= len(thinking) <= THINKING[1]:
        return f"thinking of {len(thinking)} characters"
    if said := UNFIT.search(thinking):
        return f"the thinking says \"{said.group(0)}\""
    if grounded(thinking, reads) < GROUNDED:
        return "the thinking names no code it read"
    if content.count("```") != 2:
        return "not exactly one code block"
    if said := PREDICTED.search(content.split("```")[0]):
        return f"the answer has \"{said.group(0)}\""
    if len(content.split("```")[2].split()) > AFTER_WORDS:
        return "text after the program"
    return ""


async def sample(sampler, messages: list[dict], tools: list | None, seed: int, effort: int, max_tokens: int) -> dict | None:
    """One reply in the conversation, with the tools offered or not (None: it did not fit, or nothing came back)."""
    ids, parser = render.conversation(messages, tools, effort=effort)
    if len(ids) + 2_000 > 65_536:
        return None
    res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
        max_tokens=min(max_tokens, 65_536 - len(ids)), temperature=1.0, stop=render.STOP, seed=seed))
    return render.reply(parser, list(res.sequences[0].tokens), turn=len(messages))


def spent(context: list[dict], budget: int) -> bool:
    """Whether the moves in the conversation used the whole tool budget (the exam then says so and offers no tools)."""
    return sum(len(m.get("tool_calls") or []) for m in context if m["role"] == "assistant") >= budget


async def teach(sampler, name: str, context: list[dict], evidence: list[dict], budget: int, key: str, a, gate,
                cpu) -> tuple[dict | None, list[str]]:
    """The teacher's derived answer in a student's conversation (`context`: its prompt, moves and reads; the exam's
    end-of-budget line is added here when the budget is spent), up to a.samples tries: ({messages, thinking,
    content, program, output, tries} of the first fit one, or None; why the others were not)."""
    student = context + ([{"role": "user", "content": ANSWER_NOW.format(budget=budget)}] if spent(context, budget) else [])
    tools = None if spent(context, budget) else SCHEMAS
    teacher = [{**student[0], "content": student[0]["content"] + howto(name) + DERIVE}] + student[1:]
    reads = "\n".join(m["content"] for m in context if m["role"] == "tool")
    reasons = []
    for k in range(a.samples):
        seed = int.from_bytes(hashlib.sha256(f"{key}|derive|{k}".encode()).digest()[:4], "big") % 2**30
        async with gate:
            reply = await sample(sampler, teacher, tools, seed, a.effort, a.max_tokens)
        if reply is None or not (reply.get("content") or "").strip():
            reasons.append("searched on" if reply and reply.get("tool_calls") else "no answer")
            continue
        thinking, content = (reply.get("reasoning_content") or "").strip(), reply["content"].strip()
        if why := problem(thinking, content, reads):
            reasons.append(f"{why} [thinking {len(thinking)} chars]")
            continue
        async with cpu:
            why, output = await study_work.checked(name, content, evidence)
        if why:
            reasons.append(why.splitlines()[0][:120])
            continue
        program = study_work.program_of(name, content)
        ask = study_work.WRITE_UP.format(program=program, output=output[-3000:], words=study_work.WORDS["write-up"][0])
        async with gate:
            explanation, rejected = await study_work.written(sampler, student, ask, "write-up", int(seed) + 50, a)
        if not explanation:
            reasons.append(f"no clean explanation ({rejected[:80]})")
            continue
        content = study_work.assembled(name, explanation, program)
        return {"messages": student + [{"role": "assistant", "reasoning_content": thinking, "content": content}],
                "thinking": thinking, "content": content, "program": program, "output": output[-3000:],
                "tries": k + 1}, reasons
    return None, reasons


async def derive(name: str, a) -> None:
    load_dotenv(ROOT / ".env")
    out = OUT / name
    path = out / a.out
    done = {(r["id"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    questions = {q["id"]: q for q in map(json.loads, open(out / "questions.jsonl"))}
    rows = [r for r in map(json.loads, open(out / "worked.jsonl")) if r["runs"] and study_work.sound(r)]
    rows = sorted(rows, key=lambda r: hashlib.sha256(f"{r['id']}|{r['sample']}".encode()).hexdigest())[:a.limit or None]
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    counts = collections.Counter()
    gate, cpu = asyncio.Semaphore(a.concurrency), asyncio.Semaphore(a.cpu)
    print(f"[{name}] {len(rows)} worked rows x up to {a.samples} tries, effort {a.effort} ({len(done)} done)", flush=True)

    async def one(row: dict):
        got, reasons = await teach(sampler, name, row["messages"][:-1], questions[row["id"]]["evidence"], row["budget"],
                                   f"{row['id']}|{row['sample']}", a, gate, cpu)
        record = {"id": row["id"], "sample": row["sample"], "runs": got is not None, "derived": True,
                  "tries": got["tries"] if got else a.samples, "rejected": reasons}
        if got:
            record |= {"budget": row["budget"], "program": got["program"], "output": got["output"], "mutants": "caught",
                       "closed": row.get("closed", ""), "messages": got["messages"]}
        counts["kept" if got else "none"] += 1
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
    await asyncio.gather(*(one(r) for r in rows if (r["id"], r["sample"]) not in done))
    print(f"[{name}] derived answers: {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--samples", type=int, default=10, help="tries per worked row")
    p.add_argument("--effort", type=int, default=700, help="the teacher's reasoning effort, in thousandths")
    p.add_argument("--max-tokens", type=int, default=16_000)
    p.add_argument("--concurrency", type=int, default=30)
    p.add_argument("--cpu", type=int, default=6, help="programs checked at once")
    p.add_argument("--limit", type=int, default=0, help="only N worked rows, a fixed random choice (a pilot)")
    p.add_argument("--out", default="derived.jsonl", help="file written under runs/study/<codebase>/")
    a = p.parse_args()
    asyncio.run(derive(a.codebase, a))
