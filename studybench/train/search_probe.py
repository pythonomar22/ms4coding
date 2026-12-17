"""Search probe: how much of a question's evidence does a model's opening move read?

usage: python -m studybench.train.search_probe <codebase> [--model tinker://checkpoint] [--label NAME]
           [--exam dev,dev-b] [--practice N] [--round R] [--rollouts 3]
-> one line per question set: evidence files opened, evidence spans shown, reads per question

One model call per question under the k5 exam prompt: the opening move only, no answer and no grading (two minutes
where an examination takes fifteen). The reads it asks for are compared with the question's evidence line ranges: a
span is shown when at least half its lines are inside a requested window. Question sets: the development sets
(their evidence is evaluation material: a measurement, never a training signal) and --practice N of the codebase's
own practice questions (narrow and wide separately): round 1 is what a study-f2 adapter studied, and a later round
(--round 2) is practice questions it has never seen, a measure of new questions that needs no development set.

It measures the request, not the tool's output (a read cut at the size limit shows less), and only the first move.
With the evidence put in front of it an adapter scores about 60% on the development questions and with its own reads
36%, which is why this share is worth watching; the graded examination is still what counts.
"""
import argparse
import asyncio
import json
import re
import random

from .. import agent, tools
from ..config import CODEBASES, EXAMS, MAX_READ_LINES, MODEL
from ..llm import LLM, Throttle
from . import study_exam


def span(e: dict) -> tuple[str, int, int]:
    """(path, first line, last line) of an evidence range, in the exam's spelling or the practice exam's."""
    return e["path"], e.get("start", e.get("start_line")), e.get("end", e.get("end_line"))


def requested(message: dict) -> list[tuple[str, int, int]]:
    """The line windows an assistant message asks read_file for."""
    out = []
    for call in message.get("tool_calls") or []:
        if call["function"]["name"] != "read_file":
            continue
        try:
            a = json.loads(call["function"]["arguments"])
            start = int(a.get("start_line") or 1)
            out.append((str(a.get("path", "")).removeprefix("./"), start,
                        min(int(a.get("end_line") or start + MAX_READ_LINES - 1), start + MAX_READ_LINES - 1)))
        except (ValueError, TypeError, AttributeError):
            continue
    return out


HEADER = re.compile(r"^(\S+) \(lines (\d+)-(\d+) of \d+\)", re.MULTILINE)


def returned(messages: list[dict]) -> list[tuple[str, int, int]]:
    """The line ranges the conversation's read_file results actually show (their headers): a read is cut at the
    tool's size limit, so a window asked for is often not the window shown (12-05: 19% of an adapter's reads at k5
    and 62% of the cheatsheet arm's come back short). A search_notebook result shows several passages, each under
    such a header, and all of them count."""
    asked = {c["id"]: c["function"]["name"] for m in messages if m["role"] == "assistant"
             for c in m.get("tool_calls") or [] if c["function"]["name"] in ("read_file", "search_notebook")}
    out = []
    for m in messages:
        if m["role"] == "tool" and m.get("tool_call_id") in asked:
            heads = list(HEADER.finditer(m.get("content") or ""))
            for h in heads if asked[m["tool_call_id"]] == "search_notebook" else heads[:1]:
                if h.start() == 0 or asked[m["tool_call_id"]] == "search_notebook":
                    out.append((h.group(1).removeprefix("./"), int(h.group(2)), int(h.group(3))))
    return out


def shown(evidence: list[tuple[str, int, int]], reads: list[tuple[str, int, int]]) -> tuple[int, int]:
    """(evidence files opened, evidence spans at least half inside a read)."""
    files = len({p for p, _, _ in evidence} & {p for p, _, _ in reads})
    spans = 0
    for path, lo, hi in evidence:
        lines = set(range(lo, hi + 1))
        seen = set().union(*(lines & set(range(s, e + 1)) for p, s, e in reads if p == path))
        spans += 2 * len(seen) >= len(lines)
    return files, spans


async def probe(llm: LLM, name: str, questions: list[dict], rollouts: int) -> dict:
    async def one(q: dict) -> list[tuple[str, int, int]] | None:
        messages = [{"role": "system", "content": agent.answer_prompt(CODEBASES[name], 5, None)},
                    {"role": "user", "content": q["question"]}]
        try:
            message, _ = await llm.chat(messages, tools.SCHEMAS)
        except Exception:  # a failed call is a missing measurement, reported in `failed`
            return None
        return requested(message)
    moves = await asyncio.gather(*(one(q) for q in questions for _ in range(rollouts)))
    pairs = [(q, m) for q, m in zip((q for q in questions for _ in range(rollouts)), moves) if m is not None]
    files = spans = files_hit = spans_hit = 0
    for q, reads in pairs:
        evidence = [span(e) for e in q["evidence"]]
        f, s = shown(evidence, reads)
        files, spans = files + len({p for p, _, _ in evidence}), spans + len(evidence)
        files_hit, spans_hit = files_hit + f, spans_hit + s
    return {"moves": len(pairs), "failed": len(moves) - len(pairs), "reads": sum(len(m) for _, m in pairs) / len(pairs),
            "files_opened": files_hit / files, "spans_shown": spans_hit / spans}


async def main(a) -> None:
    llm = LLM(f"{MODEL};{a.model}" if a.model else MODEL, Throttle(a.concurrency))
    sets = {exam: [json.loads(line) for line in open(EXAMS[exam] / f"{a.codebase}.jsonl")] for exam in a.exam if exam}
    if a.practice:
        written = [json.loads(line) for line in open(study_exam.OUT / a.codebase / "questions.jsonl")]
        for kind, wide in (("practice", False), ("practice, wide", True)):
            pool = [q for q in written if study_exam.wide(q) == wide and q.get("round", 1) == a.round]
            if pool:
                sets[kind + (f", round {a.round}" if a.round > 1 else "")] = random.Random(0).sample(pool, min(a.practice, len(pool)))
    results = await asyncio.gather(*(probe(llm, a.codebase, qs, a.rollouts if k in EXAMS else 1) for k, qs in sets.items()))
    for kind, r in zip(sets, results):
        print(f"[{a.label or a.model or 'base'}] {a.codebase} {kind}: evidence files opened {r['files_opened']:.0%}, "
              f"spans shown {r['spans_shown']:.0%}, {r['reads']:.1f} reads a question ({r['moves']} moves"
              + (f", {r['failed']} failed" if r["failed"] else "") + ")", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CODEBASES))
    p.add_argument("--model", help="a sampler checkpoint (tinker://...); default: the base model")
    p.add_argument("--label", help="a name for the output lines")
    p.add_argument("--exam", type=lambda s: s.split(","), default=["dev", "dev-b"], help="question sets with evidence ('' for none)")
    p.add_argument("--practice", type=int, default=300, help="practice questions of each kind to sample (0: none)")
    p.add_argument("--round", type=int, default=1, help="which writing of the practice exam (a later round than an "
                   "adapter studied is questions it has not seen)")
    p.add_argument("--rollouts", type=int, default=3, help="moves per development question")
    p.add_argument("--concurrency", type=int, default=96)
    asyncio.run(main(p.parse_args()))
