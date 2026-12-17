"""The student's own opening moves on its practice questions, sampled several times each.

usage: python -m studybench.train.study_moves <codebase> --model tinker://checkpoint --label NAME
           [--samples 3] [--rounds 1,2,3] [--concurrency 48]
-> runs/study/<codebase>/moves-<label>.jsonl: {"id", "samples": [[[path, first line, last line], ...], ...],
   "said": [the thinking of each sampled move]} (resumable)

One call per sample under the k5 exam prompt, the opening move only (search_probe.requested reads its windows).
What it is for: a studied adapter's single opening move shows about half of a new question's evidence, but the
union of three of its moves shows two thirds to four fifths (NOTES.md, 2026-11-29): it mostly knows the places and
reads too few of them. The windows it asks for most often, beyond the evidence, are its own next-best guesses;
study_set (`alternates`) teaches an opening move that reads the evidence and then those, five reads in all, so that
on a new question the student reads its five likeliest places instead of three.
"""
import argparse
import asyncio
import json

from .. import agent, tools
from ..config import CODEBASES, MODEL
from ..llm import LLM, Throttle
from . import search_probe, study_exam


def ranked(samples: list[list[list]], taken: list[tuple[str, int, int]] = ()) -> list[tuple[str, int, int]]:
    """The windows of several sampled moves, most-requested first, leaving out any that overlaps a window in `taken`
    or an earlier one in the ranking (two windows of a file that share a line count as one place)."""
    groups = []  # [path, first line, last line, {sample indexes}]
    for i, reads in enumerate(samples):
        for path, lo, hi in reads:
            for g in groups:
                if g[0] == path and lo <= g[2] and g[1] <= hi:
                    g[3].add(i)
                    break
            else:
                groups.append([path, lo, hi, {i}])
    apart = lambda g: not any(p == g[0] and lo <= g[2] and g[1] <= hi for p, lo, hi in taken)  # noqa: E731
    return [(g[0], g[1], g[2]) for g in sorted(groups, key=lambda g: -len(g[3])) if apart(g)]


async def main(a) -> None:
    path = study_exam.OUT / a.codebase / f"moves-{a.label}.jsonl"
    done = {json.loads(line)["id"] for line in open(path)} if path.exists() else set()
    questions = [q for q in map(json.loads, open(study_exam.OUT / a.codebase / "questions.jsonl"))
                 if q.get("round", 1) in a.rounds and q["id"] not in done]
    llm = LLM(f"{MODEL};{a.model}", Throttle(a.concurrency))
    system = agent.answer_prompt(CODEBASES[a.codebase], 5, None)
    print(f"[{a.label}] {a.codebase}: {len(questions)} questions x {a.samples} moves ({len(done)} done)", flush=True)

    async def move(q: dict) -> tuple[list, str] | None:
        try:
            async with llm.throttle:  # (LLM.chat does not take it: without this every call of the run goes out at once)
                message, _ = await llm.chat([{"role": "system", "content": system}, {"role": "user", "content": q["question"]}],
                                            tools.SCHEMAS)
        except Exception:  # a failed call is a missing sample
            return None
        return [list(w) for w in search_probe.requested(message)], message.get("reasoning_content") or ""

    async def one(q: dict):
        got = [s for s in await asyncio.gather(*(move(q) for _ in range(a.samples))) if s is not None]
        with open(path, "a") as f:
            f.write(json.dumps({"id": q["id"], "samples": [w for w, _ in got], "said": [s for _, s in got]}) + "\n")
    for i in range(0, len(questions), 200):  # a question's row is written when its samples are in: in batches, so
        await asyncio.gather(*(one(q) for q in questions[i:i + 200]))  # the file grows as the run goes
        print(f"[{a.label}] {a.codebase}: {min(i + 200, len(questions))} of {len(questions)} questions", flush=True)
    print(f"[{a.label}] {a.codebase}: done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CODEBASES))
    p.add_argument("--model", required=True, help="the studied adapter (tinker://...)")
    p.add_argument("--label", required=True, help="a name for the output file")
    p.add_argument("--samples", type=int, default=3, help="moves per question")
    p.add_argument("--rounds", type=lambda s: {int(x) for x in s.split(",")}, default={1, 2, 3}, help="which writings")
    p.add_argument("--concurrency", type=int, default=48)
    asyncio.run(main(p.parse_args()))
