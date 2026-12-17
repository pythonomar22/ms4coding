"""Diagnostic (development sets, measuring only; no evidence used): what if an adapter's opening move read the places
it most often believes in? For each question the adapter's opening move is sampled K times under the k5 prompt; the
windows asked for are ranked by how many samples asked for them (overlapping windows of a file count as one); the
top N become one scripted opening move, and the adapter goes on from there as at the exam (with the calls that
are left, then its answer).

usage: python -m studybench.experiments.staged.top_moves <codebase> --model tinker://<sampler> --run NAME
           [--top 5] [--samples 5] [--rollouts 3] [--max-tokens 40000] [--concurrency 24]
-> runs/<NAME>/ (exam-style k5 trials of both development sets; grade with ./run.sh grade)

Why (2026-12-06): at five calls the score follows how much of the deciding code is on screen, and nothing tried
on 12-05 changed which code an unseen question leads an adapter to open. But one sampled move is a draw from a
belief that holds more right places than it reads: on 11-29 study-f2 reading its own five most-requested windows
showed 67% of commerce's deciding spans where one move showed 50%, and scored 7-8 points more for 800 tokens
(after_f2/consensus_move.py; one set, Inkling's grades). This repeats it under the judge of record on today's
adapters, at N = 3 (the vote alone: as many reads as one move makes) and N = 5 (the vote and two more reads).
It is the ceiling of teaching the move (`sft --alternates`, or the vote distilled): an exam cannot sample five times.
Cost is counted as if the move had been one call of the adapter's own: one sampled move's prompt and tokens.
"""
import argparse
import asyncio
import collections
import hashlib
import json
import time

import tinker
from dotenv import load_dotenv
from tinker import types

from ...config import CODEBASES, DEVSET_DIR, MODEL, ROOT
from ...tools import SCHEMAS
from ...train import episode, render, search_probe, study_exam

SETS = {"dev": DEVSET_DIR / "a", "dev-b": DEVSET_DIR / "b"}


def ranked(samples: list[list[tuple[str, int, int]]], n: int) -> list[tuple[str, int, int]]:
    """Windows of the sampled moves, most-requested first, overlapping windows of a file merged into the first seen."""
    groups = []  # [path, lo, hi, {sample indexes}]
    for i, reads in enumerate(samples):
        for path, lo, hi in reads:
            for g in groups:
                if g[0] == path and lo <= g[2] and g[1] <= hi and (min(hi, g[2]) - max(lo, g[1])) * 2 >= min(hi - lo, g[2] - g[1]):
                    g[3].add(i)
                    break
            else:
                groups.append([path, lo, hi, {i}])
    groups.sort(key=lambda g: -len(g[3]))
    return [(g[0], g[1], g[2]) for g in groups[:n]]


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(model_path=a.model, base_model=MODEL)
    work = [(exam, json.loads(line)) for exam, d in SETS.items() for line in open(d / f"{a.codebase}.jsonl")]
    out = ROOT / "runs" / a.run / "trials" / a.codebase / "nostudy" / "k5"
    out.mkdir(parents=True, exist_ok=True)
    gate, stats = asyncio.Semaphore(a.concurrency), collections.Counter()

    async def first_move(q: dict, seed: int):
        ids, parser = render.conversation(episode.opening(a.codebase, q["question"], 5), SCHEMAS)
        res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
            max_tokens=2000, temperature=1.0, stop=render.STOP, seed=seed))
        toks = list(res.sequences[0].tokens)
        return search_probe.requested(render.reply(parser, toks, turn=1)), len(ids), len(toks)

    async def one(exam: str, q: dict, r: int) -> None:
        path = out / f"{q['id']}__r{r}.json"
        if path.exists():
            return
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|{r}|top".encode()).digest()[:4], "big") % 2**30
        t0 = time.time()
        async with gate:
            samples = await asyncio.gather(*(first_move(q, seed + j) for j in range(a.samples)))
            windows = ranked([s[0] for s in samples], a.top)
            if not windows:
                stats["no reads"] += 1
                return
            move = study_exam.turn(study_exam.LEAD, [f"{p} (lines {lo}-{hi})" for p, lo, hi in windows],
                                   [{"path": p, "start_line": lo, "end_line": hi} for p, lo, hi in windows])
            ep = await episode.play(sampler, a.codebase, q["question"], 5, a.max_tokens, 65_536, first_turn=move,
                                    seed=seed + 50, record_api_errors=True)
        path.write_text(json.dumps({
            "codebase": a.codebase, "commit": CODEBASES[a.codebase].commit, "condition": "nostudy", "budget": "k5",
            "max_tool_calls": 5, "question_id": q["id"], "topic": q["topic"], "rollout": r, "exam": exam, "model": a.model,
            "effort": None, "harness": f"top-{a.top}-of-{a.samples}", "input_tokens": ep.input_tokens + samples[0][1],
            "output_tokens": ep.output_tokens + samples[0][2], "cached_tokens": 0, "tool_calls": ep.tool_calls,
            "model_calls": len(ep.calls) + 1, "nudges": 0, "seconds": round(time.time() - t0, 1), "answer": ep.answer,
            "calls": [{"finish_reason": "length" if ep.truncated else "stop"}], "messages": ep.messages}))
        stats["done"] += 1

    await asyncio.gather(*(one(exam, q, r) for exam, q in work for r in range(a.rollouts)))
    print(f"TOP-MOVES-DONE {a.run}: {dict(stats)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--model", required=True, help="the adapter's sampler checkpoint (tinker://...)")
    p.add_argument("--run", required=True)
    p.add_argument("--top", type=int, default=5, help="windows the scripted opening move reads (at most the budget of 5)")
    p.add_argument("--samples", type=int, default=5, help="opening moves sampled to rank the windows")
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=40_000)
    p.add_argument("--concurrency", type=int, default=24)
    asyncio.run(main(p.parse_args()))
