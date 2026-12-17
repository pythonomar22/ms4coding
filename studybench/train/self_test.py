"""Self-test: a studied adapter sits a round of its codebase's practice exam that it has not studied, as the exam is
sat, and is marked without any judge.

usage: python -m studybench.train.self_test <codebase> --round R [--model tinker://checkpoint] [--label NAME]
           [--limit 200] [--budget 5] [--concurrency 48]
-> runs/study/<codebase>/selftest-<label>-r<R>.jsonl (one episode per question, resumable) and a summary line

Each question of the round (study_exam write marks a top-up's questions with their round) is played as an exam
question at default effort with the exam's tools and budget (episode.play). Three things are then known without
another model:
  search   the share of the question's evidence line ranges that the episode's reads show (first move; all moves);
  program  whether the answer's program runs (study_exam.fault: the repository's code imported and used within the
           practice rules, exit 0); whether it then depends on the code the question is about (it stops passing
           on a mutant of the evidence lines) and catches such a mutant at one of its own checks (mutation.py);
           and whether it checks itself as a worked answer's must (study_work.checked);
  cost     the exam's own, input/6 + output tokens.
Two uses. As a measurement it needs no development set and no judge, so it exists for every codebase (keep one
round out of study for it). As material it is on-policy: the student's own moves on new questions, with what they
missed and whether its program ran, is what a second pass of study can be built from.
"""
import argparse
import asyncio
import hashlib
import json
import random
import statistics

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice.corpus import CORPORA
from . import episode, search_probe, study_exam, study_work


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    label = a.label or ("base" if not a.model else a.model.rsplit("/", 1)[-1])
    path = study_exam.OUT / a.codebase / f"selftest-{label}-r{a.round}.jsonl"
    rows = [json.loads(line) for line in open(path)] if path.exists() else []
    done = {r["id"] for r in rows}
    pool = [q for q in map(json.loads, open(study_exam.OUT / a.codebase / "questions.jsonl")) if q.get("round", 1) == a.round]
    questions = random.Random(0).sample(pool, min(a.limit or len(pool), len(pool)))
    service = tinker.ServiceClient()
    sampler = await (service.create_sampling_client(model_path=a.model) if a.model
                     else service.create_sampling_client(base_model=MODEL))
    gate = asyncio.Semaphore(a.concurrency)
    print(f"[{label}] {a.codebase} round {a.round}: {len(questions)} questions ({len(done)} done)", flush=True)

    async def one(q: dict):
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|selftest".encode()).digest()[:4], "big") % 2**30
        async with gate:
            ep = await episode.play(sampler, a.codebase, q["question"], a.budget, a.max_tokens, 65_536, seed=seed,
                                    record_api_errors=True)
            problem, output = ("no answer", "") if ep.failed or not ep.answer.strip() else \
                await study_work.checked(a.codebase, ep.answer)
            runs = bool(ep.answer.strip()) and (not problem or not await study_exam.fault(a.codebase, ep.answer))
            program = study_work.program_of(a.codebase, ep.answer) if runs else None
            mutants = await study_work.kills(a.codebase, program, q["evidence"]) if program else ""
        evidence = [search_probe.span(e) for e in q["evidence"]]
        moves = [search_probe.requested(m) for m in ep.messages if m["role"] == "assistant" and m.get("tool_calls")]
        row = {"id": q["id"], "wide": study_exam.wide(q), "spans": len(evidence),
               "shown_first": search_probe.shown(evidence, moves[0] if moves else [])[1],
               "shown": search_probe.shown(evidence, [r for m in moves for r in m])[1],
               "reads": sum(map(len, moves)), "moves": len(moves), "calls": ep.tool_calls, "cost": ep.cost,
               "output_tokens": ep.output_tokens, "passes": not problem, "runs": runs, "mutants": mutants,
               "problem": problem[:300],
               "truncated": ep.truncated, "messages": ep.messages}
        rows.append(row)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    await asyncio.gather(*(one(q) for q in questions if q["id"] not in done))
    rows = [r for r in rows if r["id"] in {q["id"] for q in questions}]
    for kind, rs in (("narrow", [r for r in rows if not r["wide"]]), ("wide", [r for r in rows if r["wide"]])):
        if rs:
            spans = sum(r["spans"] for r in rs)
            print(f"[{label}] {a.codebase} round {a.round} {kind} ({len(rs)}): evidence shown {sum(r['shown'] for r in rs) / spans:.0%} "
                  f"(first move {sum(r['shown_first'] for r in rs) / spans:.0%}), {statistics.fmean(r['reads'] for r in rs):.1f} "
                  f"reads in {statistics.fmean(r['moves'] for r in rs):.2f} moves, program runs "
                  f"{statistics.fmean(r.get('runs', r['passes']) for r in rs):.0%}, depends on the evidence "
                  f"{statistics.fmean(r.get('mutants') in ('caught', 'changed') for r in rs):.0%}, catches a mutant "
                  f"{statistics.fmean(r.get('mutants') == 'caught' for r in rs):.0%}, checks itself "
                  f"{statistics.fmean(r['passes'] for r in rs):.0%}, cost {statistics.fmean(r['cost'] for r in rs):,.0f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("--round", type=int, required=True, help="a writing of the practice exam the adapter has not studied")
    p.add_argument("--model", help="a sampler checkpoint (tinker://...); default: the base model")
    p.add_argument("--label", help="a name for the output file and lines")
    p.add_argument("--limit", type=int, default=200, help="questions sampled from the round (0: all)")
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=40_000)
    p.add_argument("--concurrency", type=int, default=48)
    asyncio.run(main(p.parse_args()))
