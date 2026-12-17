"""Diagnostic (development sets, measuring only; 2026-12-04): whose answer turn is the weak one? The studied adapter
makes its own opening move on a development question, and from exactly those reads the answer is written twice:
by the adapter itself (the control: its k5 answer with the search held fixed) and by the unstudied base model.

usage: python -m studybench.experiments.staged.swap_answer <codebase> --model tinker://<sampler> --run NAME
           [--rollouts 3] [--concurrency 32]
           [--effort 990]
-> runs/<NAME>-own/, runs/<NAME>-base/ and runs/<NAME>-content/ (exam-style trials of both development sets; grade
   with ./run.sh grade); with --effort also runs/<NAME>-base99/, the base model's answer at that effort

Why: on claims whose evidence was on screen the adapters earn 0.63-0.75 of the credit and the unstudied model
0.85-0.88 (the guide of 11-30, each on its own reads). If the base model, given the adapter's reads, answers much
better than the adapter does, supervised study cost the adapter its reading of code on screen, and an on-policy
distillation stage has a teacher that needs no privileged context: the same model without the adapter, on the
student's own states. If it answers no better, the reads are what limits k5 and no teacher of the answer turn helps.
In those arms the base model is told its calls are spent, and in 96% of its answers its thinking says it wanted to
read more. So `--go-on` adds the exam's real state: after the adapter's move the base model has the calls left of
five, uses them as it sees fit, and answers (`continue`): the teacher an on-policy stage would have there.
A third answer separates the base model's long thinking from its writing: `content` is the adapter's own thinking
of its answer turn, kept token for token, with the visible answer after it written by the base model. If that
answer is as good as the base model's own, the gain is in how the answer is written from what is on screen, and it
can be taught at the adapter's cost; if it falls back to the adapter's, the gain is the thinking and costs its tokens.
As in fixed_reads, the budget stated in the system prompt is the number of reads the move made, so the exam's "You
have used all N tool calls" follows them; questions whose opening move reads nothing are answered as they were.
"""
import argparse
import asyncio
import hashlib
import json
import time

import tinker
from dotenv import load_dotenv

from tinker import types

from ...config import CODEBASES, DEVSET_DIR, MODEL, ROOT
from ...train import episode, render

SETS = {"dev": DEVSET_DIR / "a", "dev-b": DEVSET_DIR / "b"}


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    service = tinker.ServiceClient()
    adapter = await service.create_sampling_client(model_path=a.model, base_model=MODEL)
    base = await service.create_sampling_client(base_model=MODEL)
    gate = asyncio.Semaphore(a.concurrency)
    work = [(exam, json.loads(line)) for exam, d in SETS.items() for line in open(d / f"{a.codebase}.jsonl")]

    async def written(ep: episode.Episode, seed: int) -> episode.Episode | None:
        """The episode with its last turn's visible answer rewritten by the base model after the adapter's own
        thinking (None when that turn never reached its answer)."""
        c = ep.calls[-1]
        cut = render.split_point(c.tokens)
        if cut >= len(c.tokens):
            return None
        kept = c.tokens[:cut + 1]
        res = await base.sample(prompt=types.ModelInput.from_ints(c.prompt + kept), num_samples=1,
                                sampling_params=types.SamplingParams(max_tokens=16_000, temperature=1.0,
                                                                     stop=render.STOP, seed=seed))
        seq = res.sequences[0]
        _, parser = render.conversation(ep.messages[:-1], None)
        message = render.reply(parser, kept + list(seq.tokens), turn=len(ep.calls))
        call = episode.Call(c.prompt, kept + list(seq.tokens), c.logprobs[:cut + 1] + [float(x) for x in seq.logprobs],
                            getattr(seq, "stop_reason", "stop") != "stop", c.tools, c.elided)
        return episode.Episode(ep.messages[:-1] + [message], ep.calls[:-1] + [call], ep.tool_calls, message["content"],
                               ep.seconds)

    def trial(q: dict, exam: str, r: int, ep: episode.Episode, who: str, moved: int, t0: float) -> dict:
        return {"codebase": a.codebase, "commit": CODEBASES[a.codebase].commit, "question_id": q["id"],
                "topic": q["topic"], "condition": "nostudy", "budget": "k5", "max_tool_calls": moved, "rollout": r,
                "model": a.model if who == "own" else MODEL, "effort": None, "exam": exam, "harness": f"swap-{who}",
                "seconds": round(time.time() - t0, 1), "answer": ep.answer, "tool_calls": ep.tool_calls, "nudges": 0,
                "model_calls": len(ep.calls), "input_tokens": ep.input_tokens, "output_tokens": ep.output_tokens,
                "cached_tokens": 0, "calls": [{"finish_reason": "length" if ep.truncated else "stop"}],
                "messages": ep.messages}

    async def one(exam: str, q: dict, r: int) -> None:
        arms = (("own", "base", "content") + ((f"base{a.effort // 10}",) if a.effort != render.EFFORT else ())
                + (("continue",) if a.go_on else ()))
        paths = {who: ROOT / "runs" / f"{a.run}-{who}" / "trials" / a.codebase / "nostudy" / "k5" / f"{q['id']}__r{r}.json"
                 for who in arms}
        if all(p.exists() for p in paths.values()):
            return
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|{r}".encode()).digest()[:4], "big") % 2**30

        def save(who: str, ep: episode.Episode, moved: int, t0: float) -> None:
            paths[who].parent.mkdir(parents=True, exist_ok=True)
            paths[who].write_text(json.dumps(trial(q, exam, r, ep, who, moved, t0)))

        async with gate:
            t0 = time.time()
            first = await episode.play(adapter, a.codebase, q["question"], 5, 40_000, 65_536, seed=seed,
                                       record_api_errors=True)
            move = next((m for m in first.messages if m["role"] == "assistant"), None)
            calls = (move or {}).get("tool_calls") or []

            async def answered(sampler, effort: int = render.EFFORT) -> episode.Episode:
                if not calls:  # no reads: the adapter's own closed answer stands
                    return first
                return await episode.play(sampler, a.codebase, q["question"], len(calls), 56_000, 65_536,
                                          first_turn=move, seed=seed + 1, record_api_errors=True, final_effort=effort)

            own = await answered(adapter)  # seeded: the same answer on every run
            if not paths["own"].exists():
                save("own", own, len(calls), t0)
            if not paths["base"].exists():
                save("base", await answered(base), len(calls), t0)
            if not paths["content"].exists():
                save("content", (await written(own, seed + 2) if own.calls and not own.failed else None) or own,
                     len(calls), t0)
            if a.effort != render.EFFORT and not paths[arms[3]].exists():  # the base model's answer at another effort
                save(arms[3], await answered(base, a.effort), len(calls), t0)
            if a.go_on and not paths["continue"].exists():
                # the exam's real state after the move: five calls in all, those not yet made still to use
                # (a move that asks for more than five has spent the budget: the adapter's own answer stands)
                ep = first if not calls or len(calls) > 5 else await episode.play(
                    base, a.codebase, q["question"], 5, 56_000, 65_536, first_turn=move, seed=seed + 3,
                    record_api_errors=True)
                save("continue", ep, 5, t0)

    await asyncio.gather(*(one(exam, q, r) for exam, q in work for r in range(a.rollouts)))
    print(f"SWAP-DONE {a.run}: {len(work)} questions x {a.rollouts}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--model", required=True, help="the adapter's sampler checkpoint (tinker://...)")
    p.add_argument("--run", required=True)
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--go-on", action="store_true", help="also: the base model takes over after the adapter's move with "
                   "the calls that are left of five, then answers -> runs/<NAME>-continue/")
    p.add_argument("--effort", type=int, default=render.EFFORT, help="also the base model's answer at this effort, "
                   "in thousandths (990: the effort study material is written at) -> runs/<NAME>-base<effort/10>/")
    asyncio.run(main(p.parse_args()))
