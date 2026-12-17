"""Diagnostic (development sets, measuring only; 2026-12-04): how much of a long final thinking does the answer
need? From the saved k5 trials of an adapter that reasons at length (stage 3's), the final turn is taken again with
its own thinking cut to a budget: the first paragraphs that fit in N tokens are given back to the adapter, the
thinking is closed, and it writes the answer from there.

usage: python -m studybench.experiments.staged.think_budget <codebase> --model tinker://<sampler> --run NAME
           --from RUN [RUN ...] [--budgets 1000,3000,6000] [--rollouts 3] [--base-model ID] [--concurrency 48]
-> runs/<NAME>-t<N>/ for each budget N (exam-style trials; grade with ./run.sh grade)

Why: stage 3's adapter matches the cheatsheet at k5 with about 15,000 tokens of final thinking, and expertise
weighs an answer by 3,000 / its cost. If most of the score survives a cut to a few thousand tokens, a student
taught to conclude that early would keep the accuracy at a third of the cost; if the score falls with the cut, the
reasoning is doing the work and cannot be bought cheaper this way. The cut is not the adapter's own choice of
where to stop, so this is a floor for what a policy trained to be brief could do. Cost is the exam's: the trial's
tokens, less its own final turn, plus the thinking kept and the answer written.
"""
import argparse
import asyncio
import hashlib
import json

import tinker
from dotenv import load_dotenv
from tinker import types

from ...config import MODEL, ROOT
from ...train import render

T = render.TOKENIZER


def kept(thinking: str, budget: int) -> list[int]:
    """The tokens of the thinking's first paragraphs that fit in `budget` (its first sentences, if one paragraph
    is longer than that)."""
    ids = T.encode_ordinary(thinking)
    if len(ids) <= budget:
        return ids
    head = T.decode(ids[:budget])
    stop = head.rfind("\n\n")
    if stop < len(head) // 2:
        stop = max(head.rfind(". "), head.rfind(".\n")) + 1
    return T.encode_ordinary(head[:stop].rstrip())


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    adapter = await tinker.ServiceClient().create_sampling_client(model_path=a.model, base_model=a.base_model)
    gate = asyncio.Semaphore(a.concurrency)
    opening = [T.encode_special("message_model"), render.THINKING]
    closing = [render.END_MESSAGE, T.encode_special("message_model"), render.ANSWER]

    async def one(path, budget: int) -> None:
        out = ROOT / "runs" / f"{a.run}-t{budget}" / "trials" / a.codebase / "nostudy" / "k5" / path.name
        if out.exists():
            return
        trial = json.loads(path.read_text())
        messages, final = trial["messages"], trial["messages"][-1]
        thinking = final.get("reasoning_content") or ""
        if not thinking.strip() or not trial["answer"].strip() or final.get("tool_calls"):
            new = trial  # nothing to cut
        else:
            tools = None if sum(m["role"] == "user" for m in messages) > 1 else render_tools()
            prompt, parser = render.conversation(messages[:-1], tools)
            whole, _ = render.sft(messages, tools)
            given = opening + kept(thinking, budget) + closing
            seed = int.from_bytes(hashlib.sha256(f"{path.name}|{budget}".encode()).digest()[:4], "big") % 2**30
            async with gate:
                res = await adapter.sample(prompt=types.ModelInput.from_ints(prompt + given), num_samples=1,
                                           sampling_params=types.SamplingParams(max_tokens=8_000, temperature=1.0,
                                                                                stop=render.STOP, seed=seed))
            seq = res.sequences[0]
            message = render.reply(parser, given + list(seq.tokens), turn=trial["model_calls"])
            new = trial | {"harness": f"think-budget-{budget}", "answer": message["content"],
                           "messages": messages[:-1] + [message],
                           "output_tokens": trial["output_tokens"] - (len(whole) - len(prompt)) + len(given) + len(seq.tokens),
                           "calls": [{"finish_reason": "stop" if getattr(seq, "stop_reason", "stop") == "stop" else "length"}]}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(new))

    paths = [p for run in a.source for p in sorted((ROOT / "runs" / run / "trials" / a.codebase / "nostudy" / "k5").glob("*.json"))
             if int(p.stem.rsplit("__r", 1)[1]) < a.rollouts]
    budgets = [int(b) for b in a.budgets.split(",")]
    await asyncio.gather(*(one(p, b) for p in paths for b in budgets))
    print(f"THINK-BUDGET-DONE {a.run}: {len(paths)} trials x {budgets}", flush=True)


def render_tools():
    from ...tools import SCHEMAS
    return SCHEMAS


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--model", required=True, help="the adapter's sampler checkpoint (tinker://...)")
    p.add_argument("--run", required=True)
    p.add_argument("--from", dest="source", nargs="+", required=True, help="runs whose k5 trials are taken again")
    p.add_argument("--budgets", default="1000,3000,6000")
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--base-model", default=MODEL, help="the model id the adapter is sampled under")
    p.add_argument("--concurrency", type=int, default=48)
    asyncio.run(main(p.parse_args()))
