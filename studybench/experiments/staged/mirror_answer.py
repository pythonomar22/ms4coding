"""Diagnostic (development sets, measuring only; 2026-12-04): the adapter that stage 3 would make, put together by
hand before any training. From the saved trials of swap_answer's `continue` arm (the adapter's own opening move,
then the base model's moves with the calls that were left and its final turn), the final turn is taken again:

    moves    the adapter's own final turn after the base model's moves: what the follow-up reads are worth to it
    mirror   the same, its thinking begun with the base model's reasoning before its first draft of code
             (study_teach.analysis); the adapter goes on from there and writes the answer and the program

usage: python -m studybench.experiments.staged.mirror_answer <codebase> --model tinker://<sampler> --run NAME
           [--concurrency 32]
-> runs/<NAME>-moves/ and runs/<NAME>-mirror/ from runs/<NAME>-continue/ (grade with ./run.sh grade)

These two things are all that study_teach lets a student study of the base model (its answers and programs break
the practice rules), so `mirror` is the ceiling of that stage as designed and `moves` the part of it that is search.
Cost is the exam's: the base model's final turn is taken out of the trial's output tokens and the reasoning given
to the adapter counted as output, since a student would have to write it.
"""
import argparse
import asyncio
import hashlib
import json

import tinker
from dotenv import load_dotenv
from tinker import types

from ...config import MODEL, ROOT
from ...train import render, study_teach

T = render.TOKENIZER


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    adapter = await tinker.ServiceClient().create_sampling_client(model_path=a.model, base_model=MODEL)
    source = ROOT / "runs" / f"{a.run}-continue" / "trials" / a.codebase / "nostudy" / "k5"
    gate = asyncio.Semaphore(a.concurrency)

    async def one(path, who: str) -> None:
        out = ROOT / "runs" / f"{a.run}-{who}" / "trials" / a.codebase / "nostudy" / "k5" / path.name
        if out.exists():
            return
        trial = json.loads(path.read_text())
        messages = trial["messages"]
        final = messages[-1]
        if trial["harness"] != "swap-continue" or sum(m["role"] == "user" for m in messages) < 2 or not trial["answer"].strip():
            new = trial  # the adapter's own answer already (no reads, or no tool-free final turn to take again)
        else:
            prompt, parser = render.conversation(messages[:-1], None)
            whole, _ = render.sft(messages, None)
            theirs = len(whole) - len(prompt)  # the base model's final turn, in tokens
            reasoned = study_teach.analysis(final.get("reasoning_content") or "") if who == "mirror" else None
            given = [T.encode_special("message_model"), render.THINKING] + T.encode_ordinary(reasoned) if reasoned else []
            seed = int.from_bytes(hashlib.sha256(f"{path.name}|{who}".encode()).digest()[:4], "big") % 2**30
            async with gate:
                res = await adapter.sample(prompt=types.ModelInput.from_ints(prompt + given), num_samples=1,
                                           sampling_params=types.SamplingParams(max_tokens=16_000, temperature=1.0,
                                                                                stop=render.STOP, seed=seed))
            seq = res.sequences[0]
            message = render.reply(parser, given + list(seq.tokens), turn=trial["model_calls"])
            new = trial | {"harness": f"swap-{who}", "model": a.model, "answer": message["content"],
                           "messages": messages[:-1] + [message],
                           "output_tokens": trial["output_tokens"] - theirs + len(given) + len(seq.tokens),
                           "given_tokens": len(given),
                           "calls": [{"finish_reason": "stop" if getattr(seq, "stop_reason", "stop") == "stop" else "length"}]}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(new))

    paths = sorted(source.glob("*.json"))
    await asyncio.gather(*(one(p, who) for p in paths for who in ("moves", "mirror")))
    print(f"MIRROR-DONE {a.run}: {len(paths)} trials", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--model", required=True, help="the adapter's sampler checkpoint (tinker://...)")
    p.add_argument("--run", required=True)
    p.add_argument("--concurrency", type=int, default=32)
    asyncio.run(main(p.parse_args()))
