"""Recall check: can a model answer closed-book questions about facts it studied, and at what token cost?

usage: python -m studybench.train.recall <codebase> --name <label> [--model tinker://...] [--n 60] [--effort 900]
-> runs/validate/recall/<label>/<codebase>/{answers.jsonl, summary.json}

N studied facts and every held-out fact (study_set), each asked once in a user's words with the exam's closed-book
prompt. Per answer: the tokens it generated; whether the reply (thinking included) names the file and the definition
the fact lives in; whether its program imports the repository's real code, breaks no practice rule and runs clean
with every assert reached. A studied model should name and run what the base model cannot, in far fewer tokens;
on the held-out facts (same codebase, never studied) it should have no such advantage.
"""
import argparse
import asyncio
import json
import random
import statistics

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from ..practice import contracts
from . import grade, render, study_set

OUT = ROOT / "runs" / "validate" / "recall"


async def ask(sampler, example: study_set.Example, effort: int, max_tokens: int) -> dict:
    ids, parser = render.conversation(example.messages[:2], effort=effort)
    res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1,
                               sampling_params=types.SamplingParams(max_tokens=max_tokens, temperature=1.0, stop=render.STOP))
    seq = res.sequences[0]
    thinking, answer = render.parse(parser, list(seq.tokens))
    return {"tokens": len(seq.tokens), "thinking": thinking, "answer": answer,
            "truncated": getattr(seq, "stop_reason", "stop") != "stop"}


async def check(name: str, example: study_set.Example, reply: dict) -> dict:
    text = reply["thinking"] + "\n" + reply["answer"]
    leaf = example.qual.rsplit(".", 1)[-1]
    program = grade.program(reply["answer"])
    ok = False
    if program and not contracts.program_problems(name, program):
        ok = (await contracts.run_checked(name, program, coverage=True))[0] == 0
    return {"file": example.path.rsplit("/", 1)[-1] in text, "path": example.path in text,
            "definition": bool(leaf) and leaf in text, "program": ok}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for group in ("studied", "held_out"):
        rs = [r for r in rows if r["group"] == group]
        if rs:
            share = lambda k: statistics.fmean(float(r[k]) for r in rs)  # noqa: E731
            out[group] = {"n": len(rs), "names_file": share("file"), "names_path": share("path"),
                          "names_definition": share("definition"), "program_runs": share("program"),
                          "tokens_mean": share("tokens"), "tokens_median": statistics.median(r["tokens"] for r in rs),
                          "truncated": share("truncated")}
    return out


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    out = OUT / a.name / a.codebase
    out.mkdir(parents=True, exist_ok=True)
    questions = [e for e in await study_set.examples(a.codebase, ("facts",), a.holdout, a.challenge)
                 if e.kind == "fact-situation"]
    studied = random.Random(a.seed).sample([e for e in questions if not e.held_out], a.n)
    chosen = [("studied", e) for e in studied] + [("held_out", e) for e in questions if e.held_out]
    service = tinker.ServiceClient()
    sampler = (await service.create_sampling_client(model_path=a.model) if a.model
               else await service.create_sampling_client(base_model=MODEL))

    async def one(group: str, e: study_set.Example) -> dict:
        reply = await ask(sampler, e, a.effort, a.max_tokens)
        row = {"id": e.id, "group": group, **reply, **await check(a.codebase, e, reply)}
        print(f"[{a.codebase}] {group:8} {row['tokens']:>6} tokens  file {row['file']:d}  def {row['definition']:d}  "
              f"program {row['program']:d}  {e.id[:70]}", flush=True)
        return row

    rows = await asyncio.gather(*(one(g, e) for g, e in chosen))
    (out / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"model": a.model or MODEL, "effort": a.effort, "max_tokens": a.max_tokens, **summarize(rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--name", required=True, help="label of this check (e.g. base, sft-facts)")
    p.add_argument("--model", default="", help="a Tinker sampler checkpoint (tinker://...); default: the base model")
    p.add_argument("--n", type=int, default=60, help="studied facts asked (every held-out fact is always asked)")
    p.add_argument("--effort", type=int, default=render.EFFORT, help="reasoning effort in thousandths")
    p.add_argument("--max-tokens", type=int, default=40_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout", type=float, default=0.0, help="the share the model's training held out (sft --holdout)")
    p.add_argument("--challenge", action="store_true", help="the model's training kept the challenge definitions out")
    asyncio.run(main(p.parse_args()))
