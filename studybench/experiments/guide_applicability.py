"""Test a fixed two-order applicability decision, charging the reader on every question."""

import asyncio
import math
import re

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from . import agreement, closed_transfer, rule_dspy, rule_guides, worked
from ..train import dependence, render
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/rule-guide-applicability-v1"
PROMPT = """You are choosing whether to show a colleague their repository study guide before they answer. Decide only whether at least one entry states a specific fact that materially helps answer the actual question. Match the operation, conditions and requested outcome. A related topic, a file locator, common wording or general advice alone is insufficient. Withhold the guide if nothing in the text supplies applicable behavior. Decide independently of tool availability. Return only the selected uppercase label."""
PAIRS = (
    ("guided", "base"),
    ("guided", "sheet"),
    ("guided", "always"),
    ("guided", "literal"),
    ("literal", "base"),
    ("ideal", "base"),
)
POPS = (
    ("commerce", "exact"),
    ("openbot", "exact"),
    ("commerce", "broad"),
    ("openbot", "broad"),
    ("dspy", "exact"),
)


def design(n, pop):
    original = rule_dspy.D if n == "dspy" else rule_guides.OUT / n
    guides = read(original / "guides.json")
    study = read(original / "study.json")
    if pop == "exact":
        qs = read(original / "questions.json")
    else:
        qs = closed_transfer.design(n, "controls")[0]
    cfg = {
        "model": MODEL,
        "instruction": PROMPT,
        "minimum_absolute_probability": 0.9,
        "reader_effort": 0,
        "answer_header": worked.HEADER,
        "guides": {a: v["sha256"] for a, v in guides.items()},
        "questions": {k: dependence.digest(v["question"]) for k, v in qs.items()},
    }
    freeze(OUT / f"{n}-{pop}" / "config.json", cfg)
    return qs, guides, study


def literal(text, symbols):
    return any(
        len(s) >= 6 and re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", text)
        for name in symbols
        for s in name.split(" / ")
    )


async def reader(sampler, question, guide, flip, seed):
    yes, no = ("B", "A") if flip else ("A", "B")
    msg = f"{PROMPT}\n\nQuestion:\n{question}\n\nGuide:\n{guide}\n\nA. {('Withhold' if flip else 'Show')} the guide.\nB. {('Show' if flip else 'Withhold')} the guide."
    return await binary(sampler, msg, yes, no, seed)


async def binary(sampler, msg, yes, no, seed):
    ids, _ = render.prompt_tokens(msg, 0)
    ids += worked.HEADER
    res = await sampler.sample(
        prompt=types.ModelInput.from_ints(ids),
        num_samples=1,
        sampling_params=types.SamplingParams(
            temperature=1,
            max_tokens=1,
            seed=seed,
        ),
        topk_sample_logprobs=16,
    )
    seq = res.sequences[0]
    if len(seq.tokens) != 1 or not seq.topk_logprobs or not seq.topk_logprobs[0]:
        raise ValueError(
            "Reader did not return one token and its next-token distribution"
        )
    scores = dict(seq.topk_logprobs[0])
    labs = [render.TOKENIZER.encode_ordinary(l) for l in (yes, no)]
    if any(len(v) != 1 for v in labs):
        raise ValueError("Labels must each be one token")
    py, pn = [math.exp(scores.get(v[0], float("-inf"))) for v in labs]
    return {
        "p_accept": py,
        "p_withhold": pn,
        "input": len(ids),
        "output": 1,
        "sha256": dependence.digest(str(ids)),
    }


async def decisions(n, pop, sampler):
    qs, guides, study = design(n, pop)
    d = OUT / f"{n}-{pop}"
    keys = {(a, k, flip) for a in guides for k in qs for flip in (False, True)}
    dest = d / "reader.jsonl"
    fields = ["arm", "task", "flip"]
    old = ledger(dest, fields, keys)

    async def one(key):
        a, k, flip = key
        outcome = await reader(
            sampler,
            qs[k]["question"],
            guides[a]["text"],
            flip,
            agreement.seed("guide-applicability", n, pop, *key),
        )
        agreement.append(dest, {**dict(zip(fields, key, strict=True)), **outcome})

    await run_all([one(key) for key in sorted(keys - old.keys())])
    rows = ledger(dest, fields, keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete applicability decisions")
    decisions = {}
    for a, g in guides.items():
        syms = [study["sources"][f]["symbol"] for f in g["families"]]
        decisions[a] = {}
        for k, v in qs.items():
            pair = [rows[a, k, f] for f in (False, True)]
            decisions[a][k] = {
                "show": all(r["p_accept"] >= 0.9 for r in pair),
                "input": sum(r["input"] for r in pair),
                "output": 2,
                "literal": bool(literal(v["question"], syms)),
            }
    freeze(d / "decisions.json", decisions)
    print(
        n,
        pop,
        {a: sum(v["show"] for v in rec.values()) for a, rec in decisions.items()},
        flush=True,
    )


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all([decisions(n, p, sampler) for n, p in POPS])


if __name__ == "__main__":
    asyncio.run(main())
