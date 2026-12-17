"""Test a one-token Inkling reader of its own frozen source-note shortlist."""

import asyncio
import math
import re

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from . import agreement, worked
from ..train import dependence, render
from . import explanation_pool as pool
from . import paired_behavior as pb
from . import practice_memory as bm
from . import selective_notes as prior
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/shortlist-reader-v1"
REPOS = (*agreement.REPOS, "dspy")
PROMPT = """Choose a notebook entry for answering the colleague's question. Choose an entry ONLY if it explicitly states the relevant behavior, result, or reason for the specific situation asked about. A similar topic, related function name, or partial keyword overlap is insufficient. If the notes do not establish the answer, choose 0. Return exactly one digit with no explanation."""


def shortlist(bank, index, q):
    docs = bm.rank(bank, q)[:3]
    prototypes = bm.rank({k: {"stem": v} for k, v in index.items() if k in bank}, q)[:3]
    keys = {k for k, score in docs + prototypes if score > 0}
    return sorted(keys, key=lambda k: (agreement.seed("shortlist-order-v1", q, k), k))


def compiled(bank, keys, q):
    menu = "\n\n".join(
        f"{i}. {bank[k]['locator']}\n{bank[k]['note']}" for i, k in enumerate(keys, 1)
    )
    text = (
        PROMPT
        + "\n\nQuestion: "
        + q
        + "\n\n0. None of the entries establishes the answer.\n\n"
        + menu
    )
    ids, _ = render.prompt_tokens(text, 0)
    return ids + worked.HEADER


async def choose(sampler, bank, index, q):
    hits = prior.named_hits(bank, q)
    if hits:
        return {
            "choice": hits[0] if len(hits) == 1 else None,
            "confidence": 1.0,
            "keys": hits,
            "input": 0,
            "output": 0,
            "route": "literal",
        }
    keys = shortlist(bank, index, q)
    if not keys:
        return {
            "choice": None,
            "confidence": 0.0,
            "keys": [],
            "input": 0,
            "output": 0,
            "route": "empty",
        }
    native = compiled(bank, keys, q)
    res = await sampler.sample(
        prompt=types.ModelInput.from_ints(native),
        num_samples=1,
        sampling_params=types.SamplingParams(
            temperature=1, seed=agreement.seed("shortlist-next", q, *keys), max_tokens=1
        ),
        topk_sample_logprobs=16,
    )
    seq = res.sequences[0]
    if not seq.topk_logprobs or not seq.topk_logprobs[0] or len(seq.tokens) != 1:
        raise ValueError("Native next-token probabilities unavailable")
    alternatives = sorted(seq.topk_logprobs[0], key=lambda t: (-t[1], t[0]))
    token, lp = alternatives[0]
    dec = render.TOKENIZER.decode([token])
    d = int(dec) if len(dec) == 1 and dec in "123456" else 0
    selected = keys[d - 1] if 1 <= d <= len(keys) else None
    return {
        "choice": selected,
        "confidence": math.exp(lp) if selected else 0.0,
        "keys": keys,
        "input": len(native),
        "output": 1,
        "route": "reader",
        "first": dec,
        "top": alternatives,
        "prompt_sha256": dependence.digest(str(native)),
    }


def apply(result, threshold):
    if result["route"] == "literal":
        return result["choice"]
    return (
        result["choice"]
        if threshold is not None and result["confidence"] >= threshold
        else None
    )


def prompt_record(r):
    note = r["note"]
    for v in sorted(
        {r["qual"], r["qual"].split(".")[-1], r["path"]}, key=len, reverse=True
    ):
        note = re.sub(
            r"(?<!\w)" + re.escape(v) + r"(?!\w)",
            "this operation",
            note,
            flags=re.IGNORECASE,
        )
    return prior.PROMPT + "\n\n" + note


async def fresh(name, sampler, bank, old):
    root = OUT / name
    expected = {(k,) for k in bank}
    path = root / "fresh.jsonl"
    done = ledger(path, ["id"], expected)

    async def one(k):
        a, u = await pool.completion(
            sampler,
            prompt_record(bank[k]),
            agreement.seed("shortlist-fresh-study-v1", name, k),
            2200,
            temperature=0.8,
        )
        q = prior.eligible_question(a, bank[k]["qual"], u["cut"])
        if q and any(k in o and bm.terms(o[k]) == bm.terms(q) for o in old.values()):
            q = None
        agreement.append(path, {"id": k, "question": q, "raw": a, "usage": u})

    await pb.run_all([one(k) for k in bank if (k,) not in done])
    rows = ledger(path, ["id"], expected)
    if rows.keys() != expected:
        raise ValueError("Missing fresh study examples")
    return {k: r["question"] for (k,), r in rows.items() if r["question"]}


async def run_phase(name, sampler, bank, index, questions, phase):
    path = OUT / name / (phase + ".jsonl")
    keys = {(k, p) for k in questions for p in (True, False)}
    old = ledger(path, ["id", "present"], keys)

    async def one(k, p):
        leaf = bank[k]["qual"].rsplit(".", 1)[-1]
        frame = (
            bank
            if p
            else {d: r for d, r in bank.items() if r["qual"].rsplit(".", 1)[-1] != leaf}
        )
        q = questions[k]
        r = await choose(sampler, frame, index, q)
        agreement.append(
            path, {"id": k, "present": p, "question_sha256": dependence.digest(q), **r}
        )

    await pb.run_all([one(k, p) for k, p in sorted(keys - old.keys())])
    rows = ledger(path, ["id", "present"], keys)
    if rows.keys() != keys:
        raise ValueError("Study reader grid incomplete")
    return [
        {"target": r["id"], "margin": r["confidence"], **r}
        for _, r in sorted(rows.items())
    ]


async def study(name, sampler):
    bank, old = prior.study_data(name)
    root = OUT / name
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "selector": PROMPT,
            "generation": prior.PROMPT,
            "bank": {k: dependence.digest(r["note"]) for k, r in bank.items()},
            "roles": {
                "index": "index",
                "calibration": "calibrate",
                "test": "shortlist-fresh-study-v1",
            },
        },
    )
    cal, new = await asyncio.gather(
        run_phase(name, sampler, bank, old["index"], old["calibrate"], "calibration"),
        fresh(name, sampler, bank, old),
    )
    threshold = prior.fit(cal)
    freeze(
        root / "cutoff.json",
        {"threshold": threshold, "calibration": prior.stats(cal, threshold)},
    )
    test = await run_phase(name, sampler, bank, old["index"], new, "test")
    s = prior.stats(test, threshold)
    true = [r for r in test if r["present"]]
    s.update(
        shortlist_recall=sum(r["target"] in r["keys"] for r in true) / len(true),
        mean_selector_input=sum(r["input"] for r in test) / len(test),
        mean_selector_output=sum(r["output"] for r in test) / len(test),
    )
    ok = (
        s["correct"] >= 6
        and s["precision"] >= 0.75
        and s["recall"] >= 0.2
        and s["false_accept_rate"] <= 0.15
    )
    result = {
        "threshold": threshold,
        "calibration": prior.stats(cal, threshold),
        "test": s,
        "advance": ok,
    }
    freeze(root / "result.json", result)
    print(name, result, flush=True)
    return result


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    rs = await pb.run_all([study(n, s) for n in REPOS])
    freeze(
        OUT / "analysis" / "decision.json",
        {
            "advance": all(r["advance"] for r in rs),
            "repositories": dict(zip(REPOS, rs, strict=True)),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
