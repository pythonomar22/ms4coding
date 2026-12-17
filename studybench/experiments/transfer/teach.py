"""Run the existing twenty-call teacher with a per-request ledger and an isolated output label."""
import argparse
import asyncio
import random
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import tinker

from ...train import study_teach
from ..confirm.billing import charge, ledger, usage
from .plan import LABEL, NEW, PAID_MODEL, RUNS_DIR, WORK, check, checkpoints, rows

CAP = 110
CALIBRATE = {"smoke": 2, "pilot": 12}


def pool(name):
    root = RUNS_DIR / "study" / name
    already = {q["id"] for q in rows(root / "taught-base.jsonl")}
    data = [q["id"] for q in rows(root / "questions.jsonl") if q.get("round", 1) == 3 and q["id"] not in already]
    if min(500, len(data)) != NEW[name] or len(data) != len(set(data)):
        raise ValueError("Wrong number of unused practice questions")
    return data


def select(name, phase):
    ids = pool(name)
    count = CALIBRATE.get(phase, NEW[name])
    chosen = random.Random(0).sample(ids, count)
    # Python uses different algorithms for different sample sizes. Preserve the main order and seeds.
    prefix = random.Random(0).sample(ids, NEW[name])[:count]
    label = LABEL if chosen == prefix else LABEL + "-" + phase
    return label, chosen


def meter(db, name, ceiling):
    """The SDK returns awaitable samples. Keep failed requests at their full upper bound."""
    sample = tinker.SamplingClient.sample

    async def request(client, *, prompt, sampling_params, num_samples):
        n, limit = prompt.length, sampling_params.max_tokens
        if num_samples != 1 or n > 1_000_000 or not 0 < limit <= 56000:
            raise ValueError("Unexpected request size")
        maximum = charge(n, limit)
        with db:
            db.execute("BEGIN IMMEDIATE")
            if usage(db)[0] + maximum > ceiling:
                raise RuntimeError("Teacher spending limit reached")
            key = db.execute("INSERT INTO usage VALUES (?, ?, NULL, NULL)", (name, maximum)).lastrowid
        response = await sample(client, prompt=prompt, sampling_params=sampling_params, num_samples=num_samples)
        output = len(response.sequences[0].tokens)
        if output > limit:
            raise ValueError("Unexpected token count")
        with db:
            db.execute("UPDATE usage SET usd=?,prefill=?,sample=? WHERE rowid=?", (charge(n, output), n, output, key))
        return response

    return request


async def run(name, phase, concurrency):
    check(name)
    label, chosen = select(name, phase)
    root = RUNS_DIR / "study" / name
    for prior in CALIBRATE:
        if prior == phase:
            break
        earlier, ids = select(name, prior)
        present = {r["id"] for r in rows(root / f"taught-{earlier}.jsonl")}
        if not present.issuperset(ids):
            raise ValueError("Incomplete calibration")
    target = root / f"taught-{label}.jsonl"
    if any(r["id"] not in chosen for r in rows(target)):
        raise ValueError("Unexpected existing data")
    args = SimpleNamespace(codebase=name, rounds="3", exclude="base", model=checkpoints(name, True)["sampler"],
                           base_model=PAID_MODEL, questions=len(chosen), window=1_000_000, budget=20, effort=990,
                           label=label, seed=0, concurrency=concurrency, note=False, notebook=False, aimed=False)
    WORK.mkdir(exist_ok=True, parents=True)
    with closing(ledger(WORK / "teacher.sqlite3")) as db:
        initial = usage(db)[0]
        ceiling = min(CAP, initial + {"smoke": 2, "pilot": 5, "main": CAP}[phase])
        with patch.object(tinker.SamplingClient, "sample", meter(db, name, ceiling)):
            await study_teach.main(args)
        print("Teacher USD across both repositories including reserves", usage(db), flush=True)
    final = [r["id"] for r in rows(target)]
    if len(final) != len(chosen) or set(final) != set(chosen):
        raise ValueError("Missing or duplicated teacher rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NEW)
    parser.add_argument("phase", choices=(*CALIBRATE, "main"))
    parser.add_argument("--concurrency", type=int, default=24, choices=range(1, 65))
    a = parser.parse_args()
    asyncio.run(run(a.name, a.phase, a.concurrency))
