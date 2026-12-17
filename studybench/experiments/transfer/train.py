"""Verify study data and price the exact continuation before using the original SFT runner."""
import argparse
import asyncio
import json
import random
from collections import Counter
from dataclasses import asdict

from ...train import sft, study_teach
from ..confirm.freeze import protect, sha
from .plan import CANDIDATES, DOC, LABEL, NEW, PAID_MODEL, RUNS_DIR, check, checkpoints, rows
from .teach import select

CAP = 185
KINDS = ("exam-taught,exam-closed,exam-search,exam-recall,note-situation,"
         "note-question,note-search,note-what,note-where")


def config(name):
    cap = dict(units=1500, per_unit=3, per_question=1) if name == "openclaw" else {}
    return sft.Config(codebase=name, run=CANDIDATES[name], rounds=2, worked=True, wide_answers=True,
                      tidy=True, recite=6, taught=f"base,{LABEL}", replay=0, dose="exam-taught=1",
                      kinds=KINDS, max_tokens=60000, epochs=3, lr=2e-4, batch_tokens=120000, seed=0,
                      ttl_days=14, save_state=True, from_state=checkpoints(name, True)["state"],
                      base_model=PAID_MODEL, **cap)


def audit(name):
    """Only validate the frozen material. No changes or extra filtering on the held-back repositories."""
    root = RUNS_DIR / "study" / name
    material = {r["id"]: r for r in rows(root / "questions.jsonl")}
    seen, totals = set(), {}
    for label, budget in (("base", 5), (LABEL, 20)):
        path = root / f"taught-{label}.jsonl"
        ids, counts, rejections = set(), Counter(), Counter()
        for r in rows(path):
            q = material[r["id"]]
            if q["id"] in seen or q.get("round") != 3 or r["budget"] != budget or r.get("notebook"):
                raise ValueError(f"Duplicated or out-of-scope material in {path}")
            ids.add(q["id"])
            seen.add(q["id"])
            if not r["kept"]:
                rejections[r["why"]] += 1
                continue
            messages = r["messages"]
            t, s = r["teacher"], r["student"]
            if (r.get("effort") != 990 or not t["whole"] or t["mark"] < study_teach.KEEP
                    or (s["mark"] is not None and t["mark"] < s["mark"])
                    or messages[1]["content"] != q["question"] or not messages[2].get("given")):
                raise ValueError(f"Invalid retained row {q['id']}")
            counts["kept"] += 1
            for transcript, _, thinking in study_teach.examples(r):
                if not any(m.get("given") for m in transcript):
                    raise ValueError("Unmasked opening")
                counts["reasoning" if thinking else "actions"] += 1
        if budget == 20 and ids != set(select(name, "main")[1]):
            raise ValueError("Wrong twenty-call practice sample")
        totals[label] = dict(attempts=len(ids), sha256=sha(path), rejected=dict(rejections), **counts)
    return totals


async def price(cfg):
    train, held, too_long = await sft.material(cfg)
    if not train or held:
        raise ValueError("Expected the full training mix with no validation holdout")
    rng = random.Random(cfg.seed)
    probe = rng.sample(train, min(sft.PROBE, len(train)))
    steps = sum(len(sft.batches(rng.sample(train, len(train)), cfg.batch, cfg.batch_tokens))
                for _ in range(cfg.epochs))
    tokens = sum(d.model_input.length for d in train) * cfg.epochs
    checks = sum(d.model_input.length for d in probe) * (cfg.epochs + 1)
    return dict(examples=len(train), too_long=too_long, steps=steps, train_tokens=tokens, probe_tokens=checks,
                digest=sft.digest(train), estimated_usd=(tokens + checks) * .75 / 1e6)


async def main(name, launch):
    check(name)
    cfg = config(name)
    sources = audit(name)
    path = DOC / f"{name}-material.json"
    if launch and not path.exists():
        raise ValueError("Run the offline material check first")
    stats = await price(cfg)
    protect(path, dict(config=asdict(cfg), sources=sources, plan=stats))
    print(name, stats, flush=True)
    if launch:
        plans = [json.loads((DOC / f"{n}-material.json").read_text()) for n in NEW]
        if sum(p["plan"]["estimated_usd"] for p in plans) > CAP:
            raise ValueError("Continuation cost exceeds allocation")
        await sft.main(cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=NEW)
    p.add_argument("--launch", action="store_true")
    args = p.parse_args()
    asyncio.run(main(args.name, args.launch))
