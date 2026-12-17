"""Use a costed applicability check on the study notebook's two automatically retrieved passages."""

import asyncio
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, upstream_study
from ..train import dependence
from . import explanation_eval as ev
from . import guide_applicability as gating
from . import memory_replica_report as stats
from . import paired_passages as passages
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/retrieved-guide-applicability-v1"
POPS = [(n, "new") for n in agreement.REPOS] + [(n, "prior") for n in passages.REPOS]
PAIRS = (
    ("gated", "base"),
    ("gated", "sheet"),
    ("gated", "passages"),
    ("passages", "base"),
)


def design(n, pop):
    original = passages.design(n)
    if pop == "prior":
        return original
    root = upstream_study.OUT / n
    audit = read(root / "source-audit.json")
    q = {
        k: x["first"]
        for k, x in read(root / "questions.json").items()
        if audit[k]["suitable"]
    }
    full = next(iter(original[1]["sheet"].values()))
    text, chosen = passages.retrieve(n, q)
    ss = {"base": dict.fromkeys(q), "sheet": dict.fromkeys(q, full), "passages": text}
    cfg = {
        **original[2],
        "seed": 94177,
        "tasks": {
            k: {
                "definition": v["definition"],
                "question_sha256": dependence.digest(v["question"]),
                "rubric_sha256": dependence.digest(json.dumps(v, sort_keys=True)),
                "selected": chosen[k],
            }
            for k, v in q.items()
        },
    }
    freeze(OUT / f"{n}-{pop}" / "evaluation.json", cfg)
    return q, ss, cfg


async def routes(n, pop, sampler, exp, *, folder=None):
    q, ss, cfg = exp
    root = folder or OUT / f"{n}-{pop}"
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "instruction": gating.PROMPT,
            "threshold": 0.9,
            "population": pop,
            "seed": cfg["seed"],
            "tasks": {
                k: {
                    "question": dependence.digest(v["question"]),
                    "text": dependence.digest(ss["passages"][k])
                    if ss["passages"][k]
                    else None,
                }
                for k, v in q.items()
            },
        },
    )
    dest = root / "reader.jsonl"
    keys = {(k, flip) for k in q if ss["passages"][k] for flip in (False, True)}
    old = ledger(dest, ["task", "flip"], keys)

    async def one(k, flip):
        v = await gating.reader(
            sampler,
            q[k]["question"],
            ss["passages"][k],
            flip,
            agreement.seed("retrieved-applicability", n, pop, k, flip),
        )
        agreement.append(dest, {"task": k, "flip": flip, **v})

    await run_all([one(*key) for key in sorted(keys - old.keys())])
    rows = ledger(dest, ["task", "flip"], keys)
    if rows.keys() != keys:
        raise ValueError("Missing reader output")
    decisions = {}
    for k in q:
        pair = [rows[k, f] for f in (False, True)] if ss["passages"][k] else []
        decisions[k] = {
            "show": bool(pair) and all(r["p_accept"] >= 0.9 for r in pair),
            "input": sum(r["input"] for r in pair),
            "output": len(pair),
        }
    freeze(root / "decisions.json", decisions)
    print(
        n,
        pop,
        "accepted",
        sum(r["show"] for r in decisions.values()),
        "/",
        len(q),
        flush=True,
    )


def report(n, pop):
    root = OUT / f"{n}-{pop}"
    exp = design(n, pop)
    qs = exp[0]
    source_root = root if pop == "new" else passages.OUT / n
    arrays, defs, inventory = ev.data_for_report(n, folder=source_root, design=exp)
    arrays = {k: arrays[k] for k in ("base", "sheet", "passages")}
    ds = read(root / "decisions.json")
    ids = sorted(qs)
    shown = np.array([ds[k]["show"] for k in ids])
    x = np.where(shown[:, None, None], arrays["passages"], arrays["base"]).copy()
    inputs = np.array([ds[k]["input"] for k in ids])[:, None]
    outputs = np.array([ds[k]["output"] for k in ids])[:, None]
    x[:, :, 2] += inputs / 6 + outputs
    x[:, :, 3] += inputs
    x[:, :, 4] += outputs
    arrays["gated"] = x
    if pop == "new":
        modules = [v.split("::", 1)[0] for v in defs]
    elif n == "dspy":
        modules = [k.split("::", 1)[0] for k in ids]
    else:
        modules = defs
    pt, bs = stats.distribution(
        arrays, modules, agreement.seed("retrieved-applicability-ci", n, pop)
    )
    res = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    res.update(
        accepted=int(shown.sum()),
        questions=len(qs),
        clusters=len(set(modules)),
        inventory=inventory,
        reader_cost=float((inputs / 6 + outputs).mean()),
    )
    write_json(root / "result.json", res)
    return pt, bs


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    jobs = []
    for n, pop in POPS:
        exp = design(n, pop)
        jobs.append(routes(n, pop, sampler, exp))
        if pop == "new":
            jobs.append(ev.run(n, sampler, folder=OUT / f"{n}-{pop}", design=exp))
    await run_all(jobs)
    vals = {(n, pop): report(n, pop) for n, pop in POPS}
    keys = [(n, "new") for n in agreement.REPOS]
    pt = {a: np.mean([vals[k][0][a] for k in keys], axis=0) for a in vals[keys[0]][0]}
    bs = {
        c: {a: np.mean([vals[k][1][c][a] for k in keys], axis=0) for a in pt}
        for c in ("task", "definition")
    }
    res = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    conditions = [
        read(OUT / f"{n}-new/result.json")["conditions"] for n in agreement.REPOS
    ]
    third = read(OUT / "dspy-prior/result.json")["conditions"]
    res["advance"] = bool(
        all(
            c["gated"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])
            and c["gated"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
            for c in conditions
        )
        and res["contrasts"]["gated minus base"]["E2"]["definition_95"][0] > 0
        and third["gated"]["E2"] > third["base"]["E2"]
    )
    write_json(OUT / "analysis/decision.json", res)
    print(
        "Fresh scope",
        res["advance"],
        res["contrasts"]["gated minus base"]["E2"],
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
