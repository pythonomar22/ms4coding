"""Evaluate archived closed-book, all-turn and final-only checkpoints using one fixed base judge."""

import argparse
import asyncio
import json
from collections import Counter

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, note_ceiling
from . import explanation_eval as ev
from . import memory_replica_report as stats
from . import paired_behavior as pb
from . import paired_note_eval as paired
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/checkpoint-explanation-v1"
RUNS = {"all": "turn-all-s0", "final": "turn-final-s0", "closed": "opsd-2"}
PAIRS = [(a, b) for a in RUNS for b in ("base", "sheet")] + [
    ("all", "final"),
    ("all", "closed"),
]


def folder(n, a):
    return OUT / a / n


def design(n, a):
    q, _, cfg = paired.design(n)
    saved = ROOT / "runs/train" / RUNS[a] / n / "checkpoints.jsonl"
    ck = list(map(json.loads, saved.read_text().splitlines()))[-1]
    if "/sampler_weights/" not in ck["sampler"] or not ck["sampler"].endswith(
        f"/{RUNS[a]}-{n}-final"
    ):
        raise ValueError("Unexpected sampler checkpoint")
    steps = {
        "all": {"commerce": 4, "openbot": 1},
        "final": {"commerce": 4, "openbot": 1},
        "closed": {"commerce": 10, "openbot": 16},
    }
    if ck["step"] != steps[a][n]:
        raise ValueError("Checkpoint exposure changed")
    cfg = {
        **cfg,
        "arms": [a],
        "model": MODEL,
        "sampler_checkpoint": ck["sampler"],
        "judge_model": MODEL,
        "training_run": RUNS[a],
        "updates": ck["step"],
        "tasks": {
            k: {f: v for f, v in r.items() if f != "selected"}
            for k, r in cfg["tasks"].items()
        },
    }
    cfg.pop("threshold")
    freeze(folder(n, a) / "config.json", cfg)
    return q, {a: dict.fromkeys(q)}, cfg


async def one(n, a, service, judge):
    cfg = design(n, a)
    sampler = await service.create_sampling_client(
        model_path=cfg[2]["sampler_checkpoint"]
    )
    await ev.run(n, sampler, design=cfg, folder=folder(n, a), judge_sampler=judge)
    arrays(n, a)
    print("verified", n, a, flush=True)


def arrays(n, a):
    cfg = design(n, a)
    root = folder(n, a)
    keys = {(a, k, b, i) for k in cfg[0] for b in (0, 5) for i in range(2)}
    fields = ["arm", "task", "budget", "sample"]
    for fn, col, expected in (
        ("answers.jsonl", "sampler_checkpoint", cfg[2]["sampler_checkpoint"]),
        ("grades.jsonl", "judge_model", MODEL),
    ):
        rows = ledger(root / fn, fields, keys)
        if rows.keys() != keys or any(
            r.get(col) != expected or r.get("reused") for r in rows.values()
        ):
            raise ValueError("Adapter or grader provenance incomplete")
    return ev.data_for_report(n, folder=root, design=cfg)


def report():
    pooled = {}
    repos = {}
    for n in agreement.REPOS:
        q, s, cfg = paired.design(n)
        av, defs, inv = ev.data_for_report(n, folder=paired.OUT / n, design=(q, s, cfg))
        coll = {a: av[a] for a in ("base", "sheet")}
        inv = {a: inv[a] for a in coll}
        for a in RUNS:
            x, d, g = arrays(n, a)
            if d != defs:
                raise ValueError("Different definition order in paired grids")
            coll.update(x)
            inv.update(g)
        keys = sorted(q)
        out = {"inventory": inv, "variants": {}}
        for label in ("unnamed", "named"):
            for clean in (False, True):
                group = label + ("-audited" if clean else "")
                ix = [
                    i
                    for i, k in enumerate(keys)
                    if k.endswith("-" + label)
                    and (not clean or note_ceiling.acceptable(k))
                ]
                subjects = [defs[i] for i in ix]
                if len(Counter(subjects)) != len(ix):
                    raise ValueError("Duplicate subject in paired presentation")
                pt, bs = stats.distribution(
                    {a: x[ix] for a, x in coll.items()},
                    subjects,
                    agreement.seed("checkpoint-explanation-ci", n),
                )
                pooled[n, group] = pt, bs
                out["variants"][group] = ev.drop_unused(
                    stats.interval_report(pt, bs, PAIRS)
                )
                out["variants"][group]["definitions"] = len(ix)
        repos[n] = out
        write_json(OUT / "analysis" / (n + ".json"), out)
        print(
            n,
            {
                a: round(v["E2"], 2)
                for a, v in out["variants"]["unnamed"]["conditions"].items()
            },
            flush=True,
        )
    out = {}
    for group in repos[agreement.REPOS[0]]["variants"]:
        pt = {
            a: np.mean([pooled[n, group][0][a] for n in agreement.REPOS], axis=0)
            for a in coll
        }
        bs = {
            g: {
                a: np.mean([pooled[n, group][1][g][a] for n in agreement.REPOS], axis=0)
                for a in coll
            }
            for g in ("task", "definition")
        }
        out[group] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    effect = out["unnamed"]["contrasts"]["all minus base"]["E2"]
    ok = effect["delta"] >= 3 and effect["definition_95"][0] > 0
    for r in repos.values():
        c = r["variants"]["unnamed"]["conditions"]
        ok = (
            ok
            and c["all"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])
            and c["all"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
        )
    write_json(
        OUT / "analysis" / "decision.json",
        {"primary": "all", "advance": bool(ok), "variants": out},
    )
    print("primary all minus base", effect, "advance", ok, flush=True)


async def main(report_only):
    if not report_only:
        load_dotenv(ROOT / ".env")
        service = tinker.ServiceClient()
        judge = await service.create_sampling_client(base_model=MODEL)
        await pb.run_all(
            [one(n, a, service, judge) for n in agreement.REPOS for a in RUNS]
        )
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
