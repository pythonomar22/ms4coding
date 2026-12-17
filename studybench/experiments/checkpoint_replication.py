"""Repeat the two saved weight recipes with fresh native inference seeds and pool trial means."""

import argparse
import asyncio
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, coverage_eval, oracle_locations
from . import checkpoint_effort as ck
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/checkpoint-inference-replication-v1"
SEED = 34109
GROUPS = ("controls", "closed", "agentic")
TREATMENTS = ("closed", "agentic")
ROUNDS = ("original", "repeat", "pooled")
KEYS = ("base", "sheet", *TREATMENTS)
PAIRS = [
    (a + "_" + r, b + "_" + r)
    for r in ROUNDS
    for a in TREATMENTS
    for b in ("base", "sheet")
]


@cache
def design(n, p, g):
    _, (q, sheets, old) = ck.design(n, p, g)
    if old["samples"] != 2 or old["seed"] == SEED:
        raise ValueError("Expected two original draws at a different seed")
    for k in q:
        for b in old["budgets"]:
            prev = {
                agreement.seed("explanatory-answer", old["seed"], n, k, b, i)
                for i in range(2)
            }
            new = {
                agreement.seed("explanatory-answer", SEED, n, k, b, i) for i in range(2)
            }
            if len(new) != 2 or prev & new:
                raise ValueError("Inference seed collision")
    root = OUT / f"{n}-{p}" / g
    cfg = {**old, "seed": SEED, "original_seed": old["seed"]}
    freeze(root / "config.json", cfg)
    return root, (q, sheets, cfg)


def validated(n, p, g):
    root, exp = design(n, p, g)
    for file, field, expect in (
        ("answers.jsonl", "sampler_checkpoint", exp[2].get("sampler_checkpoint")),
        ("grades.jsonl", "judge_model", MODEL),
    ):
        rows = coverage_eval.source_rows(root, exp, file)
        if any(r.get(field) != expect or r.get("reused") for r in rows.values()):
            raise ValueError("Repeat used another checkpoint, judge or archived answer")
    return ev.data_for_report(n, folder=root, design=exp)


def summary(pt, bs):
    report = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    change = {}
    for a in TREATMENTS:

        def delta(d, a=a):
            return (
                d[a + "_repeat"][..., 0]
                - d["base_repeat"][..., 0]
                - d[a + "_original"][..., 0]
                + d["base_original"][..., 0]
            )

        change[a] = {
            "point": float(delta(pt)),
            "source_95": np.quantile(delta(bs["definition"]), [0.025, 0.975]).tolist(),
        }
    report["change_in_effect_across_inference_seeds"] = change
    return report


def report():
    per = {}
    vals = {}
    for n in agreement.REPOS:
        for p in ck.COHORTS:
            data = {}
            defs = None
            inv = {}
            for g in GROUPS:
                original, old_ids, _ = ck.validate(n, p, g, ck.design(n, p, g))
                new, new_ids, counts = validated(n, p, g)
                if (
                    old_ids != new_ids
                    or (defs is not None and defs != old_ids)
                    or original.keys() != new.keys()
                ):
                    raise ValueError("Unaligned treatment samples")
                defs = old_ids
                for a in original:
                    data[a + "_pooled"] = (original[a] + new[a]) / 2
                    data[a + "_original"] = original[a]
                    data[a + "_repeat"] = new[a]
                inv.update(counts)
            pt, bs = oracle_locations.distribute(data, defs, n, p)
            vals[n, p] = pt, bs
            s = summary(pt, bs)
            s.update(
                new_inference_inventory=inv,
                questions=len(defs),
                source_families=len(set(defs)),
            )
            per[n, p] = s
            write_json(OUT / f"{n}-{p}" / "result.json", s)
    pooled = {}
    for p in ck.COHORTS:
        group = [vals[n, p] for n in agreement.REPOS]
        pt = {a: np.mean([x[a] for x, _ in group], axis=0) for a in group[0][0]}
        bs = {
            m: {a: np.mean([x[m][a] for _, x in group], axis=0) for a in pt}
            for m in ("task", "definition")
        }
        pooled[p] = summary(pt, bs)
    checks = {}
    for a in TREATMENTS:
        primary = pooled["primary"]["contrasts"]
        main = primary[a + "_pooled minus base_pooled"]["E2"]
        cs = [per[n, "primary"]["conditions"] for n in agreement.REPOS]
        checks[a] = {
            "repeat_positive": primary[a + "_repeat minus base_repeat"]["E2"]["delta"]
            > 0,
            "pooled_evidence": main["delta"] >= 3 and main["definition_95"][0] > 0,
            "both_controls": all(
                c[a + "_pooled"]["E2"]
                > max(c["base_pooled"]["E2"], c["sheet_pooled"]["E2"])
                for c in cs
            ),
            "retain_k5": all(
                c[a + "_pooled"]["k5_passed"] >= c["base_pooled"]["k5_passed"] - 0.05
                for c in cs
            ),
            "practical": pooled["secondary"]["contrasts"][
                a + "_pooled minus base_pooled"
            ]["E2"]["delta"]
            >= 0,
        }
    write_json(
        OUT / "analysis/decision.json",
        {
            "results": pooled,
            "checks": checks,
            "advance": {a: all(x.values()) for a, x in checks.items()},
        },
    )
    print("Repeat outcomes", checks, flush=True)


async def main(only):
    jobs = {
        (n, p, g): design(n, p, g)
        for n in agreement.REPOS
        for p in ck.COHORTS
        for g in GROUPS
    }
    if not only:
        load_dotenv(ROOT / ".env")
        svc = tinker.ServiceClient()
        requests = {
            (n, g): exp[2]["sampler_checkpoint"]
            for (n, p, g), (_, exp) in jobs.items()
            if g != "controls"
        }
        paths = sorted(set(requests.values()))
        clients = await run_all(
            [svc.create_sampling_client(base_model=MODEL)]
            + [svc.create_sampling_client(model_path=v) for v in paths]
        )
        bypath = dict(zip(paths, clients[1:], strict=True))
        base = clients[0]
        await run_all(
            [
                ev.run(
                    n,
                    base if g == "controls" else bypath[requests[n, g]],
                    folder=root,
                    design=exp,
                    judge_sampler=base,
                    observe=oracle_locations.observe,
                )
                for (n, p, g), (root, exp) in jobs.items()
            ]
        )
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
