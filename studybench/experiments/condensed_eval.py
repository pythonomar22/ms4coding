"""Evaluate fixed-cost original-sheet summaries with contemporaneous native controls."""

import argparse
import asyncio
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, oracle_locations
from ..train import dependence
from . import checkpoint_effort as ck
from . import condensed_sheets as study
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

KINDS = ("rewrite", "extract", "foreign")
PAIRS = (
    [("rewrite", b) for b in ("base", "sheet", "extract", "foreign")]
    + [("extract", "base"), ("foreign", "base")]
    + [(a + "-" + d, "base") for a in KINDS for d in study.DRAWS]
)
SEED = 118052


@cache
def design(n, pop, folder):
    _, (qs, controls, prior) = ck.design(n, pop, "controls")
    other = next(x for x in agreement.REPOS if x != n)
    books = {r: read(folder / r / "study.json")["editions"] for r in (n, other)}
    texts = dict(controls)
    hashes = {}
    for a in KINDS:
        for d in study.DRAWS:
            source, key = (other, "rewrite") if a == "foreign" else (n, a)
            text = books[source][d][key]
            arm = a + "-" + d
            texts[arm] = dict.fromkeys(qs, text)
            hashes[arm] = dependence.digest(text)
    cfg = {
        **prior,
        "seed": SEED,
        "notebooks": hashes,
        "method": "condense an existing 50-call sheet",
        "final_effort": 900,
    }
    root = folder / (n + "-" + pop)
    freeze(root / "config.json", cfg)
    return root, (qs, texts, cfg)


def summary(pt, bs):
    return ev.drop_unused(stats.interval_report(pt, bs, PAIRS))


def report(folder):
    results = {}
    values = {}
    for n in agreement.REPOS:
        for p in ck.COHORTS:
            root, ex = design(n, p, folder)
            data, defs, inv = ev.data_for_report(n, folder=root, design=ex)
            pt, bs = oracle_locations.distribute(data, defs, n, p)
            for a in KINDS:
                for d in (pt, *bs.values()):
                    d[a] = np.mean(
                        [d[a + "-" + version] for version in study.DRAWS], axis=0
                    )
            values[n, p] = pt, bs
            r = summary(pt, bs)
            r.update(questions=len(defs), source_families=len(set(defs)), episodes=inv)
            write_json(root / "result.json", r)
            results[n, p] = r
    pooled = {}
    for p in ck.COHORTS:
        group = [values[n, p] for n in agreement.REPOS]
        pt = {a: np.mean([r[0][a] for r in group], axis=0) for a in group[0][0]}
        bs = {
            m: {a: np.mean([r[1][m][a] for r in group], axis=0) for a in pt}
            for m in ("task", "definition")
        }
        pooled[p] = summary(pt, bs)
    cs = [results[n, "primary"]["conditions"] for n in agreement.REPOS]
    effect = pooled["primary"]["contrasts"]["rewrite minus base"]["E2"]
    checks = {
        "both_references": all(
            v["rewrite"]["E2"] > max(v["base"]["E2"], v["sheet"]["E2"]) for v in cs
        ),
        "positive_three": effect["delta"] >= 3 and effect["definition_95"][0] > 0,
        "k5_accuracy": all(
            v["rewrite"]["k5_passed"] >= v["base"]["k5_passed"] - 0.05 for v in cs
        ),
        "practical": pooled["secondary"]["contrasts"]["rewrite minus base"]["E2"][
            "delta"
        ]
        >= 0,
    }
    write_json(
        folder / "analysis/decision.json",
        {"results": pooled, "checks": checks, "advance": all(checks.values())},
    )
    print("Primary", effect, "checks", checks, flush=True)


async def main(only, evidence_first):
    folder = (
        ROOT / "runs/train/condensed-cheatsheets-evidence-first-v1"
        if evidence_first
        else study.OUT
    )
    if not read(folder / "analysis/supply.json")["applications"]:
        print("Study did not qualify for evaluation")
        return
    jobs = [(n, design(n, p, folder)) for n in agreement.REPOS for p in ck.COHORTS]
    if not only:
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                ev.run(
                    n, sampler, folder=root, design=ex, observe=oracle_locations.observe
                )
                for n, (root, ex) in jobs
            ]
        )
    report(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--evidence-first", action="store_true")
    args = p.parse_args()
    asyncio.run(main(args.report_only, args.evidence_first))
