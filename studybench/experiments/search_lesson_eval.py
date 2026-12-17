"""Native k5 evaluation of two independent search-lesson assets and their controls."""

import argparse
import asyncio
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, coverage_eval, oracle_locations, search_lessons
from ..train import dependence
from . import checkpoint_effort as ck
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = search_lessons.OUT
CONDITIONS = ("real", "rotated", "foreign")
PAIRS = [
    ("real", b) for b in ("base", "sheet", "sheet_tools", "rotated", "foreign")
] + [(f"real-{d}", "base") for d in search_lessons.DRAWS]


@cache
def design(n, pop):
    root = OUT / f"{n}-{pop}"
    _, (qs, _, cfg) = ck.design(n, pop, "controls")
    other = next(x for x in agreement.REPOS if x != n)
    guides = {
        r: read(OUT / r / "publication-result.json")["guides"] for r in (n, other)
    }
    texts = {}
    for d in search_lessons.DRAWS:
        for arm in CONDITIONS:
            source, kind = (other, "real") if arm == "foreign" else (n, arm)
            texts[f"{arm}-{d}"] = guides[source][f"{kind}-{d}"]
    cfg = {
        **cfg,
        "budgets": [5],
        "study_guides": {
            k: dependence.digest(v) if v else None for k, v in texts.items()
        },
        "direct": "archived no-study",
        "guide_applies_when": "tools available at episode opening",
    }
    freeze(root / "config.json", cfg)
    return root, (qs, {a: dict.fromkeys(qs, t) for a, t in texts.items()}, cfg)


def add_repetitions(pt, bs):
    for condition in CONDITIONS:
        for v in (pt, *bs.values()):
            v[condition] = np.mean(
                [v[f"{condition}-{d}"] for d in search_lessons.DRAWS], axis=0
            )


def report():
    by = {}
    points = {}
    for n in agreement.REPOS:
        for pop in ck.COHORTS:
            root, ex = design(n, pop)
            sel, defs, counts = ev.data_for_report(n, folder=root, design=ex)
            original, base_defs, baseline_counts = ck.validate(
                n, pop, "controls", ck.design(n, pop, "controls")
            )
            if defs != base_defs:
                raise ValueError("Search cohort mismatch")
            all_data = dict(original)
            for a, v in sel.items():
                if v.shape[1] != 1:
                    raise ValueError("Search asset received a tool-free trial")
                all_data[a] = np.concatenate((original["base"][:, :1], v), axis=1)
            all_data["sheet_tools"] = np.concatenate(
                (original["base"][:, :1], original["sheet"][:, 1:]), axis=1
            )
            pt, bs = oracle_locations.distribute(all_data, defs, n, pop)
            add_repetitions(pt, bs)
            points[n, pop] = pt, bs
            s = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
            q, sheets, _ = ex
            keys = {(a, k, 5, i) for a in sheets for k in q for i in (0, 1)}
            rows = ledger(
                root / "answers.jsonl", ["arm", "task", "budget", "sample"], keys
            )
            observed = {}
            for a in sheets:
                vals = [r for (cond, k, b, i), r in rows.items() if cond == a]
                have = [
                    r["observation_metrics"] for r in vals if "observation_metrics" in r
                ]
                observed[a] = {
                    "episodes": len(vals),
                    "reach_logged": len(have),
                    "mean_tool_calls": float(np.mean([r["tool_calls"] for r in vals])),
                    "any_span": float(np.mean([x["any_span"] for x in have]))
                    if have
                    else None,
                }
            s.update(
                inventory={**counts, **baseline_counts},
                k5_search=observed,
                questions=len(q),
                source_definitions=len(set(defs)),
            )
            write_json(root / "result.json", s)
            by[n, pop] = s
    pooled = {}
    for pop in ck.COHORTS:
        draw = [points[n, pop] for n in agreement.REPOS]
        pt = {a: np.mean([p[a] for p, _ in draw], axis=0) for a in draw[0][0]}
        bs = {
            c: {a: np.mean([b[c][a] for _, b in draw], axis=0) for a in pt}
            for c in ("task", "definition")
        }
        pooled[pop] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    base = pooled["primary"]["contrasts"]["real minus base"]["E2"]
    cs = [by[n, "primary"]["conditions"] for n in agreement.REPOS]
    checks = {
        "both_baselines": all(
            v["real"]["E2"] > max(v["base"]["E2"], v["sheet"]["E2"]) for v in cs
        ),
        "positive_three": base["delta"] >= 3 and base["definition_95"][0] > 0,
        "retain_k5": all(
            v["real"]["k5_passed"] >= v["base"]["k5_passed"] - 0.05 for v in cs
        ),
        "practical": pooled["secondary"]["contrasts"]["real minus base"]["E2"]["delta"]
        >= 0,
    }
    write_json(
        OUT / "analysis/decision.json",
        {"results": pooled, "checks": checks, "advance": all(checks.values())},
    )
    print("Search lessons", base, checks, flush=True)


async def main(only):
    if not read(OUT / "analysis/publication-study.json")["advance"]:
        print("No qualifying search guides", flush=True)
        return
    exps = {(n, p): design(n, p) for n in agreement.REPOS for p in ck.COHORTS}
    if not only:
        load_dotenv(ROOT / ".env")
        client = tinker.ServiceClient()
        sampler = await client.create_sampling_client(base_model=MODEL)
        jobs = []
        for (n, p), (root, ex) in exps.items():
            oldroot, orig = ck.design(n, p, "controls")
            baseline = tuple(
                coverage_eval.source_rows(
                    ck.archived(n, p, "controls") or oldroot, orig, f
                )
                for f in ("answers.jsonl", "grades.jsonl")
            )
            jobs.append(
                ev.run(
                    n,
                    sampler,
                    folder=root,
                    design=ex,
                    baseline=baseline,
                    observe=oracle_locations.observe,
                )
            )
        await run_all(jobs)
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
