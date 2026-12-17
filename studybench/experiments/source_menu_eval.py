"""Evaluate qualified file menus with the selector charged on each tool-enabled episode."""

import argparse
import asyncio
from collections import Counter
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import address_study, agreement, coverage_eval, oracle_locations, source_menu
from ..train import dependence
from . import checkpoint_effort as ck
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = source_menu.OUT


def display(selected):
    if not selected:
        return None
    return (
        oracle_locations.INTRO
        + "\n"
        + "\n".join(p + (f":{line}  {s}" if s else "") for p, line, s in selected)
    )


@cache
def design(n, pop):
    root = OUT / f"{n}-{pop}"
    _, (q, _, cfg) = ck.design(n, pop, "controls")
    passed = read(OUT / "analysis/screen.json")["qualifies"]
    sheets = {}
    charged = {}
    order = sorted(q, key=lambda k: agreement.seed("file-menu-placebo", n, pop, k))
    shift = {k: order[(i + 1) % len(order)] for i, k in enumerate(order)}
    for a in ("raw", *[a for a, v in passed.items() if v]):
        folder = address_study.OUT if a == "raw" else OUT
        pred = read(folder / n / (a + "-predictions.json"))
        sheets[a] = {k: display(pred[k]["selected"]) for k in q}
        charged[a] = {k: [pred[k].get("input", 0), pred[k].get("output", 0)] for k in q}
        if a != "raw":
            new = a + "_shuffled"
            sheets[new] = {k: sheets[a][shift[k]] for k in q}
            charged[new] = charged[a]
            if Counter(sheets[a].values()) != Counter(sheets[new].values()):
                raise ValueError("Unmatched selector placebo")
    cfg = {
        **cfg,
        "budgets": [5],
        "direct": "same archived no-study draws",
        "shifted_from": shift,
        "selection_tokens": charged,
        "notes": {
            a: {k: dependence.digest(v) if v else None for k, v in vals.items()}
            for a, vals in sheets.items()
        },
    }
    freeze(root / "config.json", cfg)
    return root, (q, sheets, cfg)


def charge(arrays, ids, counts):
    for a, x in arrays.items():
        io = np.array([counts[a][k] for k in ids])
        x[:, 0, 2] += io[:, 0] / 6 + io[:, 1]
        x[:, 0, 3:5] += io


def compare(pt, bs, arms):
    comparisons = [
        (a, b)
        for a in arms
        for b in ("base", "sheet", "sheet_tools", "raw", a + "_shuffled")
    ]
    comparisons.extend((a + "_free", b) for a in arms for b in ("base", a))
    if len(arms) == 2:
        comparisons.append(("aliases", "paths"))
    return ev.drop_unused(stats.interval_report(pt, bs, comparisons))


def report():
    arms = [a for a, v in read(OUT / "analysis/screen.json")["qualifies"].items() if v]
    per = {}
    values = {}
    for n in agreement.REPOS:
        for pop in ck.COHORTS:
            root, ex = design(n, pop)
            q, sheets, cfg = ex
            sel, defs, inventory = ev.data_for_report(n, folder=root, design=ex)
            original, olddefs, oldinv = ck.validate(
                n, pop, "controls", ck.design(n, pop, "controls")
            )
            if defs != olddefs or any(x.shape[1] != 1 for x in sel.values()):
                raise ValueError("Inconsistent source-menu grids")
            free = {a + "_free": sel[a].copy() for a in arms}
            charge(sel, sorted(q), cfg["selection_tokens"])
            sel.update(free)
            data = {
                **original,
                **{
                    a: np.concatenate((original["base"][:, :1], v), axis=1)
                    for a, v in sel.items()
                },
            }
            data["sheet_tools"] = np.concatenate(
                (original["base"][:, :1], original["sheet"][:, 1:]), axis=1
            )
            pt, bs = oracle_locations.distribute(data, defs, n, pop)
            values[n, pop] = pt, bs
            s = compare(pt, bs, arms)
            rows = ledger(
                root / "answers.jsonl",
                ["arm", "task", "budget", "sample"],
                {(a, k, 5, i) for a in sheets for k in q for i in (0, 1)},
            )
            reach = {}
            for a in sheets:
                logged = [
                    r["observation_metrics"]
                    for (arm, k, b, i), r in rows.items()
                    if a == arm and "observation_metrics" in r
                ]
                reach[a] = {
                    "new_logged": len(logged),
                    "any_span": float(np.mean([v["any_span"] for v in logged]))
                    if logged
                    else None,
                    "empty_hints": sum(v is None for v in sheets[a].values()),
                    "mean_selector_cost": float(
                        np.mean(
                            [x / 6 + y for x, y in cfg["selection_tokens"][a].values()]
                        )
                    ),
                }
            s.update(
                inventory={**oldinv, **inventory}, k5_reach=reach, questions=len(q)
            )
            per[n, pop] = s
            write_json(root / "result.json", s)
    pooled = {}
    for pop in ck.COHORTS:
        v = [values[n, pop] for n in agreement.REPOS]
        pt = {a: np.mean([p[a] for p, _ in v], axis=0) for a in v[0][0]}
        bs = {
            m: {a: np.mean([b[m][a] for _, b in v], axis=0) for a in pt}
            for m in ("task", "definition")
        }
        pooled[pop] = compare(pt, bs, arms)
    checks = {}
    for a in arms:
        change = pooled["primary"]["contrasts"][a + " minus base"]["E2"]
        cs = [per[n, "primary"]["conditions"] for n in agreement.REPOS]
        checks[a] = {
            "three_points": change["delta"] >= 3 and change["definition_95"][0] > 0,
            "each_repo": all(
                c[a]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"]) for c in cs
            ),
            "retain_k5": all(
                c[a]["k5_passed"] >= c["base"]["k5_passed"] - 0.05 for c in cs
            ),
            "practical": pooled["secondary"]["contrasts"][a + " minus base"]["E2"][
                "delta"
            ]
            >= 0,
        }
    write_json(
        OUT / "analysis/decision.json",
        {
            "pooled": pooled,
            "checks": checks,
            "advance": {a: all(x.values()) for a, x in checks.items()},
        },
    )
    print("File menu outcomes", checks, flush=True)


async def main(only):
    if not any(read(OUT / "analysis/screen.json")["qualifies"].values()):
        return
    exps = {(n, p): design(n, p) for n in agreement.REPOS for p in ck.COHORTS}
    if not only:
        load_dotenv(ROOT / ".env")
        service = tinker.ServiceClient()
        sampler = await service.create_sampling_client(base_model=MODEL)
        jobs = []
        for (n, p), (root, ex) in exps.items():
            old, orig = ck.design(n, p, "controls")
            ref = tuple(
                coverage_eval.source_rows(ck.archived(n, p, "controls") or old, orig, f)
                for f in ("answers.jsonl", "grades.jsonl")
            )
            jobs.append(
                ev.run(
                    n,
                    sampler,
                    folder=root,
                    design=ex,
                    baseline=ref,
                    observe=oracle_locations.observe,
                )
            )
        await run_all(jobs)
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
