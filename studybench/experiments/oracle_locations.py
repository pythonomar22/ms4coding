"""Measure the value of giving the answerer the true source locations at benchmark effort."""

import argparse
import asyncio
from collections import Counter, defaultdict
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import graph
from ..run import write_json
from . import agreement, locator_recall
from . import checkpoint_effort as ck
from . import explanation_eval as ev
from . import memory_replica_report as stats
from . import study_trace_coverage as coverage
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/oracle-source-locations-v1"
INTRO = "Possible implementation locations for this question:"
ARMS = ("files", "locations", "reassigned")
PAIRS = [
    (a, b) for a in ("files", "locations") for b in ("base", "sheet", "reassigned")
] + [("locations", "files"), ("reassigned", "base")]


def locations(item, byfile):
    raw = defaultdict(list)
    for s in item["evidence"]:
        raw[s["path"]].append((s["start_line"], s["end_line"]))
    entries = []
    for path, spans in list(raw.items())[:3]:
        node = None
        for a, b in spans:
            candidates = [
                x for x in byfile.get(path, ()) if x["start"] <= b and x["end"] >= a
            ]
            if candidates:
                first = min(max(x["start"], a) for x in candidates)
                node = min(
                    (x for x in candidates if x["start"] <= first <= x["end"]),
                    key=lambda x: (x["end"] - x["start"], x["qual"]),
                )
                break
        entries.append(
            {
                "file": path,
                "line": node["start"] if node else None,
                "symbol": node["qual"] if node else None,
            }
        )
    if not entries:
        raise ValueError("Missing source annotation")
    return entries


def shift(n, pop, entries):
    ids = sorted(
        entries,
        key=lambda k: (
            [v["file"] for v in entries[k]],
            agreement.seed("oracle-location-rotation", n, pop, k),
        ),
    )
    files = {k: {v["file"] for v in vs} for k, vs in entries.items()}
    options = []
    for d in range(1, len(ids)):
        m = {k: ids[(i + d) % len(ids)] for i, k in enumerate(ids)}
        options.append((sum(bool(files[k] & files[m[k]]) for k in ids), d, m))
    return min(options, key=lambda v: v[:2])


@cache
def design(n, pop):
    root = OUT / f"{n}-{pop}"
    _, (qs, _, basecfg) = ck.design(n, pop, "controls")
    byfile = defaultdict(list)
    for x in graph.load(n)["nodes"].values():
        if x["kind"] in {"function", "class", "method", "type"}:
            byfile[x["path"]].append(x)
    entries = {k: locations(v, byfile) for k, v in qs.items()}
    overlap, _, order = shift(n, pop, entries)
    files = {
        k: INTRO + "\n" + "\n".join(v["file"] for v in vs) for k, vs in entries.items()
    }
    full = {
        k: INTRO
        + "\n"
        + "\n".join(
            v["file"] + (f":{v['line']}  {v['symbol']}" if v["symbol"] else "")
            for v in vs
        )
        for k, vs in entries.items()
    }
    reassigned = {k: full[other] for k, other in order.items()}
    if Counter(full.values()) != Counter(reassigned.values()):
        raise ValueError("Unmatched location placebo")
    cfg = {
        **basecfg,
        "method": "privileged source location",
        "entries": entries,
        "reassigned_from": order,
        "overlapping_reassignments": overlap,
        "intro": INTRO,
    }
    freeze(root / "config.json", cfg)
    return root, (
        qs,
        {"files": files, "locations": full, "reassigned": reassigned},
        cfg,
    )


def observe(ep, q):
    return coverage.coverage(coverage.line_map(ep.messages), q)


def distribute(data, groups, n, pop):
    if pop == "secondary":
        return stats.distribution(
            data, groups, agreement.seed("oracle-source-location-ci", n, pop)
        )
    unique = sorted(set(groups))
    data = {
        a: np.stack(
            [
                v[[i for i, d in enumerate(groups) if d == f]].mean(axis=0)
                for f in unique
            ]
        )
        for a, v in data.items()
    }
    return stats.distribution(
        data, unique, agreement.seed("oracle-source-location-ci", n, pop)
    )


def summary(pt, bs):
    tool_pairs = [
        (a + "_tools", b)
        for a in ("files", "locations")
        for b in ("base", "sheet", "sheet_tools", "reassigned_tools")
    ]
    return ev.drop_unused(stats.interval_report(pt, bs, PAIRS + tool_pairs))


def report():
    byscope = {}
    per = {}
    for n in agreement.REPOS:
        for pop in ck.COHORTS:
            root, ex = design(n, pop)
            cand, groups, counts = ev.data_for_report(n, folder=root, design=ex)
            orig, groups2, oldcounts = ck.validate(
                n, pop, "controls", ck.design(n, pop, "controls")
            )
            if groups != groups2:
                raise ValueError("Oracle and control cohorts differ")
            data = {**cand, **orig}
            for a in (*ARMS, "sheet"):
                hybrid = data[a].copy()
                hybrid[:, 0] = data["base"][:, 0]
                data[a + "_tools"] = hybrid
            qs, ss, cfg = ex
            keys = {
                (a, k, b, i) for a in ss for k in qs for b in (0, 5) for i in (0, 1)
            }
            rows = ledger(
                root / "answers.jsonl", ["arm", "task", "budget", "sample"], keys
            )
            reach = {}
            for a in ARMS:
                vals = [
                    r["observation_metrics"]
                    for (arm, k, b, i), r in rows.items()
                    if a == arm and b == 5
                ]
                reach[a] = {m: float(np.mean([v[m] for v in vals])) for m in vals[0]}
            all_ids = sorted(qs)
            for frame in ("all", "unnamed"):
                indices = [
                    i
                    for i, k in enumerate(all_ids)
                    if frame == "all"
                    or not locator_recall.design(n)["items"][k]["names_visible"]
                ]
                if not indices:
                    continue
                ids = [groups[i] for i in indices]
                pt, bs = distribute(
                    {a: v[indices] for a, v in data.items()}, ids, n, pop
                )
                byscope[n, pop, frame] = pt, bs
                s = summary(pt, bs)
                s.update(questions=len(indices), source_definitions=len(set(ids)))
                if frame == "all":
                    s.update(
                        k5_observed_reach=reach,
                        inventory={**oldcounts, **counts},
                        overlap_reassigned=cfg["overlapping_reassignments"],
                    )
                per[n, pop, frame] = s
                write_json(root / (frame + "-result.json"), s)
    result = {}
    for pop in ck.COHORTS:
        for frame in ("all", "unnamed"):
            vals = [byscope[n, pop, frame] for n in agreement.REPOS]
            pt = {a: np.mean([p[a] for p, _ in vals], axis=0) for a in vals[0][0]}
            bs = {
                c: {a: np.mean([b[c][a] for _, b in vals], axis=0) for a in pt}
                for c in ("definition", "task")
            }
            result[pop + "-" + frame] = summary(pt, bs)
    primary = result["primary-all"]["contrasts"]
    delta = primary["locations minus base"]["E2"]
    perrepo = [per[n, "primary", "all"]["conditions"] for n in agreement.REPOS]
    checks = {
        "three_positive": delta["delta"] >= 3 and delta["definition_95"][0] > 0,
        "both_controls": all(
            c["locations"]["E2"] > max(c["sheet"]["E2"], c["base"]["E2"])
            for c in perrepo
        ),
        "beats_reassigned": primary["locations minus reassigned"]["E2"]["delta"] > 0,
        "retain_k5": all(
            c["locations"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
            for c in perrepo
        ),
        "practical": result["secondary-all"]["contrasts"]["locations minus base"]["E2"][
            "delta"
        ]
        >= 0,
    }
    write_json(
        OUT / "analysis/decision.json",
        {
            "pooled": result,
            "checks": checks,
            "supports_navigation_trial": all(checks.values()),
        },
    )
    print("Location value", delta, checks, flush=True)


async def main(only):
    jobs = [(n, p, design(n, p)) for n in agreement.REPOS for p in ck.COHORTS]
    if not only:
        load_dotenv(ROOT / ".env")
        svc = tinker.ServiceClient()
        sampler = await svc.create_sampling_client(base_model=MODEL)
        await run_all(
            [
                ev.run(n, sampler, folder=d[0], design=d[1], observe=observe)
                for n, p, d in jobs
            ]
        )
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
