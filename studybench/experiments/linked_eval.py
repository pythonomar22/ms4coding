"""Compare synthesized explanations with the same retrieved source bundles and archived controls."""

import argparse
import asyncio
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, coverage_eval, integration_eval, linked_source
from ..train import dependence
from . import explanation_eval as ev
from . import memory_replica_report as stats
from . import paired_passages as passages
from . import retrieval_applicability as retrieval
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = linked_source.OUT
COHORTS = [(n, pop) for n in agreement.REPOS for pop in ("integration", "broad")] + [
    ("dspy", "prior")
]
PAIRS = [(a, b) for a in ("synthesis", "source") for b in ("base", "sheet")] + [
    ("synthesis", "source")
]


def reference(n, pop):
    if pop in {"integration", "target"}:
        folder = (
            integration_eval.OUT / n
            if pop == "integration"
            else integration_eval.TARGET / n
        )
        return folder, integration_eval.design(n, folder=folder)
    if pop == "prior":
        return passages.OUT / n, passages.design(n)
    return coverage_eval.controls(n, pop)


def design(n, pop):
    refroot, ref = reference(n, pop)
    q, _, cfg = ref
    bank = read(OUT / n / "bank.json")
    src = read(OUT / n / "config.json")["selected"]
    notes, selected = passages.retrieve_from_bank(
        bank, {k: v["question"] for k, v in bank.items()}, q
    )
    raw = {
        k: passages.INTRO
        + "\n\n"
        + "\n\n".join(linked_source.display(src[d]) for d in docs)
        if docs
        else None
        for k, docs in selected.items()
    }
    root = OUT / f"{n}-{pop}"
    freeze(
        root / "retrieval.json",
        {
            "selected": selected,
            "reference": str(refroot.relative_to(ROOT)),
            "bank_sha256": dependence.digest(json.dumps(bank, sort_keys=True)),
            "reference_sha256": dependence.digest(json.dumps(cfg, sort_keys=True)),
        },
    )
    return root, refroot, ref, notes, raw


def assignment(q, cfg, ds, notes, raw):
    return (
        q,
        {
            a: {k: v[k] if ds[k]["show"] else None for k in q}
            for a, v in (("synthesis", notes), ("source", raw))
        },
        cfg,
    )


async def evaluate(n, pop, sampler):
    root, oldroot, ref, notes, raw = design(n, pop)
    q, _, cfg = ref
    await retrieval.routes(n, pop, sampler, (q, {"passages": notes}, cfg), folder=root)
    exp = assignment(q, cfg, read(root / "decisions.json"), notes, raw)
    baseline = tuple(
        coverage_eval.source_rows(oldroot, ref, f)
        for f in ("answers.jsonl", "grades.jsonl")
    )
    await ev.run(n, sampler, folder=root, design=exp, baseline=baseline)
    return report(n, pop)


def report(n, pop):
    root, oldroot, ref, notes, raw = design(n, pop)
    q, _, cfg = ref
    ds = read(root / "decisions.json")
    exp = assignment(q, cfg, ds, notes, raw)
    base, defs, before = ev.data_for_report(n, folder=oldroot, design=ref)
    candidate, newdefs, after = ev.data_for_report(n, folder=root, design=exp)
    if defs != newdefs:
        raise ValueError("Question alignment changed")
    ids = sorted(q)
    inputs = np.array([ds[k]["input"] for k in ids])[:, None]
    outputs = np.array([ds[k]["output"] for k in ids])[:, None]
    for x in candidate.values():
        x[:, :, 2] += inputs / 6 + outputs
        x[:, :, 3] += inputs
        x[:, :, 4] += outputs
    arrays = {a: base[a] for a in ("base", "sheet")} | candidate
    groups = [s.split("::", 1)[0] for s in defs]
    if pop == "broad":
        groups = sorted(set(defs))
        arrays = {
            a: np.stack(
                [
                    v[[j for j, d in enumerate(defs) if d == g]].mean(axis=0)
                    for g in groups
                ]
            )
            for a, v in arrays.items()
        }
    pt, bs = stats.distribution(arrays, groups, agreement.seed("linked-ci", n, pop))
    res = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    sites = read(OUT / n / "config.json")["selected"]
    bank = read(OUT / n / "bank.json")
    retrieved = read(root / "retrieval.json")["selected"]
    paths = {
        k: {x["path"] for x in [v["caller"], *v["callees"].values()]}
        for k, v in sites.items()
        if k in bank
    }
    overlaps = {}
    for k, v in q.items():
        evidence = {e["path"] for e in v["evidence"]}
        available = set().union(*paths.values())
        used = set().union(*(paths[d] for d in retrieved[k]))
        overlaps[k] = {
            "paths": sorted(evidence),
            "any_in_bank": bool(evidence & available),
            "any_retrieved": bool(evidence & used),
            "all_retrieved": bool(evidence) and evidence <= used,
            "all_shown": bool(evidence) and evidence <= used and ds[k]["show"],
        }
    res.update(
        questions=len(q),
        clusters=len(set(groups)),
        accepted=sum(r["show"] for r in ds.values()),
        reader_cost=float((inputs / 6 + outputs).mean()),
        overlap=overlaps,
        inventory={a: before[a] for a in ("base", "sheet")} | after,
    )
    write_json(root / "result.json", res)
    print(
        n,
        pop,
        res["accepted"],
        "/",
        len(q),
        res["contrasts"]["synthesis minus base"]["E2"],
        flush=True,
    )
    return pt, bs


def decision():
    pooled = {}
    for pop in ("integration", "broad"):
        vals = [report(n, pop) for n in agreement.REPOS]
        pt = {a: np.mean([v[a] for v, _ in vals], axis=0) for a in vals[0][0]}
        bs = {
            c: {a: np.mean([v[c][a] for _, v in vals], axis=0) for a in pt}
            for c in ("task", "definition")
        }
        pooled[pop] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    conditions = {
        (n, p): read(OUT / f"{n}-{p}" / "result.json")["conditions"] for n, p in COHORTS
    }
    dsp = conditions["dspy", "prior"]
    checks = {
        "positive_in_both": all(
            c["synthesis"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])
            for (n, p), c in conditions.items()
            if p == "integration"
        ),
        "positive_lower": pooled["integration"]["contrasts"]["synthesis minus base"][
            "E2"
        ]["definition_95"][0]
        > 0,
        "broad_lower": pooled["broad"]["contrasts"]["synthesis minus base"]["E2"][
            "definition_95"
        ][0]
        > -2,
        "dspy": dsp["synthesis"]["E2"] >= max(dsp["base"]["E2"], dsp["sheet"]["E2"]),
        "k5": all(
            c["synthesis"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
            for c in conditions.values()
        ),
    }
    write_json(
        OUT / "analysis/decision.json",
        {
            "pooled": pooled,
            "checks": checks,
            "qualifies_original": all(checks.values()),
        },
    )
    print("Original registration", checks, flush=True)


async def main(target):
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all(
        [
            evaluate(n, p, sampler)
            for n, p in ([("openbot", "target")] if target else COHORTS)
        ]
    )
    if not target:
        decision()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", action="store_true")
    asyncio.run(main(ap.parse_args().target))
