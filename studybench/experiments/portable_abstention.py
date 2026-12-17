"""Charge a pre-existing applicability reader when selecting between native answering branches."""

import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, guide_applicability, rule_transfer
from . import portable_behavior_eval as portable
from . import predict_correct_eval as exact
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/portable-lesson-abstention-v1"
SOURCES = ("retrieved", "notebook")
PAIRS = [("gate_" + a, b) for a in SOURCES for b in ("base", "sheet", a)] + [
    ("gate_retrieved", "oracle")
]


async def decisions(s, n, g):
    _, (qs, orig, cfg) = portable.design(n, g)
    folder = OUT / f"{n}-{g}"
    freeze(
        folder / "config.json",
        {
            **cfg,
            "reader_prompt": guide_applicability.PROMPT,
            "threshold": 0.9,
            "independent_of_budget": True,
        },
    )
    keys = {(a, k, flip) for a in SOURCES for k in qs for flip in (False, True)}
    dest = folder / "decisions.jsonl"
    fields = ["source", "task", "flip"]
    old = ledger(dest, fields, keys)

    async def one(a, k, flip):
        txt = orig[a][k] if isinstance(orig[a], dict) else orig[a]
        v = await guide_applicability.reader(
            s,
            qs[k]["question"],
            txt,
            flip,
            agreement.seed("portable-lesson-gate", n, g, a, k, flip),
        )
        agreement.append(dest, {"source": a, "task": k, "flip": flip, **v})

    await run_all([one(*key) for key in sorted(keys - old.keys())])
    rows = ledger(dest, fields, keys)
    return {(a, k): [rows[a, k, f] for f in (False, True)] for a in SOURCES for k in qs}


def blend(n, g, dec):
    orig, (qs, arms, cfg) = portable.design(n, g)
    folder = OUT / f"{n}-{g}"
    raw_expected = {
        (a, k, b, i) for a in arms for k in qs for b in (0, 5) for i in (0, 1)
    }
    raw = ledger(orig / "episodes.jsonl", rule_transfer.FIELDS, raw_expected)
    if raw.keys() != raw_expected:
        raise ValueError("The matched native branches are incomplete")
    candidates = (*("gate_" + a for a in SOURCES), "oracle")
    keys = {
        (a, k, b, i) for a in candidates for k in qs for b in (0, 5) for i in (0, 1)
    }
    dest = folder / "episodes.jsonl"
    prior = ledger(dest, rule_transfer.FIELDS, keys)
    for key in sorted(keys):
        a, k, b, i = key
        if a == "oracle":
            base = "retrieved" if g == "covered" else "base"
            reader = []
        else:
            source = a.removeprefix("gate_")
            reader = dec[source, k]
            base = source if all(r["p_accept"] >= 0.9 for r in reader) else "base"
        r = raw[base, k, b, i]
        calls = [[x["input"], x["output"]] for x in reader] + r["calls"]
        inp, out = map(sum, zip(*calls, strict=True)) if calls else (0, 0)
        v = {
            **r,
            "arm": a,
            "reused": base,
            "reader_calls": len(reader),
            "input": inp,
            "output": out,
            "calls": calls,
            "cost": inp / 6 + out,
        }
        if key in prior and prior[key] != v:
            raise ValueError("A replayed decision or its cost changed")
        if key not in prior:
            agreement.append(dest, v)
    seed = agreement.seed("portable-source-bootstrap", n, g)
    pts, inv, _ = exact.exact_results(
        n, (qs, dict.fromkeys(candidates), cfg), folder, seed
    )
    ref, _, _ = exact.exact_results(n, (qs, arms, cfg), orig, seed)
    pools = {**ref, **pts}
    use = {
        a: {
            "accepted": sum(all(x["p_accept"] >= 0.9 for x in dec[a, k]) for k in qs),
            "questions": len(qs),
            "mean_reader_cost": float(
                np.mean(
                    [sum(x["input"] / 6 + x["output"] for x in dec[a, k]) for k in qs]
                )
            ),
        }
        for a in SOURCES
    }
    write_json(
        folder / "result.json",
        {**exact.summarize(pools, PAIRS), "reader": use, "inventory": inv},
    )
    return pools


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    groups = [(n, g) for n in agreement.REPOS for g in portable.GROUPS]
    ds = await run_all([decisions(s, n, g) for n, g in groups])
    per = {k: blend(*k, d) for k, d in zip(groups, ds, strict=True)}
    common = {a for a in per[agreement.REPOS[0], "uncovered"]}
    pooled = {
        g: {a: np.mean([per[n, g][a] for n in agreement.REPOS], axis=0) for a in common}
        for g in portable.GROUPS
    }
    result = {g: exact.summarize(v, PAIRS) for g, v in pooled.items()}
    main = result["covered"]["comparisons"]["gate_retrieved minus base"]["E2"]
    checks = {
        "covered_evidence": main["estimate"] >= 3 and main["source_95"][0] > 0,
        "above_sheet": result["covered"]["comparisons"]["gate_retrieved minus sheet"][
            "E2"
        ]["estimate"]
        > 0,
        "k5_retained": all(
            per[n, "covered"]["gate_retrieved"][0, 3]
            >= per[n, "covered"]["base"][0, 3] - 5
            for n in agreement.REPOS
        ),
        "protect_unfamiliar": result["uncovered"]["comparisons"][
            "gate_retrieved minus base"
        ]["E2"]["estimate"]
        >= -2,
    }
    write_json(
        OUT / "analysis/decision.json",
        {
            "strata": result,
            "equal_mixture_before_frontier": exact.summarize(
                portable.mixed_results(per, common), PAIRS
            ),
            "checks": checks,
            "advance": all(checks.values()),
        },
    )
    print(
        "Selective notebook",
        {
            g: r["comparisons"]["gate_retrieved minus base"]["E2"]
            for g, r in result.items()
        },
        checks,
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
