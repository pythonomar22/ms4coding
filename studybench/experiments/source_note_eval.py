"""Run the preregistered behavioral-content versus locator and shuffled-note comparison."""

import argparse
import asyncio
import json
from collections import Counter

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import (
    agreement,
    source_notes,
)
from . import (
    explanation_eval as ev,
)
from . import (
    explanation_pool as pool,
)
from . import (
    memory_replica_report as stats,
)
from .opening_query import freeze

OUT = source_notes.OUT
ARMS = ("base", "sheet", "behavior", "locator", "shuffled")
PAIRS = [("behavior", b) for b in ("base", "sheet", "locator", "shuffled")] + [
    ("locator", "base"),
    ("shuffled", "base"),
]


def design(name):
    if not pool.read(OUT / "analysis" / "supply.json")["advance"]:
        raise ValueError("Source note authoring gate failed")
    q, _, orig = ev.spec(name)
    sheets, selected = source_notes.assignments(
        name, {k: r["question"] for k, r in q.items()}
    )
    manifest = {**orig, "retrieved": selected, "source_study": source_notes.OUT.name}
    bank = pool.read(OUT / name / "bank.json")
    manifest["coverage"] = {
        k: {
            "exact_definition_in_bank": v["definition"] in bank,
            "exact_definition_retrieved": v["definition"]
            in selected["behavior"][k]["ids"],
            "source_file_in_bank": any(
                x["path"] == v["evidence"][0]["path"] for x in bank.values()
            ),
            "nonempty": bool(sheets["behavior"][k]),
        }
        for k, v in q.items()
    }
    freeze(OUT / name / "evaluation.json", manifest)
    return q, sheets, manifest


def archived(name):
    root = ev.OUT / name

    def load(filename):
        values = [json.loads(l) for l in (root / filename).read_text().splitlines()]
        return {
            (r["arm"], r["task"], r["budget"], r["sample"]): r
            for r in values
            if r["arm"] == "base"
        }

    return load("answers.jsonl"), load("grades.jsonl")


async def one(name, sampler):
    cfg = design(name)
    await ev.run(name, sampler, folder=OUT / name, design=cfg, baseline=archived(name))


def report():
    pt, bs, reps = {}, {}, {}
    for n in agreement.REPOS:
        q, sheets, cfg = design(n)
        new, defs, inv = ev.data_for_report(n, folder=OUT / n, design=(q, sheets, cfg))
        prior, old_defs, _ = ev.data_for_report(n)
        if defs != old_defs:
            raise ValueError("Original baseline population differs")
        all_arrays = {**new, **{a: prior[a] for a in ("base", "sheet")}}
        pt[n], bs[n] = stats.distribution(
            all_arrays, defs, agreement.seed("explanatory-interval", n)
        )
        rep = ev.drop_unused(stats.interval_report(pt[n], bs[n], PAIRS))
        ids = sorted(q)
        for arm in new:
            inv[arm]["reused_no_note"] = (
                sum(not note for note in sheets[arm].values()) * 4
            )
        groups = {}
        for label in (
            "exact_definition_in_bank",
            "exact_definition_retrieved",
            "source_file_in_bank",
            "nonempty",
        ):
            for value in (True, False):
                indices = [
                    i for i, k in enumerate(ids) if cfg["coverage"][k][label] == value
                ]
                if indices:
                    subset = {k: x[indices] for k, x in all_arrays.items()}
                    vals = {
                        k: stats.endpoints(x.mean(axis=0)[None])[0]
                        for k, x in subset.items()
                    }
                    groups[f"{label}={value}"] = {
                        "tasks": len(indices),
                        "E2": {k: float(x[0]) for k, x in vals.items()},
                        "direct_credit": {
                            k: float(x[stats.ENDPOINTS.index("k0_passed")])
                            for k, x in vals.items()
                        },
                    }
        rep.update(
            inventory=inv,
            coverage=dict(
                Counter(
                    k for v in cfg["coverage"].values() for k, yes in v.items() if yes
                )
            ),
            slices=groups,
        )
        write_json(OUT / n / "result.json", rep)
        reps[n] = rep
    pp = {a: np.mean([r[a] for r in pt.values()], axis=0) for a in ARMS}
    bb = {
        g: {a: np.mean([r[g][a] for r in bs.values()], axis=0) for a in ARMS}
        for g in ("task", "definition")
    }
    pooled = ev.drop_unused(stats.interval_report(pp, bb, PAIRS))
    checks = {}
    for n, r in reps.items():
        c = r["conditions"]
        checks[n] = {
            "beats_both": c["behavior"]["E2"] > max(c["sheet"]["E2"], c["base"]["E2"]),
            "direct_gain": c["behavior"]["k0_passed"] - c["base"]["k0_passed"],
            "k5_gain": c["behavior"]["k5_passed"] - c["base"]["k5_passed"],
        }
    locator = pooled["contrasts"]["behavior minus locator"]["k0_passed"]["delta"]
    ok = (
        all(
            x["beats_both"] and x["direct_gain"] >= 0.05 and x["k5_gain"] >= -0.05
            for x in checks.values()
        )
        and locator > 0
    )
    pooled.update(repositories=checks, advance=ok)
    write_json(OUT / "analysis" / "behavior.json", pooled)
    print(checks, "direct vs locator", locator, "advance", ok, flush=True)


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    rs = await asyncio.gather(
        *(one(n, s) for n in agreement.REPOS), return_exceptions=True
    )
    for r in rs:
        if isinstance(r, BaseException):
            raise r
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if a.report_only:
        report()
    else:
        asyncio.run(main())
