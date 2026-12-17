"""Deploy the trace-selected notebook on three fixed populations and account for every reader call."""

import asyncio
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, closed_transfer, coverage_source, rule_guides, rule_transfer
from ..train import dependence
from . import explanation_eval as ev
from . import memory_replica_report as stats
from . import paired_passages as passages
from . import retrieval_applicability as retrieval
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = coverage_source.OUT
POPS = ("upstream", "broad", "exact")
PAIRS = (("notebook", "base"), ("notebook", "sheet"))


def controls(n, pop):
    if pop == "upstream":
        return retrieval.OUT / f"{n}-new", retrieval.design(n, "new")
    if pop == "broad":
        return closed_transfer.OUT / "controls" / n, closed_transfer.design(
            n, "controls"
        )
    return rule_guides.OUT / n, rule_transfer.design(n)


def keys(exp):
    questions, sheets, cfg = exp
    return {
        (a, k, b, i)
        for a in sheets
        for k in questions
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }


def source_rows(root, exp, file):
    expected = keys(exp)
    rows = ledger(root / file, rule_transfer.FIELDS, expected)
    if rows.keys() != expected:
        raise ValueError(f"Incomplete reference {root / file}")
    return rows


def design(n, pop):
    root = OUT / f"{n}-{pop}"
    oldroot, reference = controls(n, pop)
    q, _, cfg = reference
    bank = read(OUT / n / "bank.json")
    text, selected = passages.retrieve_from_bank(
        bank, {k: r["question"] for k, r in bank.items()}, q
    )
    experiment = (q, {"passages": text}, cfg)
    freeze(
        root / "retrieval.json",
        {
            "selected": selected,
            "bank_sha256": dependence.digest(json.dumps(bank, sort_keys=True)),
            "question_sha256": {
                k: dependence.digest(v["question"]) for k, v in q.items()
            },
            "reference": str(oldroot.relative_to(ROOT)),
            "reference_config_sha256": dependence.digest(
                json.dumps(cfg, sort_keys=True)
            ),
        },
    )
    return root, oldroot, reference, experiment


async def evaluate(n, pop, sampler):
    root, oldroot, reference, experiment = design(n, pop)
    q, ss, cfg = experiment
    await retrieval.routes(n, pop, sampler, experiment, folder=root)
    ds = read(root / "decisions.json")
    assigned = {k: (v if ds[k]["show"] else None) for k, v in ss["passages"].items()}
    exp = (q, {"notebook": assigned}, cfg)
    if pop == "exact":
        rows = source_rows(oldroot, reference, "episodes.jsonl")
        await rule_transfer.run(n, sampler, folder=root, experiment=exp, base_rows=rows)
    else:
        baseline = tuple(
            source_rows(oldroot, reference, f)
            for f in ("answers.jsonl", "grades.jsonl")
        )
        await ev.run(n, sampler, folder=root, design=exp, baseline=baseline)
    print(n, pop, "complete", flush=True)


def exact_arrays(root, exp):
    qs, sheets, cfg = exp
    rows = source_rows(root, exp, "episodes.jsonl")
    ids = sorted(qs)
    inventory = {}
    arrays = {}
    for a in sheets:
        cells = []
        for k in ids:
            pair = []
            for b in cfg["budgets"]:
                samples = []
                for i in range(cfg["samples"]):
                    r = rows[a, k, b, i]
                    grade = rule_transfer.score(
                        r["answer"], qs[k]["expected"], r["failed"] or r["capped"]
                    )
                    if (
                        any(r[f] != v for f, v in grade.items())
                        or r["input"] != sum(c[0] for c in r["calls"])
                        or r["output"] != sum(c[1] for c in r["calls"])
                        or abs(r["cost"] - r["input"] / 6 - r["output"]) > 1e-6
                    ):
                        raise ValueError(
                            "Original oracle score or token accounting differs"
                        )
                    samples.append(
                        [r["credit"], r["credit"], r["cost"], r["input"], r["output"]]
                    )
                pair.append(np.mean(samples, axis=0))
            cells.append(pair)
        arrays[a] = np.array(cells)
        own = [r for (arm, *_), r in rows.items() if arm == a]
        inventory[a] = {
            "episodes": len(own),
            "empty": sum(not r["answer"].strip() for r in own),
            "failed": sum(bool(r["failed"]) for r in own),
            "capped": sum(bool(r["capped"]) for r in own),
        }
    return arrays, [qs[k]["family"] for k in ids], inventory


def report(n, pop):
    root, oldroot, ref, ex = design(n, pop)
    q, ss, cfg = ex
    ds = read(root / "decisions.json")
    ids = sorted(q)
    exp = (
        q,
        {"notebook": {k: (ss["passages"][k] if ds[k]["show"] else None) for k in ids}},
        cfg,
    )

    def collect(path, design):
        return (
            exact_arrays(path, design)
            if pop == "exact"
            else ev.data_for_report(n, folder=path, design=design)
        )

    base, defs, oldinv = collect(oldroot, ref)
    candidate, newdefs, inv = collect(root, exp)
    if defs != newdefs:
        raise ValueError("Mismatched source groups")
    inputs = np.array([ds[k]["input"] for k in ids])[:, None]
    outputs = np.array([ds[k]["output"] for k in ids])[:, None]
    x = candidate["notebook"]
    x[:, :, 2] += inputs / 6 + outputs
    x[:, :, 3] += inputs
    x[:, :, 4] += outputs
    arrays = {"base": base["base"], "sheet": base["sheet"], "notebook": x}
    groups = defs
    if pop == "upstream":
        groups = [v.split("::", 1)[0] for v in defs]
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
    pt, bs = stats.distribution(
        arrays, groups, agreement.seed("coverage-study-ci", n, pop)
    )
    res = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    res.update(
        questions=len(q),
        clusters=len(set(groups)),
        accepted=sum(r["show"] for r in ds.values()),
        reader_cost=float((inputs / 6 + outputs).mean()),
        inventory={**{a: oldinv[a] for a in ("base", "sheet")}, **inv},
    )
    bank = read(OUT / n / "bank.json")
    source = read(OUT / n / "config.json")["selected"]
    selected = read(root / "retrieval.json")["selected"]
    families = (
        read(rule_guides.OUT / n / "study.json")["sources"] if pop == "exact" else {}
    )
    overlap = {}
    for k, item in q.items():
        if pop == "upstream":
            module = item["definition"].split("::", 1)[0]
            relevant = {d for d in bank if module in source[d]["coverage"]}
        elif pop == "broad":
            relevant = {item["definition"]} & bank.keys()
        else:
            site = families[item["family"]]
            relevant = {
                d
                for d, v in bank.items()
                if v["path"] == site["path"]
                and v["qual"].split(".")[-1] in site["symbol"].split(" / ")
            }
        overlap[k] = {
            "in_bank": bool(relevant),
            "retrieved": bool(relevant.intersection(selected[k])),
            "accepted": ds[k]["show"],
        }
    res["overlap_measure"] = (
        "tested in same upstream module"
        if pop == "upstream"
        else "source function named by question metadata"
    )
    res["overlap"] = {
        f: sum(v[f] for v in overlap.values())
        for f in ("in_bank", "retrieved", "accepted")
    }
    res["overlap"]["retrieved_and_accepted"] = sum(
        v["retrieved"] and v["accepted"] for v in overlap.values()
    )
    write_json(root / "result.json", res)
    return pt, bs


def results():
    pooled = {}
    values = {(n, p): report(n, p) for n in agreement.REPOS for p in POPS}
    for pop in POPS:
        group = [values[n, pop] for n in agreement.REPOS]
        pt = {a: np.mean([v[a] for v, _ in group], axis=0) for a in group[0][0]}
        bs = {
            c: {a: np.mean([v[c][a] for _, v in group], axis=0) for a in pt}
            for c in ("task", "definition")
        }
        pooled[pop] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    items = {
        (n, p): read(OUT / f"{n}-{p}" / "result.json")["conditions"]
        for n in agreement.REPOS
        for p in POPS
    }
    upstream = [items[n, "upstream"] for n in agreement.REPOS]
    pooled["advance"] = bool(
        all(
            c["notebook"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])
            for c in upstream
        )
        and pooled["upstream"]["contrasts"]["notebook minus base"]["E2"][
            "definition_95"
        ][0]
        > 0
        and pooled["broad"]["contrasts"]["notebook minus base"]["E2"]["definition_95"][
            0
        ]
        > -2
        and all(
            items[n, p]["notebook"]["k5_passed"]
            >= items[n, p]["base"]["k5_passed"] - 0.05
            for n in agreement.REPOS
            for p in ("upstream", "broad")
        )
    )
    write_json(OUT / "analysis/decision.json", pooled)
    for pop in POPS:
        print(pop, pooled[pop]["contrasts"]["notebook minus base"]["E2"], flush=True)
    print("Advance", pooled["advance"], flush=True)


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all([evaluate(n, p, s) for n in agreement.REPOS for p in POPS])
    results()


if __name__ == "__main__":
    asyncio.run(main())
