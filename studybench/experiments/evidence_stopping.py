"""Test prospective evidence sufficiency using paired direct and unshortened search outcomes."""

import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, coverage_eval, guide_applicability
from ..train import dependence
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/evidence-stopping-v1"
PROMPT = """Decide whether you can now answer the colleague's question about this particular repository without spending more calls looking through it. Finish only if you can give specific, accurate outcomes for every part under the stated conditions. A related fact or a plausible general convention is insufficient. Consider the available study notes, if any, and what you actually know. If a concrete repository detail is still uncertain, keep searching. Return only the selected uppercase label."""
ARMS = ("base", "sheet", "notebook")
PAIRS = tuple(
    ("stop_notebook", a)
    for a in ("base", "sheet", "notebook", "stop_base", "stop_sheet")
) + (("stop_base", "base"), ("stop_sheet", "sheet"))


def setup(n, pop):
    previous, oldroot, ref, ex = coverage_eval.design(n, pop)
    q, texts, cfg = ex
    used = read(previous / "decisions.json")
    notebook = {k: t if used[k]["show"] else None for k, t in texts["passages"].items()}
    full = ref[1]["sheet"]
    sheets = {
        "base": dict.fromkeys(q),
        "sheet": full if isinstance(full, dict) else dict.fromkeys(q, full),
        "notebook": notebook,
    }
    root = OUT / f"{n}-{pop}"
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "instruction": PROMPT,
            "threshold": 0.9,
            "seed": cfg["seed"],
            "questions": {k: dependence.digest(v["question"]) for k, v in q.items()},
            "contexts": {
                a: {k: dependence.digest(t) if t else None for k, t in v.items()}
                for a, v in sheets.items()
            },
            "source": str(previous.relative_to(ROOT)),
        },
    )
    return root, previous, oldroot, ref, (q, sheets, cfg), used


async def decide(n, pop, sampler):
    root, _, _, _, (q, sheets, _), _ = setup(n, pop)
    owners = {}
    assignment = {}
    for k in sorted(q):
        for a in ARMS:
            signature = k, sheets[a][k]
            assignment[a, k] = owners.setdefault(signature, a)
    dest = root / "sufficiency.jsonl"
    keys = {
        (a, k, f)
        for (a, k), owner in assignment.items()
        if a == owner
        for f in (False, True)
    }
    rows = ledger(dest, ["arm", "task", "flip"], keys)

    async def one(a, k, flip):
        yes, no = ("B", "A") if flip else ("A", "B")
        guide = sheets[a][k] or "(No study notes.)"
        msg = (
            f"{PROMPT}\n\nQuestion about {n}:\n{q[k]['question']}\n\nPresent information:\n{guide}\n\n"
            f"A. {'Keep searching' if flip else 'Finish now'}.\nB. {'Finish now' if flip else 'Keep searching'}."
        )
        v = await guide_applicability.binary(
            sampler, msg, yes, no, agreement.seed("sufficiency", n, pop, k, a, flip)
        )
        agreement.append(dest, {"arm": a, "task": k, "flip": flip, **v})

    await run_all([one(*r) for r in sorted(keys - rows.keys())])
    rows = ledger(dest, ["arm", "task", "flip"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete decisions")
    decisions = {a: {} for a in ARMS}
    for (a, k), owner in assignment.items():
        pair = [rows[owner, k, f] for f in (False, True)]
        decisions[a][k] = {
            "stop": all(r["p_accept"] >= 0.9 for r in pair),
            "input": sum(r["input"] for r in pair),
            "output": sum(r["output"] for r in pair),
            "source_arm": owner,
        }
    freeze(root / "decisions.json", decisions)
    print(
        n,
        pop,
        "stops",
        {a: sum(r["stop"] for r in ds.values()) for a, ds in decisions.items()},
        flush=True,
    )


def report(n, pop):
    root, previous, oldroot, ref, (q, sheets, cfg), relevance = setup(n, pop)
    ids = sorted(q)
    d = read(root / "decisions.json")

    def collect(path, exp):
        return (
            coverage_eval.exact_arrays(path, exp)
            if pop == "exact"
            else ev.data_for_report(n, folder=path, design=exp)
        )

    old, defs, _ = collect(oldroot, ref)
    prior, ds, _ = collect(previous, (q, {"notebook": sheets["notebook"]}, cfg))
    if defs != ds:
        raise ValueError("Reference populations differ")
    arrays = {
        "base": old["base"].copy(),
        "sheet": old["sheet"].copy(),
        "notebook": prior["notebook"].copy(),
    }
    inp = np.array([relevance[k]["input"] for k in ids])[:, None]
    out = np.array([relevance[k]["output"] for k in ids])[:, None]
    arrays["notebook"][:, :, 2] += inp / 6 + out
    arrays["notebook"][:, :, 3] += inp
    arrays["notebook"][:, :, 4] += out
    audit = {}
    for a in ARMS:
        x = arrays[a]
        ds = d[a]
        finish = np.array([ds[k]["stop"] for k in ids])
        inp = np.array([ds[k]["input"] for k in ids])
        out = np.array([ds[k]["output"] for k in ids])
        c = x.copy()
        c[finish, 1] = x[finish, 0]
        c[:, 1, 2] += inp / 6 + out
        c[:, 1, 3] += inp
        c[:, 1, 4] += out
        arrays["stop_" + a] = c
        audit[a] = {
            "stops": int(finish.sum()),
            "questions": len(ids),
            "decision_cost": float((inp / 6 + out).mean()),
            "accuracy_direct_on_stops": float(x[finish, 0, 0].mean())
            if finish.any()
            else None,
            "accuracy_k5_on_stops": float(x[finish, 1, 0].mean())
            if finish.any()
            else None,
            "k5_net_cost_on_stops": float((c[finish, 1, 2] - x[finish, 1, 2]).mean())
            if finish.any()
            else None,
        }
    new_stops = [
        k
        for k in ids
        if relevance[k]["show"]
        and d["notebook"][k]["stop"]
        and not d["base"][k]["stop"]
    ]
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
        arrays, groups, agreement.seed("sufficiency-ci", n, pop)
    )
    res = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    res.update(choices=audit, new_stops=new_stops, clusters=len(set(groups)))
    write_json(root / "result.json", res)
    return pt, bs


def results():
    vals = {(n, p): report(n, p) for n in agreement.REPOS for p in coverage_eval.POPS}
    res = {}
    for p in coverage_eval.POPS:
        group = [vals[n, p] for n in agreement.REPOS]
        pt = {a: np.mean([v[a] for v, _ in group], axis=0) for a in group[0][0]}
        bs = {
            c: {a: np.mean([v[c][a] for _, v in group], axis=0) for a in pt}
            for c in ("task", "definition")
        }
        res[p] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    local = {
        (n, p): read(OUT / f"{n}-{p}" / "result.json")
        for n in agreement.REPOS
        for p in coverage_eval.POPS
    }
    cs = {(n, p): v["conditions"] for (n, p), v in local.items()}
    res["advance"] = bool(
        all(
            c["stop_notebook"]["E2"]
            > max(c[a]["E2"] for a in ("base", "sheet", "stop_base", "stop_sheet"))
            and local[n, p]["new_stops"]
            for (n, p), c in cs.items()
            if p == "upstream"
        )
        and all(
            res["upstream"]["contrasts"]["stop_notebook minus " + a]["E2"][
                "definition_95"
            ][0]
            > 0
            for a in ("base", "stop_base")
        )
        and res["broad"]["contrasts"]["stop_notebook minus base"]["E2"][
            "definition_95"
        ][0]
        > -2
        and all(
            c["stop_notebook"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
            for (n, p), c in cs.items()
            if p != "exact"
        )
    )
    write_json(OUT / "analysis/decision.json", res)
    for p in coverage_eval.POPS:
        print(p, res[p]["contrasts"]["stop_notebook minus base"]["E2"], flush=True)
    print("advance", res["advance"], flush=True)


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all(
        [decide(n, p, sampler) for n in agreement.REPOS for p in coverage_eval.POPS]
    )
    results()


if __name__ == "__main__":
    asyncio.run(main())
