"""Compare source-note synthesis to verbatim source at matched and model-free retrieval."""

import asyncio
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, coverage_eval, rule_transfer, selective_notes
from ..train import dependence, render
from . import explanation_eval as ev
from . import memory_replica_report as stats
from . import paired_passages as passages
from . import practice_memory as bm
from . import retrieval_applicability as retrieval
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/source-excerpt-control-v1"
PAIRS = (
    ("written", "replace"),
    ("raw", "base"),
    ("raw", "sheet"),
    ("raw", "written"),
    ("replace", "base"),
)


def design(n, pop):
    previous, oldroot, reference, original = coverage_eval.design(n, pop)
    q, _, cfg = original
    root = OUT / f"{n}-{pop}"
    sites = read(coverage_eval.OUT / n / "config.json")["selected"]
    notes = read(coverage_eval.OUT / n / "bank.json")
    raw = {}
    for k, v in sites.items():
        body = v["excerpt"]
        if v["context"]:
            body += "\n\n" + v["context"]
        locator = v["path"] + " — " + v["qual"]
        raw[k] = {
            "qual": v["qual"],
            "locator": locator,
            "note": body,
            "stem": locator + " " + body,
        }
    old = read(previous / "retrieval.json")["selected"]
    new = {}
    for k, v in q.items():
        ls = selective_notes.named_hits(raw, v["question"])
        rank = bm.rank(raw, v["question"])
        order = (ls if len(ls) == 1 else []) + [doc for doc, score in rank if score > 0]
        new[k] = list(dict.fromkeys(order))[:2]

    def texts(mapping):
        return {
            k: (
                passages.INTRO
                + "\n\n"
                + "\n\n".join(raw[d]["locator"] + "\n" + raw[d]["note"] for d in sel)
                if sel
                else None
            )
            for k, sel in mapping.items()
        }

    oldtxt = texts(old)
    newtxt = texts(new)
    freeze(
        root / "selection.json",
        {
            "model": MODEL,
            "questions": {k: dependence.digest(v["question"]) for k, v in q.items()},
            "reference": str(oldroot.relative_to(ROOT)),
            "config_sha256": dependence.digest(json.dumps(cfg, sort_keys=True)),
            "source_sha256": {k: dependence.digest(v["stem"]) for k, v in raw.items()},
            "replay": old,
            "raw": new,
            "raw_source_entries": len(raw),
            "written_entries": len(notes),
            "raw_storage_tokens": sum(
                len(render.TOKENIZER.encode_ordinary(v["locator"] + "\n" + v["note"]))
                for v in raw.values()
            ),
            "written_storage_tokens": sum(
                len(
                    render.TOKENIZER.encode_ordinary(
                        v["locator"] + "\n" + v["note"] + "\n" + v["question"]
                    )
                )
                for v in notes.values()
            ),
        },
    )
    return previous, oldroot, reference, (q, {"replace": oldtxt, "raw": newtxt}, cfg)


def assigned(ex, root, previous):
    q, text, cfg = ex
    ds = {
        "replace": read(previous / "decisions.json"),
        "raw": read(root / "decisions.json"),
    }
    sheets = {
        a: {k: t if ds[a][k]["show"] else None for k, t in v.items()}
        for a, v in text.items()
    }
    freeze(
        root / "assignment.json",
        {
            a: {k: dependence.digest(t) if t else None for k, t in ar.items()}
            for a, ar in sheets.items()
        },
    )
    return (q, sheets, cfg), ds


async def evaluate(n, pop, sampler):
    previous, oldroot, ref, ex = design(n, pop)
    root = OUT / f"{n}-{pop}"
    await retrieval.routes(
        n, pop, sampler, (ex[0], {"passages": ex[1]["raw"]}, ex[2]), folder=root
    )
    experiment, _ = assigned(ex, root, previous)
    if pop == "exact":
        base = coverage_eval.source_rows(oldroot, ref, "episodes.jsonl")
        await rule_transfer.run(
            n, sampler, folder=root, experiment=experiment, base_rows=base
        )
    else:
        saved = tuple(
            coverage_eval.source_rows(oldroot, ref, f)
            for f in ("answers.jsonl", "grades.jsonl")
        )
        await ev.run(n, sampler, folder=root, design=experiment, baseline=saved)
    print(n, pop, "complete", flush=True)


def report(n, pop):
    root = OUT / f"{n}-{pop}"
    prev, oldroot, ref, ex = design(n, pop)
    exp, ds = assigned(ex, root, prev)
    q, _, cfg = ex
    prev_routed = coverage_eval.design(n, pop)[3][1]["passages"]
    original_exp = (
        q,
        {
            "notebook": {
                k: t if ds["replace"][k]["show"] else None
                for k, t in prev_routed.items()
            }
        },
        cfg,
    )

    def cells(folder, design):
        return (
            coverage_eval.exact_arrays(folder, design)
            if pop == "exact"
            else ev.data_for_report(n, folder=folder, design=design)
        )

    baseline, groups, bi = cells(oldroot, ref)
    prior, prior_groups, wi = cells(prev, original_exp)
    sampled, sample_groups, si = cells(root, exp)
    if not groups == prior_groups == sample_groups:
        raise ValueError("Source populations differ")
    ids = sorted(q)
    arrays = {
        "base": baseline["base"],
        "sheet": baseline["sheet"],
        "written": prior["notebook"],
        **sampled,
    }
    for a in ("written", "replace", "raw"):
        rows = ds["replace" if a == "written" else a]
        inp = np.array([rows[k]["input"] for k in ids])[:, None]
        out = np.array([rows[k]["output"] for k in ids])[:, None]
        arrays[a][:, :, 2] += inp / 6 + out
        arrays[a][:, :, 3] += inp
        arrays[a][:, :, 4] += out
    if pop == "upstream":
        groups = [v.split("::", 1)[0] for v in groups]
    if pop == "broad":
        unique = sorted(set(groups))
        arrays = {
            a: np.stack(
                [
                    x[[j for j, v in enumerate(groups) if v == f]].mean(axis=0)
                    for f in unique
                ]
            )
            for a, x in arrays.items()
        }
        groups = unique
    pt, bs = stats.distribution(
        arrays, groups, agreement.seed("excerpt-control-ci", n, pop)
    )
    res = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    res.update(
        questions=len(q),
        clusters=len(set(groups)),
        accepted={a: sum(r["show"] for r in g.values()) for a, g in ds.items()},
        mean_reader_cost={
            a: float(np.mean([r["input"] / 6 + r["output"] for r in g.values()]))
            for a, g in ds.items()
        },
        inventory={
            "base": bi["base"],
            "sheet": bi["sheet"],
            "written": wi["notebook"],
            **si,
        },
    )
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
    cs = {
        (n, p): read(OUT / f"{n}-{p}" / "result.json")["conditions"]
        for n in agreement.REPOS
        for p in coverage_eval.POPS
    }
    res["advance_raw"] = bool(
        all(
            c["raw"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])
            for (n, p), c in cs.items()
            if p == "upstream"
        )
        and res["upstream"]["contrasts"]["raw minus base"]["E2"]["definition_95"][0] > 0
        and res["broad"]["contrasts"]["raw minus base"]["E2"]["definition_95"][0] > -2
        and all(
            c["raw"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
            for (n, p), c in cs.items()
            if p != "exact"
        )
    )
    res["writing_advantage"] = bool(
        res["upstream"]["contrasts"]["written minus replace"]["E2"]["definition_95"][0]
        > 0
    )
    write_json(OUT / "analysis/decision.json", res)
    for k in PAIRS[:2]:
        name = " minus ".join(k)
        print(name, res["upstream"]["contrasts"][name]["E2"], flush=True)
    print("raw advances", res["advance_raw"], flush=True)


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all(
        [evaluate(n, p, sampler) for n in agreement.REPOS for p in coverage_eval.POPS]
    )
    results()


if __name__ == "__main__":
    asyncio.run(main())
