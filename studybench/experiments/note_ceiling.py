"""Audit the value and content of the exact definition's pre-existing source note."""

import asyncio
from statistics import fmean

import tinker
from dotenv import load_dotenv

from .. import grade
from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement, paired_behavior, selective_notes
from ..train import dependence
from . import explanation_eval as ev
from . import explanation_pool as pool
from . import memory_replica_report as stats
from . import paired_note_eval as paired
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/paired-note-ceiling-v1"
DEFECTS = {"98bdedcf63da6dfb04b6", "15034c39b4bb91c9937a", "1e9c8a1b8313ac079842"}
FIELDS = ["arm", "task", "budget", "sample"]


def acceptable(k):
    return k.split("-")[0] not in DEFECTS


def design(name):
    q, sheets, cfg = paired.design(name)
    bank = selective_notes.bank_for(name)
    questions = {
        k: r for k, r in q.items() if k.endswith("-unnamed") and r["definition"] in bank
    }
    selected = {arm: {} for arm in ("base", "selective", "oracle", "locator")}
    for k, r in questions.items():
        doc = bank[r["definition"]]
        selected["base"][k] = None
        selected["selective"][k] = sheets["selective"][k]
        selected["locator"][k] = doc["locator"]
        selected["oracle"][k] = doc["locator"] + "\n" + doc["note"]
    manifest = {
        **cfg,
        "arms": list(selected),
        "tasks": {k: cfg["tasks"][k] for k in questions},
        "source": paired.OUT.name,
    }
    freeze(OUT / name / "config.json", manifest)
    return questions, selected, manifest


async def one(name, sampler):
    root = OUT / name
    q, ss, cfg = design(name)
    bank = selective_notes.bank_for(name)
    expected = {(k,) for k in q}
    dest = root / "note-credit.jsonl"
    prior = ledger(dest, ["id"], expected)

    async def note_grade(k):
        txt = bank[q[k]["definition"]]["note"]
        g = await grade.grade(pool.Judge(sampler), CODEBASES[name], q[k], txt)
        agreement.append(dest, {"id": k, "note_sha256": dependence.digest(txt), **g})

    await paired_behavior.run_all(
        [note_grade(k) for k in sorted(q) if (k,) not in prior]
    )
    if ledger(dest, ["id"], expected).keys() != expected:
        raise ValueError("Missing note grade")
    reuse_paired(name, root, q, ss)
    await ev.run(name, sampler, folder=root, design=(q, ss, cfg))


def reuse_paired(name, root, q, ss):
    # The source grid must have completed its accounting audit before any episodes are reused.
    orig = paired.OUT / name
    full = paired.design(name)
    ev.data_for_report(name, folder=orig, design=full)
    original_keys = {
        (a, k, b, i) for a in full[1] for k in full[0] for b in (0, 5) for i in range(2)
    }
    keys = {(a, k, b, i) for a in ss for k in q for b in (0, 5) for i in range(2)}
    for file in ("answers.jsonl", "grades.jsonl"):
        source = ledger(orig / file, FIELDS, original_keys)
        target = ledger(root / file, FIELDS, keys)
        for key in sorted(keys):
            a, k, b, i = key
            options = [t for t in full[1] if full[1][t][k] == ss[a][k]]
            if not options:
                continue
            from_arm = min(options, key=lambda t: (t != a, t != "base", t))
            copy = {
                **source[from_arm, k, b, i],
                "arm": a,
                "reused": f"{paired.OUT.name}/{from_arm}",
            }
            if key in target and target[key] != copy:
                raise ValueError("An archived matched record changed")
            if key not in target:
                agreement.append(root / file, copy)


def report():
    for name in agreement.REPOS:
        root = OUT / name
        q, ss, cfg = design(name)
        arr, definitions, inventory = ev.data_for_report(
            name, folder=root, design=(q, ss, cfg)
        )
        credit = ledger(root / "note-credit.jsonl", ["id"], {(k,) for k in q})
        result = {"inventory": inventory}
        for label, predicate in (("all", lambda k: True), ("audited", acceptable)):
            ix = [i for i, k in enumerate(sorted(q)) if predicate(k)]
            if not ix:
                continue
            pt, bs = stats.distribution(
                {a: x[ix] for a, x in arr.items()},
                [definitions[i] for i in ix],
                agreement.seed("note-ceiling", name),
            )
            r = ev.drop_unused(
                stats.interval_report(
                    pt,
                    bs,
                    [
                        ("oracle", "base"),
                        ("oracle", "locator"),
                        ("oracle", "selective"),
                        ("locator", "base"),
                    ],
                )
            )
            r["definitions"] = len(ix)
            r["note_alone_credit"] = fmean(
                credit[(sorted(q)[i],)]["score"] / 100 for i in ix
            )
            result[label] = r
        write_json(root / "result.json", result)
        print(
            name,
            result["all"]["note_alone_credit"],
            {a: round(v["E2"], 2) for a, v in result["all"]["conditions"].items()},
            flush=True,
        )


def audited_comparison():
    pooled = {}
    for name in agreement.REPOS:
        q, ss, cfg = paired.design(name)
        arr, defs, _ = ev.data_for_report(
            name, folder=paired.OUT / name, design=(q, ss, cfg)
        )
        repo = {}
        for label in ("named", "unnamed"):
            ix = [
                i
                for i, k in enumerate(sorted(q))
                if k.endswith("-" + label) and acceptable(k)
            ]
            pt, bs = stats.distribution(
                {a: x[ix] for a, x in arr.items()},
                [defs[i] for i in ix],
                agreement.seed("paired-audited", name),
            )
            repo[label] = ev.drop_unused(
                stats.interval_report(
                    pt,
                    bs,
                    [
                        ("selective", "base"),
                        ("selective", "sheet"),
                        ("literal", "base"),
                    ],
                )
            )
            pooled[name, label] = (pt, bs)
        write_json(paired.OUT / name / "audited.json", repo)
    import numpy as np

    result = {}
    for label in ("named", "unnamed"):
        arms = next(iter(pooled.values()))[0]
        pt = {
            a: np.mean([pooled[n, label][0][a] for n in agreement.REPOS], axis=0)
            for a in arms
        }
        bs = {
            g: {
                a: np.mean([pooled[n, label][1][g][a] for n in agreement.REPOS], axis=0)
                for a in arms
            }
            for g in ("task", "definition")
        }
        result[label] = ev.drop_unused(
            stats.interval_report(
                pt,
                bs,
                [("selective", "base"), ("selective", "sheet"), ("literal", "base")],
            )
        )
    write_json(paired.OUT / "analysis" / "audited.json", result)


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await paired_behavior.run_all([one(n, sampler) for n in agreement.REPOS])
    report()
    audited_comparison()


if __name__ == "__main__":
    asyncio.run(main())
