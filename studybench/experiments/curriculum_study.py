"""Fix independent notebook assignments, pretest on old cases, then write verified-example lessons."""

import asyncio
import json
from collections import Counter, defaultdict

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement, portable_behavior, rule_transfer
from ..train import data, dependence
from . import predict_correct_study as study
from . import (
    pretest_curriculum as curriculum,
)
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/independent-behavior-notebooks-v1"
PRESEED = 922351
ASSESS_SEED = 731851


def assignments(n, items):
    byfile = defaultdict(list)
    for k, v in items.items():
        byfile[v["file"]].append(k)
    counts = {"A": 0, "B": 0}
    mapping = {}
    for f in sorted(
        byfile, key=lambda f: (agreement.seed("independent-notebook-files", n, f), f)
    ):
        book = min(counts, key=lambda a: (counts[a], a))
        counts[book] += len(byfile[f])
        mapping.update({k: book for k in byfile[f]})
    all_paths = {
        a: {d["path"] for k, v in items.items() if mapping[k] == a for d in v["defs"]}
        for a in counts
    }
    freeze(
        OUT / n / "assignment.json",
        {
            "books": mapping,
            "operations": counts,
            "all_annotated_files_shared": sorted(all_paths["A"] & all_paths["B"]),
        },
    )
    return mapping


def question(stem, args):
    return (
        stem.strip()
        + "\n\nFor the two inputs below, return only a JSON array containing the two scalar results in input order.\n"
        + "\n".join(
            f"Input {i}: {study.beh.api.wire(x)}" for i, x in enumerate(args, 1)
        )
    )


async def pretest(n, s):
    folder = OUT / n
    items = read(curriculum.OUT / n / "items.json")
    mapping = assignments(n, items)
    texts = await portable_behavior.wordings(n, s, folder, items)
    old_q, new_q = {}, {}
    for k, v in items.items():
        stem = texts[k] or (
            study.beh.INTRO
            + v["spec"]
            + "\nPredict the returned value at this output path: "
            + study.beh.api.wire(v["path"])
            + "."
        )
        common = {
            "family": v["family"],
            "file": v["file"],
            "study_book": mapping[k],
            "wording_fallback": not bool(texts[k]),
        }
        old = v["pretest_cases"]
        old_q[k] = {
            **common,
            "question": question(stem, [x["input"] for x in old]),
            "expected": [x["value"] for x in old],
        }
        pair = v["assessment"]
        new_q[k] = {
            **common,
            "question": question(stem, pair["args"]),
            "expected": pair["outputs"],
        }
    freeze(folder / "pretest-questions.json", old_q)
    freeze(folder / "assessment-questions.json", new_q)
    pre = folder / "pretest"
    cfg = {
        "model": MODEL,
        "seed": PRESEED,
        "budgets": [0],
        "samples": 2,
        "final_effort": 900,
        "temperature": 1,
        "window": 65536,
        "questions": dependence.digest(study.beh.api.wire(old_q)),
    }
    freeze(pre / "config.json", cfg)
    await rule_transfer.run(n, s, folder=pre, experiment=(old_q, {"base": None}, cfg))
    rows = ledger(
        pre / "episodes.jsonl",
        rule_transfer.FIELDS,
        {("base", k, 0, i) for k in items for i in (0, 1)},
    )
    errors = {
        k: 1 - sum(rows["base", k, 0, i]["credit"] for i in (0, 1)) / 2 for k in items
    }
    ordered = sorted(
        items,
        key=lambda k: (-errors[k], agreement.seed("pretest-priority-tie", n, k), k),
    )
    chosen = ordered[: (len(ordered) + 1) // 2]
    freeze(
        folder / "priority.json",
        {
            "old_error": errors,
            "selected": chosen,
            "error_counts": dict(Counter(str(x) for x in errors.values())),
            "pretest_cost": sum(r["cost"] for r in rows.values()),
            "selected_before_assessment": True,
        },
    )
    print(
        n,
        "pretested",
        len(items),
        "operations; selected",
        len(chosen),
        "fallback wordings",
        sum(v["wording_fallback"] for v in new_q.values()),
        flush=True,
    )


async def publish(n, s):
    folder = OUT / n
    items = read(curriculum.OUT / n / "items.json")
    specs = {
        v["id"]: v
        for v in map(
            json.loads,
            study.beh.CORPORA[n]
            .out("contracts", "prompts.jsonl")
            .read_text()
            .splitlines(),
        )
        if v["id"] in items
    }
    materials = {}
    for k, v in items.items():
        r = specs[k]
        materials[k] = {
            "family": v["family"],
            "path": v["path"],
            "demos": v["study_examples"],
            "context": study.TASK
            + "\nWorkflow:\n"
            + r["task"]
            + "\nVerified program:\n"
            + r["reference"]
            + "\nProduction definitions:\n"
            + data.source_block(n, v["defs"])
            + "\nOutput path: "
            + study.beh.api.wire(v["path"]),
        }
    await study.study(n, s, materials, folder=folder, kinds=("passive",), editions=(0,))


async def main():
    if not read(curriculum.OUT / "analysis/supply.json")["advance"]:
        print("Curriculum did not qualify", flush=True)
        return
    for n in agreement.REPOS:
        assignments(n, read(curriculum.OUT / n / "items.json"))
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all([pretest(n, s) for n in agreement.REPOS])
    await run_all([publish(n, s) for n in agreement.REPOS])
    freeze(OUT / "analysis/published.json", {"repositories": list(agreement.REPOS)})


if __name__ == "__main__":
    asyncio.run(main())
