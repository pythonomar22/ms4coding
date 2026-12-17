"""Independently test whether learned passage descriptions justify their cost beyond location."""

import argparse
import asyncio
import json
from collections import Counter

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement, integration_eval, passage_content, structural_coverage, upstream_study
from ..train import dependence
from . import corpus_passages as corpus
from . import explanation_eval as ev
from . import (
    memory_replica_report as stats,
)
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/compact-source-replication-v1"
TREATMENTS = ("descriptions", "wrong", "headers", "raw_prefix", "raw")
PAIRS = [
    ("descriptions", a)
    for a in ("base", "sheet", "wrong", "headers", "raw_prefix", "raw")
]
PAIRS += [("raw", "base"), ("headers", "base")]


def design(n):
    folder = OUT / n
    qs = read(folder / "questions.json")
    tests = read(folder / "execution.json")
    if len(qs) != 8 or len(tests) < 6:
        raise ValueError("Insufficient practical workflows or native test modules")
    bank = corpus.bank(n)
    notes, perm = passage_content.annotations(n)
    encode = corpus.render.TOKENIZER.encode_ordinary
    sheetroot = ROOT / "runs/direct-k5/cheatsheets"
    sheet = (sheetroot / (n + ".md")).read_text()
    if sheet.strip() != read(sheetroot / (n + ".json"))["answer"].strip():
        raise ValueError("Original native study sheet changed")
    ctx = {a: {} for a in TREATMENTS}
    choices = {}
    overlap = {}
    sizes = {}
    for k, v in qs.items():
        ids = corpus.select(n, v["question"])
        choices[k] = ids
        blocks = {a: [] for a in TREATMENTS}
        for j in ids:
            e = bank[j]
            head, _, code = e["text"].partition("\n")
            note = notes[j]
            for a, body in (
                ("descriptions", note),
                ("wrong", notes[perm[j]]),
                ("raw_prefix", passage_content.prefix(code, len(encode(note)))),
                ("raw", code),
            ):
                blocks[a].append(head + "\n" + body)
            blocks["headers"].append(head)
        for a in TREATMENTS:
            ctx[a][k] = corpus.INTRO + "\n\n" + "\n\n".join(blocks[a]) if ids else None
        sizes[k] = {a: len(encode(ctx[a][k] or "")) for a in TREATMENTS}
        target = structural_coverage.evidence(v)
        overlap[k] = dict(
            zip(
                passage_content.screen.METRICS,
                passage_content.screen.metrics(bank, ids, target),
                strict=True,
            )
        )
    ctx.update(base=dict.fromkeys(qs), sheet=dict.fromkeys(qs, sheet))
    cfg = {
        "model": MODEL,
        "judge_model": MODEL,
        "commit": CODEBASES[n].commit,
        "budgets": [0, 5],
        "samples": 3,
        "seed": 437317,
        "window": 65536,
        "final_effort": 900,
        "tool_effort": 900,
        "temperature": 1,
        "tasks": {
            k: {
                "definition": v["definition"],
                "question_sha256": dependence.digest(v["question"]),
                "rubric_sha256": dependence.digest(json.dumps(v, sort_keys=True)),
            }
            for k, v in qs.items()
        },
        "sha256": {
            a: {k: dependence.digest(t) if t else None for k, t in d.items()}
            for a, d in ctx.items()
        },
        "addresses": choices,
        "context_tokens": sizes,
        "coverage": overlap,
        "upstream_modules_used_in_previous_studies": sorted(
            {r["module"] for r in tests} & set(upstream_study.FILES[n])
        ),
        "test_cases": sum(len(r["passed"]) for r in tests),
    }
    freeze(folder / "config.json", cfg)
    return qs, ctx, cfg


def measure(n, x):
    folder = OUT / n
    arrays, groups, inventory = ev.data_for_report(n, folder=folder, design=x)
    calibration = read(folder / "calibration.json")
    ids = sorted(x[0])
    anomalous = {
        k
        for k, v in calibration["per_question"].items()
        if v["gold"] < 95 or v["wrong"] > 5 or not 35 <= v["partial"] <= 65
    }
    reports = {}
    output = {}
    for g, subset in (
        ("all", ids),
        ("calibrated", [k for k in ids if k not in anomalous]),
    ):
        if not subset:
            output[g] = None
            continue
        ix = [ids.index(k) for k in subset]
        pts, bs = stats.distribution(
            {a: v[ix] for a, v in arrays.items()},
            [groups[i] for i in ix],
            agreement.seed("compact-practical-clusters", n),
        )
        reports[g] = pts, bs
        output[g] = ev.drop_unused(stats.interval_report(pts, bs, PAIRS))
    write_json(
        folder / "result.json",
        {
            "analyses": output,
            "anomalous_calibrations": sorted(anomalous),
            "calibration": calibration,
            "inventory": inventory,
            "source_module_counts": dict(Counter(groups)),
        },
    )
    return reports


def aggregate(per):
    pts = {a: np.mean([x[0][a] for x in per], axis=0) for a in per[0][0]}
    bs = {
        g: {a: np.mean([x[1][g][a] for x in per], axis=0) for a in pts}
        for g in ("task", "definition")
    }
    return ev.drop_unused(stats.interval_report(pts, bs, PAIRS))


async def main(only):
    ex = {n: design(n) for n in agreement.REPOS}
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                integration_eval.calibrate(n, s, x[0], folder=OUT / n)
                for n, x in ex.items()
            ]
            + [
                ev.run(n, s, folder=OUT / n, design=x, share_draws=True)
                for n, x in ex.items()
            ]
        )
    per = {n: measure(n, x) for n, x in ex.items()}
    main = aggregate([v["all"] for v in per.values()])
    clean = (
        aggregate([v["calibrated"] for v in per.values()])
        if all("calibrated" in v for v in per.values())
        else None
    )
    c = main["contrasts"]
    idx = stats.ENDPOINTS.index("k5_passed")
    checks = {
        "three_above_base_and_lower": c["descriptions minus base"]["E2"]["delta"] >= 3
        and c["descriptions minus base"]["E2"]["definition_95"][0] > 0,
        "above_wrong_lower": c["descriptions minus wrong"]["E2"]["definition_95"][0]
        > 0,
        "above_both_references_each": all(
            x["all"][0]["descriptions"][0]
            > max(x["all"][0][a][0] for a in ("base", "sheet"))
            for x in per.values()
        ),
        "above_headers": c["descriptions minus headers"]["E2"]["delta"] > 0,
        "retain_k5_each": all(
            x["all"][0]["descriptions"][idx] >= x["all"][0]["base"][idx] - 0.05
            for x in per.values()
        ),
        "within_two_of_raw": c["descriptions minus raw"]["E2"]["delta"] >= -2,
    }
    write_json(
        OUT / "analysis/decision.json",
        {
            "primary": main,
            "excluding_calibration_anomalies": clean,
            "checks": checks,
            "replicated": all(checks.values()),
        },
    )
    print(
        "Fresh practical compact source",
        c["descriptions minus base"]["E2"],
        checks,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--verify-native", action="store_true")
    opts = p.parse_args()
    if opts.verify_native:
        # This study bank is frozen production code. No upstream tests were available to its writer.
        asyncio.run(
            run_all(
                [
                    integration_eval.prepare(
                        n, folder=OUT / n, excluded_test_modules=()
                    )
                    for n in agreement.REPOS
                ]
            )
        )
    else:
        asyncio.run(main(opts.report_only))
