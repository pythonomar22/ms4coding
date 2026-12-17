"""Run prospective lower-coverage source-guide transfer on offline DSPy operations."""

import argparse
import ast
import asyncio
import json
import subprocess

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement, rule_guides, rule_locators, rule_report, rule_transfer
from ..train import dependence
from .explanation_pool import read
from .opening_query import freeze, ledger
from .rule_dspy_inputs import prepare

OUT = ROOT / "runs/train/dspy-executable-rule-transfer-v1"
D = OUT / "dspy"
M = "dspy/evaluate/metrics.py"
OPERATIONS = {
    "Example.keys": ("dspy/primitives/example.py", ["Example.keys"]),
    "Example.labels": (
        "dspy/primitives/example.py",
        ["Example.with_inputs", "Example.inputs", "Example.keys", "Example.labels"],
    ),
    "Prediction.from_completions": (
        "dspy/primitives/prediction.py",
        ["Completions.__init__", "Completions.items", "Prediction.from_completions"],
    ),
    "Completions.__getitem__": (
        "dspy/primitives/prediction.py",
        ["Completions.__init__", "Completions.__len__", "Completions.__getitem__"],
    ),
    "majority": ("dspy/predict/aggregation.py", ["default_normalize", "majority"]),
    "normalize_text": (M, ["normalize_text"]),
    "answer_exact_match": (
        M,
        [
            "normalize_text",
            "em_score",
            "f1_score",
            "EM",
            "F1",
            "_answer_match",
            "answer_exact_match",
        ],
    ),
    "hotpot_f1_score": (M, ["normalize_text", "hotpot_f1_score"]),
    "infer_prefix": ("dspy/signatures/signature.py", ["infer_prefix"]),
    "Signature.insert": ("dspy/signatures/signature.py", ["Signature.insert"]),
    "_translate_pydantic_field_constraints": (
        "dspy/signatures/field.py",
        ["PYDANTIC_CONSTRAINT_MAP", "_translate_pydantic_field_constraints"],
    ),
    "DataLoader.train_test_split": (
        "dspy/datasets/dataloader.py",
        ["DataLoader.train_test_split"],
    ),
    "batch": ("dspy/dsp/utils/utils.py", ["batch"]),
    "zipstar": ("dspy/dsp/utils/utils.py", ["zipstar"]),
    "groupby_first_item": ("dspy/dsp/utils/utils.py", ["groupby_first_item"]),
    "lengths2offsets": ("dspy/dsp/utils/utils.py", ["lengths2offsets"]),
}


def source(path, symbols):
    text = (CORPORA["dspy"].repo / path).read_text()
    defs = {}
    for v in ast.parse(text).body:
        if isinstance(v, ast.ClassDef):
            defs.update(
                {
                    v.name + "." + f.name: f
                    for f in v.body
                    if isinstance(f, ast.FunctionDef)
                }
            )
        elif isinstance(v, ast.FunctionDef):
            defs[v.name] = v
        elif isinstance(v, ast.Assign) and isinstance(v.targets[0], ast.Name):
            defs[v.targets[0].id] = v
    return "\n\n".join(ast.get_source_segment(text, defs[s]) for s in symbols)


def design_study():
    repo = CORPORA["dspy"].repo
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    if not rev.startswith(CODEBASES["dspy"].commit) or subprocess.check_output(
        ["git", "diff", "HEAD", "--", *{v[0] for v in OPERATIONS.values()}], cwd=repo
    ):
        raise ValueError("Unexpected DSPy revision")
    sites = {
        k: {"path": p, "symbol": k, "excerpt": source(p, syms)}
        for k, (p, syms) in OPERATIONS.items()
    }
    sites["majority"]["excerpt"] += "\n\n" + source(M, ["normalize_text"])
    order = sorted(
        sites, key=lambda k: (agreement.seed("rule-guide-complement-v1", "dspy", k), k)
    )
    return {
        "model": MODEL,
        "commit": rev,
        "instruction": rule_guides.STUDY,
        "sources": sites,
        "assignment": {"A": order[:4], "B": order[4:8]},
        "not_assigned": order[8:],
    }


async def study():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    cfg = await asyncio.to_thread(design_study)
    await rule_guides.study("dspy", s, folder=D, config=cfg)
    print("Assignments", cfg["assignment"], flush=True)


def evaluation():
    qs = read(D / "questions.json")
    study_cfg = read(D / "study.json")
    guides = read(D / "guides.json")
    full = (ROOT / "runs/direct-k5/cheatsheets/dspy.md").read_text()
    if (
        full.strip()
        != read(ROOT / "runs/direct-k5/cheatsheets/dspy.json")["answer"].strip()
    ):
        raise ValueError("Original sheet changed")
    texts = {
        "base": None,
        "sheet": full,
        **{a: v["text"] for a, v in guides.items()},
        **rule_locators.sheets(study_cfg, guides),
    }
    cfg = {
        "model": MODEL,
        "commit": study_cfg["commit"],
        "seed": 51983,
        "samples": 2,
        "budgets": [0, 5],
        "window": 65536,
        "temperature": 1,
        "final_effort": 500,
        "tool_effort": 900,
        "sheets": {k: dependence.digest(s) if s else None for k, s in texts.items()},
        "questions_sha256": dependence.digest(json.dumps(qs, sort_keys=True)),
        "assignment": study_cfg["assignment"],
        "not_assigned": study_cfg["not_assigned"],
        "present": {a: v["families"] for a, v in guides.items()},
    }
    freeze(D / "config.json", cfg)
    return qs, texts, cfg


def report():
    qs, arms, cfg = evaluation()
    keys = {(a, k, b, i) for a in arms for k in qs for b in (0, 5) for i in (0, 1)}
    rows = ledger(D / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if rows.keys() != keys:
        raise ValueError("Missing DSPy episode")
    fs = sorted(OPERATIONS)
    cells = {}
    for a in arms:
        matrix = []
        for f in fs:
            budgets = []
            for b in (0, 5):
                subset = [
                    r
                    for (arm, k, budget, _), r in rows.items()
                    if arm == a and qs[k]["family"] == f and budget == b
                ]
                for r in subset:
                    truth = rule_transfer.score(
                        r["answer"],
                        qs[r["task"]]["expected"],
                        r["failed"] or r["capped"],
                    )
                    if r["hits"] != truth["hits"] or not np.isclose(
                        r["cost"], sum(i / 6 + o for i, o in r["calls"])
                    ):
                        raise ValueError("Execution grade or cost changed")
                if len(subset) != 4:
                    raise ValueError("Missing family cell")
                budgets.append(
                    [
                        100 * np.mean([r["credit"] for r in subset]),
                        np.mean([r["cost"] for r in subset]),
                    ]
                )
            matrix.append(budgets)
        cells[a] = np.array(matrix)

    def aggregate(weights):
        v = {
            a: rule_report.endpoints(np.einsum("rf,fbm->rbm", weights, x))
            for a, x in cells.items()
        }
        v["mean_guides"] = (v["A"] + v["B"]) / 2
        v["mean_locators"] = (v["locator_A"] + v["locator_B"]) / 2
        return v

    point = aggregate(np.full((1, len(fs)), 1 / len(fs)))
    draws = {}
    for cluster, ids in (("family", fs), ("file", [OPERATIONS[f][0] for f in fs])):
        unique = sorted(set(ids))
        draws_by_id = np.random.default_rng(
            agreement.seed("dspy-guide-ci", cluster)
        ).multinomial(len(unique), np.ones(len(unique)) / len(unique), size=5000)
        weights = draws_by_id[:, [unique.index(x) for x in ids]]
        draws[cluster] = aggregate(weights / weights.sum(axis=1, keepdims=True))
    contrasts = {}
    for a, b in (
        ("mean_guides", "base"),
        ("mean_guides", "sheet"),
        ("mean_guides", "mean_locators"),
        ("mean_locators", "base"),
    ):
        contrasts[f"{a} minus {b}"] = {
            m: {
                "delta": float(point[a][0, i] - point[b][0, i]),
                **{
                    c: np.percentile(d[a][:, i] - d[b][:, i], [2.5, 97.5]).tolist()
                    for c, d in draws.items()
                },
            }
            for i, m in enumerate(rule_report.METRICS)
        }
    strata = {}
    chosen = cfg["assignment"]

    def summarize(xs):
        return dict(
            zip(
                rule_report.METRICS,
                rule_report.endpoints([np.mean(xs, axis=0)])[0],
                strict=True,
            )
        )

    for group in ("assigned", "other_guide", "outside_both"):
        pool = {k: [] for k in ("guide", "base", "sheet", "locator")}
        for a, other in (("A", "B"), ("B", "A")):
            for f in (
                chosen[a]
                if group == "assigned"
                else chosen[other]
                if group == "other_guide"
                else cfg["not_assigned"]
            ):
                i = fs.index(f)
                for tag, arm in (
                    ("guide", a),
                    ("base", "base"),
                    ("sheet", "sheet"),
                    ("locator", "locator_" + a),
                ):
                    pool[tag].append(cells[arm][i])
        strata[group] = {k: summarize(xs) for k, xs in pool.items()}
    c = contrasts["mean_guides minus base"]
    passed = (
        c["E2"]["family"][0] > 0
        and contrasts["mean_guides minus sheet"]["E2"]["delta"] > 0
        and c["k5_credit"]["delta"] >= -5
    )
    result = {
        "advance": bool(passed),
        "conditions": {
            a: dict(zip(rule_report.METRICS, v[0], strict=True))
            for a, v in point.items()
        },
        "contrasts": contrasts,
        "strata": strata,
        "families": {
            f: {a: summarize([v[i]]) for a, v in cells.items()}
            for i, f in enumerate(fs)
        },
        "inventory": {
            a: {
                "episodes": sum(r["arm"] == a for r in rows.values()),
                "unparsed": sum(
                    r["arm"] == a and not r["parsed"] for r in rows.values()
                ),
                "capped": sum(r["arm"] == a and r["capped"] for r in rows.values()),
                "failed": sum(
                    r["arm"] == a and bool(r["failed"]) for r in rows.values()
                ),
            }
            for a in arms
        },
    }
    write_json(D / "result.json", result)
    print("DSPy advance", bool(passed), c["E2"], flush=True)


async def main(mode):
    if mode == "study":
        return await study()
    if mode == "report":
        return report()
    if not read(rule_guides.OUT / "analysis/decision.json")["advance"]:
        raise ValueError("Prior mechanistic comparison did not meet its gate")
    await prepare(D, OPERATIONS)
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await rule_transfer.run("dspy", sampler, folder=D, experiment=evaluation())
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("study", "evaluate", "report"))
    asyncio.run(main(parser.parse_args().mode))
