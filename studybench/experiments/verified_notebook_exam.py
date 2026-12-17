"""Run the frozen external behavior notebook against the original public-protocol exam harness."""

import argparse
import asyncio
import csv
import json
from pathlib import Path

import numpy as np
import tinker
from dotenv import load_dotenv

from .. import agent
from ..config import BUDGETS, CODEBASES, JUDGE, MODEL, ROOT, TESTSET_DIR
from ..judges import judge_dirname
from ..run import write_json
from . import agreement, behavior_explanations, budget_bounds, corpus_passages, guide_applicability
from ..train import dependence
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/verified-notebook-exam"
BASE = ROOT / "runs/direct-k5"
BUDGET_NAMES = ("direct", "k5")


def questions(n):
    content = map(json.loads, (TESTSET_DIR / (n + ".jsonl")).read_text().splitlines())
    qs = {q["id"]: q for q in content}
    if len(qs) != 50:
        raise ValueError("Unexpected exam population")
    return qs


async def routing(n, s, only=False):
    q = questions(n)
    cfg = read(OUT / "analysis/freeze.json")
    bank, ix = behavior_explanations.bank(n)
    if (
        dependence.digest((behavior_explanations.OUT / n / "bank.json").read_text())
        != cfg["banks"][n]
        or guide_applicability.PROMPT != cfg["reader"]
    ):
        raise ValueError("Frozen bank or classifier changed")
    dest = OUT / "routing" / n
    ids = {
        k: next(iter(corpus_passages.ranked_passages(ix, r["question"])), None)
        for k, r in q.items()
    }
    freeze(
        dest / "question-hashes.json",
        {k: dependence.digest(r["question"]) for k, r in q.items()},
    )
    keys = {(k, flip) for k, j in ids.items() if j for flip in (False, True)}
    path = dest / "checks.jsonl"
    fields = ["task", "flip"]
    old = ledger(path, fields, keys)

    async def one(k, flip):
        r = await guide_applicability.reader(
            s,
            q[k]["question"],
            bank[ids[k]]["text"],
            flip,
            agreement.seed("behavior-explanation-gate", n, "exam", k, flip),
        )
        agreement.append(path, {"task": k, "flip": flip, **r})

    if not only:
        await run_all([one(*key) for key in sorted(keys - old.keys())])
    rows = ledger(path, fields, keys)
    if keys != rows.keys():
        raise ValueError("Incomplete applicability decisions")
    dec = {}
    for k, j in ids.items():
        checks = [rows[k, f] for f in (False, True)] if j else []
        dec[k] = {
            "page": j,
            "show": bool(checks)
            and all(x["p_accept"] >= cfg["threshold"] for x in checks),
            "input": sum(x["input"] for x in checks),
            "output": sum(x["output"] for x in checks),
        }
    freeze(dest / "decisions.json", dec)
    print(
        n,
        "checks",
        len(rows),
        "accepted",
        sum(r["show"] for r in dec.values()),
        "/",
        len(q),
        flush=True,
    )
    return dec


def result(n, dec):
    qs = questions(n)
    bank, _ = behavior_explanations.bank(n)
    archive = BASE / "grades" / judge_dirname(JUDGE)
    with (archive / "trials.csv").open() as stream:
        rows = {
            (r["condition"], r["question_id"], r["budget"], int(r["rollout"])): r
            for r in csv.DictReader(stream)
            if r["codebase"] == n
        }
    keys = {
        (a, k, b, i)
        for a in ("nostudy", "cheatsheet")
        for k in qs
        for b in BUDGET_NAMES
        for i in range(3)
    }
    if set(rows) != keys:
        raise ValueError("Archived exam cells differ from the frozen population")
    cells = {
        a: np.zeros((len(qs), 2, 3, 2), dtype=float)
        for a in ("nostudy", "cheatsheet", "notebook")
    }
    endpoints = {a: set() for a in ("nostudy", "cheatsheet")}
    for qi, k in enumerate(sorted(qs)):
        for bi, b in enumerate(BUDGET_NAMES):
            for i in range(3):
                for arm, models in endpoints.items():
                    rel = Path(n) / arm / b / f"{k}__r{i}.json"
                    src = read(BASE / "trials" / rel)
                    gr = read(archive / rel)
                    row = rows[arm, k, b, i]
                    if (
                        src["question_id"] != k
                        or src["messages"][1]["content"] != qs[k]["question"]
                        or src["commit"] != CODEBASES[n].commit
                        or src["condition"] != arm
                        or gr["judge"] != JUDGE
                        or gr["score"] != float(row["score"])
                        or src["input_tokens"] != int(row["input_tokens"])
                        or src["output_tokens"] != int(row["output_tokens"])
                    ):
                        raise ValueError(
                            "Archived question, grade or token accounts differ"
                        )
                    if arm == "nostudy":
                        expected_prompt = agent.answer_prompt(
                            CODEBASES[n], BUDGETS[b], None
                        )
                        if (
                            src["messages"][0]["content"] != expected_prompt
                            or src["model"] != MODEL
                        ):
                            raise ValueError(
                                "Abstention prompt or model differs from archived base"
                            )
                    models.add(src["model"])
                    cells[arm][qi, bi, i] = [
                        src["input_tokens"] / 6 + src["output_tokens"],
                        gr["score"],
                    ]
                if dec[k]["show"]:
                    rel = Path(n) / "notebook" / b / f"{k}__r{i}.json"
                    src = read(OUT / "trials" / rel)
                    gr = read(OUT / "grades" / judge_dirname(JUDGE) / rel)
                    page = bank[dec[k]["page"]]["text"]
                    if (
                        src["messages"][0]["content"]
                        != agent.answer_prompt(CODEBASES[n], BUDGETS[b], page)
                        or src["messages"][1]["content"] != qs[k]["question"]
                        or src["model"] != MODEL
                        or gr["judge"] != JUDGE
                    ):
                        raise ValueError("Study draw or grade differs")
                    v = [src["input_tokens"] / 6 + src["output_tokens"], gr["score"]]
                else:
                    v = cells["nostudy"][qi, bi, i].copy()
                v[0] += dec[k]["input"] / 6 + dec[k]["output"]
                cells["notebook"][qi, bi, i] = v
    w = np.vstack(
        [
            np.ones(len(qs)),
            np.random.default_rng(
                agreement.seed("verified-notebook-exam-questions", n)
            ).multinomial(len(qs), np.full(len(qs), 1 / len(qs)), size=5000),
        ]
    )
    w /= w.sum(axis=1, keepdims=True)
    samples = {}
    for a, x in cells.items():
        coords = np.einsum("rq,qbm->rbm", w, x.mean(axis=2))
        samples[a] = np.column_stack(
            (
                budget_bounds.frontier(coords),
                coords[:, 0, 1],
                coords[:, 0, 0],
                coords[:, 1, 1],
                coords[:, 1, 0],
            )
        )
    original = read(archive / "summary.json")
    for a in endpoints:
        prior = next(
            z
            for z in original["expertise"]
            if z["codebase"] == n and z["condition"] == a
        )
        if not np.isclose(samples[a][0, 0], prior["expertise"], atol=1e-8):
            raise ValueError("Original expertise score failed to reproduce")
    accepted = sum(r["show"] for r in dec.values())
    summary = {
        **summarize(samples),
        "questions": len(qs),
        "admissions": accepted,
        "replayed": (len(qs) - accepted) * 6,
        "fresh": accepted * 6,
        "mean_reader_tokens": float(
            np.mean([v["input"] / 6 + v["output"] for v in dec.values()])
        ),
        "archived_serving_models": {a: sorted(vals) for a, vals in endpoints.items()},
    }
    write_json(OUT / "analysis" / (n + ".json"), summary)
    return samples


def summarize(samples):
    metrics = ("E2", "direct_score", "direct_cost", "k5_score", "k5_cost")
    return {
        "conditions": {
            a: dict(zip(metrics, x[0].tolist(), strict=True))
            for a, x in samples.items()
        },
        "contrasts": {
            c: {
                m: {
                    "estimate": float(d[0, j]),
                    "question_95": np.quantile(d[1:, j], [0.025, 0.975]).tolist(),
                }
                for j, m in enumerate(metrics)
            }
            for c in ("nostudy", "cheatsheet")
            for d in [samples["notebook"] - samples[c]]
        },
    }


async def main(only):
    s = None
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    ds = await run_all([routing(n, s, only) for n in agreement.REPOS])
    rep = {n: result(n, d) for n, d in zip(agreement.REPOS, ds, strict=True)}
    pooled = summarize(
        {
            a: np.mean([data[a] for data in rep.values()], axis=0)
            for a in rep[agreement.REPOS[0]]
        }
    )
    c = pooled["contrasts"]
    checks = {
        "positive_lower_vs_both": all(
            v["E2"]["question_95"][0] > 0 for v in c.values()
        ),
        "positive_each_vs_both": all(
            v["notebook"][0, 0] > max(v[a][0, 0] for a in ("nostudy", "cheatsheet"))
            for v in rep.values()
        ),
        "retain_k5_each": all(
            v["notebook"][0, 3] >= v["nostudy"][0, 3] - 5 for v in rep.values()
        ),
    }
    write_json(
        OUT / "analysis/decision.json",
        {**pooled, "checks": checks, "passed": all(checks.values())},
    )
    print(
        "Exam E2",
        {a: r["E2"] for a, r in pooled["conditions"].items()},
        checks,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
