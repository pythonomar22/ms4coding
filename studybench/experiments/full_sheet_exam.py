"""Four-exam evaluation of selective consultation of the original repository study guides."""

import argparse
import asyncio
import csv
from pathlib import Path

import numpy as np
import tinker
from dotenv import load_dotenv

from .. import agent
from ..config import BUDGETS, CODEBASES, JUDGE, MODEL, ROOT
from ..judges import judge_dirname
from ..run import write_json
from . import (
    agreement,
    budget_bounds,
    cheatsheet_passages,
    corpus_passages,
    guide_applicability,
    verified_notebook_exam,
)
from ..train import dependence
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/full-sheet-routing-exam"
BASE = verified_notebook_exam.BASE
BUDGETS_USED = ("direct", "k5")
PROMPT = """A developer has one complete question about the repository. At study time a colleague wrote a long repository guide. Below are the two best matching excerpts. Decide whether consulting the guide is worth its cost for answering this specific question. Choose use if the excerpts contain a concrete repository API, usage example, or behavioral rule that resolves an important part of the requested work. Choose skip for topical vocabulary or generic advice without such evidence. A competent developer can otherwise work normally. Return only the selected uppercase label."""
BRANCHES = ("nostudy", "cheatsheet")


def prepare(n):
    cfg = read(BASE / "cheatsheets" / (n + ".json"))
    sheet = (BASE / "cheatsheets" / (n + ".md")).read_text()
    if cfg["commit"] != CODEBASES[n].commit or cfg["answer"].strip() != sheet.strip():
        raise ValueError("Stored guide differs from original")
    chunks = cheatsheet_passages.passages(sheet)
    ix = corpus_passages.lexical_index(
        {k: {"path": "", "content": v["stem"]} for k, v in chunks.items()}
    )
    qs = {k: q["question"] for k, q in verified_notebook_exam.questions(n).items()}
    ids = {k: corpus_passages.ranked_passages(ix, q)[:2] for k, q in qs.items()}
    freeze(
        OUT / "routing" / n / "config.json",
        {
            "commit": CODEBASES[n].commit,
            "sheet_sha256": dependence.digest(sheet),
            "prompt": PROMPT,
            "selected_passages": ids,
            "question_hashes": {k: dependence.digest(q) for k, q in qs.items()},
        },
    )
    return qs, {k: "\n\n".join(chunks[j]["stem"] for j in js) for k, js in ids.items()}


async def route(n, s, only):
    qs, passages = prepare(n)
    folder = OUT / "routing" / n
    keys = {(k, f) for k in qs if passages[k] for f in (False, True)}
    path = folder / "checks.jsonl"
    fields = ["id", "flip"]
    saved = ledger(path, fields, keys)

    async def one(k, f):
        yes, no = ("B", "A") if f else ("A", "B")
        opts = (
            ("Skip the guide.", "Use the guide.")
            if f
            else ("Use the guide.", "Skip the guide.")
        )
        prompt = f"{PROMPT}\n\nQuestion:\n{qs[k]}\n\nGuide excerpts:\n{passages[k]}\n\nA. {opts[0]}\nB. {opts[1]}"
        r = await guide_applicability.binary(
            s, prompt, yes, no, agreement.seed("full-sheet-exam", n, k, f)
        )
        agreement.append(path, {"id": k, "flip": f, **r})

    if not only:
        await run_all([one(*key) for key in sorted(keys - saved.keys())])
    rows = ledger(path, fields, keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete reader calls")
    choices = {}
    for k in qs:
        rs = [rows[k, f] for f in (False, True)] if passages[k] else []
        choices[k] = {
            "show": bool(rs) and all(r["p_accept"] > r["p_withhold"] for r in rs),
            "input": sum(r["input"] for r in rs),
            "output": sum(r["output"] for r in rs),
        }
    freeze(folder / "decisions.json", choices)
    print(n, sum(r["show"] for r in choices.values()), "/", len(choices), flush=True)
    return choices


METRICS = ("E2", "direct_score", "direct_cost", "k5_score", "k5_cost")


def summaries(samples):
    conditions = {
        a: dict(zip(METRICS, x[0].tolist(), strict=True)) for a, x in samples.items()
    }
    comparisons = {}
    for a in ("routed", "permuted", "out_of_draw", "global_out_of_draw", "same_draw"):
        for b in (
            ("nostudy", "cheatsheet", "permuted") if a == "routed" else ("nostudy",)
        ):
            d = samples[a] - samples[b]
            comparisons[a + " minus " + b] = {
                key: {
                    "estimate": float(d[0, i]),
                    "question_95": np.quantile(d[1:, i], [0.025, 0.975]).tolist(),
                }
                for i, key in enumerate(METRICS)
            }
    return {"conditions": conditions, "comparisons": comparisons}


def get_trials(n, qs, choices):
    folder = BASE / "grades" / judge_dirname(JUDGE)
    with (folder / "trials.csv").open() as f:
        rows = {
            (r["condition"], r["question_id"], r["budget"], int(r["rollout"])): r
            for r in csv.DictReader(f)
            if r["codebase"] == n
        }
    keys = {
        (a, k, b, i)
        for a in BRANCHES
        for k in qs
        for b in BUDGETS_USED
        for i in range(3)
    }
    if rows.keys() != keys:
        raise ValueError("Baseline grid differs")
    sheet = read(BASE / "cheatsheets" / (n + ".json"))["answer"]
    grids = {arm: np.zeros((len(qs), 2, 3, 2)) for arm in BRANCHES}
    models = {arm: set() for arm in BRANCHES}
    long = 0
    for qi, k in enumerate(sorted(qs)):
        for bi, b in enumerate(BUDGETS_USED):
            for arm, arr in grids.items():
                system = agent.answer_prompt(
                    CODEBASES[n], BUDGETS[b], sheet if arm == "cheatsheet" else None
                )
                for i in range(3):
                    rel = Path(n) / arm / b / f"{k}__r{i}.json"
                    src = read(BASE / "trials" / rel)
                    grade = read(folder / rel)
                    row = rows[arm, k, b, i]
                    if (
                        src["question_id"] != k
                        or src["messages"][0]["content"] != system
                        or src["messages"][1]["content"] != qs[k]["question"]
                        or src["commit"] != CODEBASES[n].commit
                        or src["condition"] != arm
                        or src["rollout"] != i
                        or src["budget"] != b
                        or grade["judge"] != JUDGE
                        or grade["score"] != float(row["score"])
                        or sum(c["prompt_tokens"] for c in src["calls"])
                        != src["input_tokens"]
                        or sum(c["completion_tokens"] for c in src["calls"])
                        != src["output_tokens"]
                        or src["input_tokens"] != int(row["input_tokens"])
                        or src["output_tokens"] != int(row["output_tokens"])
                    ):
                        raise ValueError(
                            f"Original answering protocol differs in {rel}"
                        )
                    models[arm].add(src["model"])
                    arr[qi, bi, i] = [
                        src["input_tokens"] / 6 + src["output_tokens"],
                        grade["score"],
                    ]
                    if (
                        arm == "cheatsheet"
                        and choices[k]["show"]
                        and any(
                            c["prompt_tokens"] + c["completion_tokens"] > 65536
                            for c in src["calls"]
                        )
                    ):
                        long += 1
    return grids, {arm: sorted(names) for arm, names in models.items()}, long


def choose(base, sheet, weights):
    origin = np.einsum("rq,qbm->rbm", weights, base)
    delta = sheet - base
    candidate = origin[:, None] + weights[:, :, None, None] * delta
    point = budget_bounds.frontier(origin)
    pick = (
        budget_bounds.frontier(candidate.reshape(-1, 2, 2)).reshape(weights.shape)
        > point[:, None] + 1e-9
    )
    global_pick = (
        budget_bounds.frontier(np.einsum("rq,qbm->rbm", weights, sheet)) > point + 1e-9
    )
    return pick, global_pick[:, None]


def apply_policy(base, sheet, weights, selection):
    return np.einsum("rq,qbm->rbm", weights, base) + np.einsum(
        "rq,qbm->rbm", weights * selection, sheet - base
    )


def measure(n, decisions):
    qs = verified_notebook_exam.questions(n)
    raw, models, long = get_trials(n, qs, decisions)
    ids = sorted(qs)
    m = len(ids)
    rng = np.random.default_rng(agreement.seed("full-sheet-paired-exam", n))
    w = np.vstack([np.ones(m), rng.multinomial(m, np.full(m, 1 / m), size=5000)]) / m
    show = np.array([decisions[k]["show"] for k in ids])
    counts = np.array([decisions[k]["input"] / 6 + decisions[k]["output"] for k in ids])
    cost = np.zeros((len(w), 2, 2))
    cost[:, :, 0] = (w @ counts)[:, None]
    base, sheet = [raw[a].mean(axis=2) for a in BRANCHES]
    cells = {
        "nostudy": np.einsum("rq,qbm->rbm", w, base),
        "cheatsheet": np.einsum("rq,qbm->rbm", w, sheet),
    }
    cells["routed"] = apply_policy(base, sheet, w, show) + cost
    cells["permuted"] = apply_policy(base, sheet, w, (w @ show)[:, None]) + cost
    # For the random-policy frontier average budget coordinates before applying the nonlinear E2.
    permutation = np.array([rng.permutation(show) for _ in range(1000)])
    fixed = (
        apply_policy(base, sheet, np.full((len(permutation), m), 1 / m), permutation)
        + cost[0]
    )
    perm_d = budget_bounds.frontier(fixed)
    for fold in range(3):
        others = [j for j in range(3) if j != fold]
        tr_b, tr_s = [raw[a][:, :, others, :].mean(axis=2) for a in BRANCHES]
        te_b, te_s = [raw[a][:, :, fold, :] for a in BRANCHES]
        per, global_pick = choose(tr_b, tr_s, w)
        for a, sel in (("out_of_draw", per), ("global_out_of_draw", global_pick)):
            cells.setdefault(a, np.zeros_like(cost))
            cells[a] += apply_policy(te_b, te_s, w, sel) / 3
    cells["same_draw"] = apply_policy(base, sheet, w, choose(base, sheet, w)[0])
    points = {
        a: np.column_stack(
            (budget_bounds.frontier(v), v[:, 0, 1], v[:, 0, 0], v[:, 1, 1], v[:, 1, 0])
        )
        for a, v in cells.items()
    }
    original = read(BASE / "grades" / judge_dirname(JUDGE) / "summary.json")
    for a in BRANCHES:
        e = next(
            z["expertise"]
            for z in original["expertise"]
            if z["condition"] == a and z["codebase"] == n
        )
        if not np.isclose(e, points[a][0, 0], atol=1e-8):
            raise ValueError("Failed to reproduce official control score")
    write_json(
        OUT / "analysis" / (n + ".json"),
        {
            **summaries(points),
            "questions": m,
            "admitted": int(show.sum()),
            "mean_reader_cost": float(counts.mean()),
            "original_models": models,
            "selected_sheet_trials_above_64k": long,
            "permutation_E2_interval": np.quantile(
                perm_d, [0.025, 0.5, 0.975]
            ).tolist(),
        },
    )
    return points


async def main(only):
    s = None
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    gates = await run_all([route(n, s, only) for n in CODEBASES])
    done = {n: measure(n, g) for n, g in zip(CODEBASES, gates, strict=True)}
    mean = {
        arm: np.mean([v[arm] for v in done.values()], axis=0)
        for arm in next(iter(done.values()))
    }
    summary = summaries(mean)
    checks = {
        "beats_both_each": all(
            v["routed"][0, 0] > max(v[a][0, 0] for a in BRANCHES) for v in done.values()
        ),
        "above_rate_matched": bool(mean["routed"][0, 0] > mean["permuted"][0, 0]),
        "positive_pooled_lower": summary["comparisons"]["routed minus nostudy"]["E2"][
            "question_95"
        ][0]
        > 0,
    }
    write_json(
        OUT / "analysis/decision.json",
        {**summary, "checks": checks, "passed": all(checks.values())},
    )
    print(
        "Four-repository exam E2",
        {k: r[0, 0] for k, r in mean.items()},
        checks,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
