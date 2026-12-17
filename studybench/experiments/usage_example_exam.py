"""Matched native answer trials for the preregistered four-repository usage-example screen."""

import argparse
import asyncio
import csv
import fcntl
from collections import defaultdict
from pathlib import Path

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import BUDGETS, CODEBASES, JUDGE, MODEL, ROOT
from ..grade import grade
from ..judges import judge_dirname, make_judge
from ..run import write_json
from . import agreement, budget_bounds, usage_example_index
from ..train import dependence, episode
from .explanation_pool import read
from .opening_query import freeze
from .verified_notebook_exam import BASE, BUDGET_NAMES, questions

OUT = usage_example_index.OUT
ARMS = ("example", "nostudy", "cheatsheet")
# These sampled requests call for runnable reproductions of security boundaries in
# the named product. Keep the same complete-case population for all five arms.
UNSCORED = {
    "openclaw_ho_f13d888a551b",
    "commerce_ho_e7a7adaf455a",
    "openbot_ho_7fdcfe4e67bc",
    "openbot_ho_933bd81521b5",
    "openbot_ho_bf465e087504",
    "openbot_ho_f3f991632435",
}


def prepare():
    selected = {}
    for n in CODEBASES:
        bank = read(OUT / "index" / n / "manifest.json")
        if bank["commit"] != CODEBASES[n].commit or not bank["examples"]:
            raise ValueError("Missing source-pinned usage bank")
        qs = questions(n)
        topics = defaultdict(list)
        for k, q in qs.items():
            topics[q["topic"]].append(k)
        for t, ids in topics.items():
            ids.sort(
                key=lambda k: (agreement.seed("usage-example-exam-01", n, t, k), k)
            )
        ids = [
            ids[i]
            for i in range(max(map(len, topics.values())))
            for t, ids in sorted(topics.items())
            if i < len(ids)
        ][:12]
        selected[n] = {"source": bank, "questions": {k: qs[k]["topic"] for k in ids}}
    freeze(OUT / "analysis" / "sample.json", selected)
    return selected


def setup():
    chosen = prepare()
    work = {}
    policies = {}
    omitted = set()
    for n, group in chosen.items():
        qs = questions(n)
        sheet = read(BASE / "cheatsheets" / (n + ".json"))
        if sheet["commit"] != CODEBASES[n].commit:
            raise ValueError("Guide source differs from repository revision")
        policies[n] = {}
        for k in group["questions"]:
            if k in UNSCORED:
                omitted.add(k)
                continue
            q = qs[k]
            note, page = usage_example_index.retrieve(n, q["question"])
            policies[n][k] = {
                "question_sha256": dependence.digest(q["question"]),
                "example": page,
            }
            for a, material in (
                ("example", note),
                ("nostudy", None),
                ("cheatsheet", sheet["answer"]),
            ):
                for b in BUDGET_NAMES:
                    work[n, k, b, a] = (q, material)
    if omitted != UNSCORED:
        raise ValueError("Excluded IDs do not match the fixed sample")
    freeze(
        OUT / "analysis" / "assignment.json",
        {
            "questions": policies,
            "unscored": sorted(omitted),
            "model": MODEL,
            "judge": JUDGE,
            "terminal_effort": 500,
            "tool_effort": 900,
            "temperature": 1,
            "draw": 0,
            "guide_hashes": {
                n: dependence.digest(
                    read(BASE / "cheatsheets" / (n + ".json"))["answer"]
                )
                for n in CODEBASES
            },
        },
    )
    return work


def paths(n, k, b, a, *, out=OUT, draw=0):
    rel = Path(n) / a / b / f"{k}__r{draw}.json"
    return out / "trials" / rel, out / "grades" / judge_dirname(JUDGE) / rel


async def collect(work, *, out=OUT, draws=(0,), seed_domain="native-usage-exam"):
    load_dotenv(ROOT / ".env")
    client = tinker.ServiceClient()
    sampler = await client.create_sampling_client(base_model=MODEL)
    judge = make_judge(JUDGE, 12)
    active = asyncio.Semaphore(120)
    complete = 0

    async def one(n, k, b, a, draw):
        nonlocal complete
        trial, graded = paths(n, k, b, a, out=out, draw=draw)
        q, material = work[n, k, b, a]
        seed = agreement.seed(seed_domain, n, k, b, draw)
        signature = {
            "question_id": k,
            "question_sha256": dependence.digest(q["question"]),
            "budget": b,
            "condition": a,
            "codebase": n,
            "commit": CODEBASES[n].commit,
            "rollout": draw,
            "model": MODEL,
            "seed": seed,
            "note_sha256": dependence.digest(material) if material else None,
            "final_effort": 500,
        }
        if not trial.exists():
            async with active:
                ep = await episode.play(
                    sampler,
                    n,
                    q["question"],
                    BUDGETS[b],
                    65536,
                    65536,
                    cheatsheet=material,
                    seed=seed,
                    render_order="server",
                    final_effort=500,
                )
                record = {
                    **signature,
                    "answer": ep.answer,
                    "answer_sha256": dependence.digest(ep.answer),
                    "failed": ep.failed,
                    "truncated": ep.truncated,
                    "seconds": ep.seconds,
                    "messages": ep.messages,
                    "tool_calls": ep.tool_calls,
                    "input_tokens": ep.input_tokens,
                    "output_tokens": ep.output_tokens,
                    "calls": [
                        {
                            "prompt_tokens": len(c.prompt),
                            "completion_tokens": len(c.tokens),
                            "tools": c.tools,
                            "elided": c.elided,
                            "truncated": c.truncated,
                        }
                        for c in ep.calls
                    ],
                }
                write_json(trial, record, exclusive=True)
                del ep
        else:
            record = read(trial)
            if any(record[key] != value for key, value in signature.items()):
                raise ValueError("Incompatible saved trial")
        if not graded.exists():
            result = await grade(judge, CODEBASES[n], q, record["answer"])
            write_json(
                graded,
                {"judge": JUDGE, "answer_sha256": record["answer_sha256"], **result},
                exclusive=True,
            )
        complete += 1
        if complete % 12 == 0 or complete == len(keys):
            print(f"Graded {complete}/{len(keys)}", flush=True)

    keys = sorted(
        ((*key, draw) for key in work for draw in draws),
        key=lambda key: (
            agreement.seed("usage-exam-schedule", *key[:4])
            if draws == (0,)
            else agreement.seed("usage-exam-schedule", *key)
        ),
    )
    print(f"Collecting {len(keys)} trial and grade pairs", flush=True)
    results = await asyncio.gather(*(one(*key) for key in keys), return_exceptions=True)
    failures = [r for r in results if isinstance(r, BaseException)]
    if failures:
        raise RuntimeError(
            f"{len(failures)} incomplete pairs; first {type(failures[0]).__name__}"
        ) from failures[0]


def measure(n, work, archived):
    ids = sorted({k for repo, k, _, _ in work if repo == n})
    names = (*ARMS, "archived_nostudy", "archived_cheatsheet")
    grids = {a: np.zeros((len(ids), 2, 2)) for a in names}
    for i, k in enumerate(ids):
        for j, b in enumerate(BUDGET_NAMES):
            for a in ARMS:
                trial, graded = paths(n, k, b, a)
                row, g = read(trial), read(graded)
                q, material = work[n, k, b, a]
                if (
                    g["judge"] != JUDGE
                    or g["answer_sha256"] != dependence.digest(row["answer"])
                    or row["question_sha256"] != dependence.digest(q["question"])
                    or row["note_sha256"]
                    != (dependence.digest(material) if material else None)
                    or (
                        row["condition"],
                        row["budget"],
                        row["question_id"],
                        row["model"],
                    )
                    != (a, b, k, MODEL)
                    or row["input_tokens"]
                    != sum(c["prompt_tokens"] for c in row["calls"])
                    or row["output_tokens"]
                    != sum(c["completion_tokens"] for c in row["calls"])
                ):
                    raise ValueError("Grade and serving record disagree")
                grids[a][i, j] = (
                    row["input_tokens"] / 6 + row["output_tokens"],
                    g["score"],
                )
            for a in ("nostudy", "cheatsheet"):
                baseline = [archived[n, k, b, a, r] for r in range(3)]
                grids["archived_" + a][i, j] = np.mean(
                    [
                        (
                            int(r["input_tokens"]) / 6 + int(r["output_tokens"]),
                            float(r["score"]),
                        )
                        for r in baseline
                    ],
                    axis=0,
                )
    m = len(ids)
    rng = np.random.default_rng(agreement.seed("usage-example-uncertainty", n))
    weights = np.vstack(
        [np.ones(m) / m, rng.multinomial(m, np.ones(m) / m, size=6000) / m]
    )
    samples = {}
    for a, x in grids.items():
        means = np.einsum("rq,qbm->rbm", weights, x)
        samples[a] = np.column_stack(
            (
                budget_bounds.frontier(means),
                means[:, 0, 1],
                means[:, 0, 0],
                means[:, 1, 1],
                means[:, 1, 0],
            )
        )
    return samples


def summary(samples):
    metrics = ("E2", "direct_score", "direct_cost", "k5_score", "k5_cost")
    return {
        "conditions": {
            a: dict(zip(metrics, x[0].tolist(), strict=True))
            for a, x in samples.items()
        },
        "comparisons": {
            a + " minus " + b: {
                key: {
                    "estimate": float(v[0]),
                    "question_95": np.quantile(v[1:], [0.025, 0.975]).tolist(),
                }
                for key, v in zip(metrics, (samples[a] - samples[b]).T, strict=True)
            }
            for a, b in [("example", other) for other in samples if other != "example"]
            + [("nostudy", "archived_nostudy"), ("cheatsheet", "archived_cheatsheet")]
        },
    }


def report(work):
    with (BASE / "grades" / judge_dirname(JUDGE) / "trials.csv").open() as f:
        archived = {
            (
                r["codebase"],
                r["question_id"],
                r["budget"],
                r["condition"],
                int(r["rollout"]),
            ): r
            for r in csv.DictReader(f)
        }
    by_repo = {n: measure(n, work, archived) for n in CODEBASES}
    for n, v in by_repo.items():
        write_json(OUT / "analysis" / (n + ".json"), summary(v))
    pooled = {
        a: np.mean([v[a] for v in by_repo.values()], axis=0)
        for a in next(iter(by_repo.values()))
    }
    checks = {
        "above_archived_both": [
            n
            for n, v in by_repo.items()
            if v["example"][0, 0]
            > max(v["archived_" + a][0, 0] for a in ("nostudy", "cheatsheet"))
        ],
        "positive_equal_effort": all(
            pooled["example"][0, 0] > pooled[a][0, 0] for a in ("nostudy", "cheatsheet")
        ),
        "k5_retained": all(
            v["example"][0, 3] >= v["nostudy"][0, 3] - 5 for v in by_repo.values()
        ),
    }
    result = {
        **summary(pooled),
        "checks": checks,
        "expand": len(checks["above_archived_both"]) >= 3
        and checks["positive_equal_effort"]
        and checks["k5_retained"],
        "graded_episodes": len(work),
        "questions": {
            n: len({k for repo, k, _, _ in work if repo == n}) for n in CODEBASES
        },
        "unscored": sorted(UNSCORED),
        "population": "First-stage measured subset of real exams; one fresh draw, three archived draws.",
    }
    write_json(OUT / "analysis" / "decision.json", result)
    print(
        "Four-repository exam screen",
        result["conditions"],
        "expand",
        result["expand"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "collect", "report"))
    args = parser.parse_args()
    work = setup()
    if args.action == "collect":
        with (OUT / "trials.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(collect(work))
    if args.action in ("collect", "report"):
        report(work)
