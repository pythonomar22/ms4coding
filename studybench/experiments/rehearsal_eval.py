"""Sample fresh unaided continuations on all study questions at frozen rehearsal checkpoints."""

import argparse
import asyncio
import gzip
import json
from collections import Counter

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import mutation
from ..run import write_json
from . import agreement, effort_data, effort_pool, note_rehearsal, rehearsal_train
from ..train import dependence, render
from .agreement_stats import strict_credit
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/rehearsal-retention-v1"
POLICIES = ("base", "without-e1", "without-e4", "with-e1", "with-e4")
METRICS = ("raw", "strict", "cost", "fully_verified", "empty", "truncated")
PAIRS = [(a, "base") for a in POLICIES[1:]] + [
    ("without-e4", "with-e4"),
    ("without-e1", "with-e1"),
    ("without-e4", "without-e1"),
    ("with-e4", "with-e1"),
]


def setup(name, policy):
    original, all_tasks, prompts, histories, witnesses = effort_pool.setup(name)
    src = rehearsal_train.read(note_rehearsal.OUT / "correct" / name / "config.json")
    eligible = sorted(src["tasks"])
    records, manifest = rehearsal_train.dataset(name)
    model = MODEL
    if policy != "base":
        arm, epoch = policy.split("-e")
        train_dir = rehearsal_train.root(name, arm)
        ck = rehearsal_train.read(train_dir / f"epoch-{epoch}.json")
        if (
            ck["bundle_sha256"] != manifest["bundle_sha256"]
            or not ck["sampler"]
            or ck["epoch"] != int(epoch)
            or ck["arm"] != arm
            or rehearsal_train.read(train_dir / "config.json")
            != {**manifest, "arm": arm}
        ):
            raise ValueError("Inconsistent training checkpoint")
        model = ck["sampler"]
    cfg = {
        "policy": policy,
        "model": model,
        "pool_sha256": src["pool_sha256"],
        "bundle_sha256": manifest["bundle_sha256"],
        "efforts": [500],
        "draws": effort_pool.DRAWS,
        "temperature": 1,
        "window": agreement.WINDOW,
        "cap": agreement.CAP,
        "tasks": {},
    }
    tasks = {k: all_tasks[k] for k in eligible}
    for k in eligible:
        views = {}
        for b in (0, 5):
            ref = original["tasks"][k]["views"][str(b)]
            draw = [
                agreement.seed("no-note-rehearsal-retention-v1", name, k, b, i)
                for i in range(effort_pool.DRAWS)
            ]
            if ref["prompt_sha256"]["500"] != src["tasks"][k]["views"][str(b)][
                "unguided_sha256"
            ] or set(draw) & set(ref["seeds"]):
                raise ValueError("Wrong unaided context or reused study seed")
            views[str(b)] = {
                "eligible": f"{b}|{k}" in records,
                "seeds": draw,
                "prompt_sha256": ref["prompt_sha256"]["500"],
                "prefix_input": ref["prefix_input"],
                "prefix_output": ref["prefix_output"],
            }
        cfg["tasks"][k] = {"multi": original["tasks"][k]["multi"], "views": views}
    return cfg, tasks, prompts, histories, witnesses


async def evaluate(name, policy):
    cfg, *_ = setup(name, policy)
    folder = OUT / policy / name
    freeze(folder / "config.json", cfg)
    load_dotenv(ROOT / ".env")
    service = tinker.ServiceClient()
    try:
        sampler = (
            await service.create_sampling_client(base_model=MODEL)
            if policy == "base"
            else await service.create_sampling_client(model_path=cfg["model"])
        )
        await effort_pool.collect(
            name, sampler, directory=OUT / policy, build=lambda n: setup(n, policy)
        )
    finally:
        mutation.Copies.remove_all()


def audit_model(name, policy):
    cfg, tasks, prompts, histories, witnesses = setup(name, policy)
    path = OUT / policy / name
    if cfg != rehearsal_train.read(path / "config.json"):
        raise ValueError("Evaluation protocol changed")
    keys = {
        (k, b, 500, i) for k in tasks for b in (0, 5) for i in range(effort_pool.DRAWS)
    }
    result = ledger(path / "scores.jsonl", ["task", "budget", "effort", "draw"], keys)
    if result.keys() != keys:
        raise ValueError("Incomplete retention evaluation")
    by_task = {}
    status = Counter()
    for (k, b, e, i), r in sorted(result.items()):
        ids, parser = prompts[k, b, e]
        with gzip.open(effort_pool.artifact(path, k, b, e, i), "rt") as stream:
            seq = json.load(stream)
        target = seq["tokens"]
        message = render.reply(parser, target)
        pi, po = histories[k, b]
        if (
            len(ids) != r["input_tokens"]
            or len(target) != r["output_tokens"]
            or seq["truncated"] != r["truncated"]
            or effort_pool.token_digest(target) != r["tokens_sha256"]
            or effort_pool.token_digest(ids)
            != cfg["tasks"][k]["views"][str(b)]["prompt_sha256"]
            or r["answer_sha256"] != dependence.digest(message["content"])
            or r["cost"] != (len(ids) + pi) / 6 + len(target) + po
            or r["seed"] != cfg["tasks"][k]["views"][str(b)]["seeds"][i]
            or r["empty"] != (not message["content"].strip())
            or r["tool_reply"] != bool(message.get("tool_calls"))
            or r["calibrated"] != (witnesses[k]["status"] == "calibrated")
        ):
            raise ValueError("Evaluation archive failed replay")
        status[r["audit"]["status"]] += 1
        by_task.setdefault((k, b), []).append(
            (
                r["passed"],
                strict_credit(r) or 0,
                r["cost"],
                effort_data.accepted(r, target),
                r["empty"],
                r["truncated"],
            )
        )
    means = {key: np.array(v, dtype=float).mean(axis=0) for key, v in by_task.items()}
    inv = {
        "episodes": len(result),
        "audit": dict(status),
        "fresh_input": sum(r["input_tokens"] for r in result.values()),
        "fresh_output": sum(r["output_tokens"] for r in result.values()),
        "grade_timeouts": sum(
            r.get("exit") == -9 for r in result.values()
        ),
    }
    return cfg, means, inv


def section(point, boot):
    return {
        "conditions": {
            a: dict(zip(METRICS, v.tolist(), strict=True)) for a, v in point.items()
        },
        "contrasts": {
            a + " minus " + b: {
                m: {"delta": float(delta), "task_95": ci}
                for m, delta, ci in zip(
                    METRICS,
                    point[a] - point[b],
                    np.quantile(boot[a] - boot[b], [0.025, 0.975], axis=0).T.tolist(),
                    strict=True,
                )
            }
            for a, b in PAIRS
        },
    }


def report():
    full_point, full_boot, by_repo = {}, {}, {}
    for name in agreement.REPOS:
        grids, inv = {}, {}
        for p in POLICIES:
            cfg, grids[p], inv[p] = audit_model(name, p)
        rep = {"inventory": inv, "views": {}}
        for b in (0, 5):
            ordered = sorted(cfg["tasks"])
            masks = {
                tag: [
                    k
                    for k in ordered
                    if cfg["tasks"][k]["views"][str(b)]["eligible"] == include
                ]
                for tag, include in [("trained_view", True), ("no_trained_view", False)]
            }
            slices = {}
            for sl, ids in {"all": ordered, **masks}.items():
                if not ids:
                    continue
                draws = np.random.default_rng(
                    agreement.seed("retention-interval", name, sl)
                ).integers(len(ids), size=(6000, len(ids)))
                arr = {p: np.array([v[k, b] for k in ids]) for p, v in grids.items()}
                pt = {p: a.mean(axis=0) for p, a in arr.items()}
                bs = {p: a[draws].mean(axis=1) for p, a in arr.items()}
                slices[sl] = {"tasks": len(ids), **section(pt, bs)}
                if sl == "all":
                    full_point[name, b], full_boot[name, b] = pt, bs
            rep["views"][str(b)] = slices
        by_repo[name] = rep
        write_json(OUT / name / "summary.json", rep)
    pooled = {}
    for b in (0, 5):
        pt = {
            p: np.mean([full_point[n, b][p] for n in agreement.REPOS], axis=0)
            for p in POLICIES
        }
        bs = {
            p: np.mean([full_boot[n, b][p] for n in agreement.REPOS], axis=0)
            for p in POLICIES
        }
        pooled[str(b)] = section(pt, bs)
    checks = {}
    for name, rep in by_repo.items():
        direct = rep["views"]["0"]["all"]
        d = direct["contrasts"]["without-e4 minus base"]["strict"]["delta"]
        k5 = rep["views"]["5"]["all"]["contrasts"]["without-e4 minus base"]["strict"][
            "delta"
        ]
        cost = (
            direct["conditions"]["without-e4"]["cost"]
            / direct["conditions"]["base"]["cost"]
        )
        checks[name] = {
            "direct_strict_delta": d,
            "k5_strict_delta": k5,
            "direct_cost_ratio": cost,
            "qualifies": d >= 0.1 and k5 >= -0.05 and cost <= 1.25,
        }
    strict = pooled["0"]["contrasts"]["without-e4 minus base"]["strict"]
    advance = (
        all(r["qualifies"] for r in checks.values())
        and strict["delta"] >= 0.15
        and strict["task_95"][0] > 0
    )
    result = {
        "equal_repository": pooled,
        "repositories": checks,
        "advance": bool(advance),
    }
    write_json(OUT / "analysis" / "decision.json", result)
    print(checks, strict, "advance", advance, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="mode", required=True)
    q = cmds.add_parser("collect")
    q.add_argument("name", choices=agreement.REPOS)
    q.add_argument("policy", choices=POLICIES)
    cmds.add_parser("report")
    a = p.parse_args()
    if a.mode == "report":
        report()
    else:
        asyncio.run(evaluate(a.name, a.policy))
