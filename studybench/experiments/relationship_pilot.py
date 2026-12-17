"""Bounded two-repository trial of source relationship study followed by outcome RL."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import random
import time
from statistics import fmean

import numpy as np
import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from ..expertise import expertise
from ..run import write_json
from ..train import episode, render
from .agreement import append, seed
from .opening_query import freeze
from .relationship_cases import dataset, wire
from .worked import END, HEADER

OUT = ROOT / "runs/train/relationship-outcome-pilot"
CAP, EFFORT, LR = 6144, 500, 0.0001
ARMS = ("base", "sheet", "outcome", "relations")
BUDGETS = (0, 5)
DRAWS = 2
LIMIT = asyncio.Semaphore(72)
RELATIONS = {
    "commerce": [
        (
            "Why can a zero tethering allowance and a missing allowance appear differently?",
            "Tethering maps to hotspot_gb. Numeric zero is displayed as None for that key. A missing value renders as an em dash.",
        ),
        (
            "What decides whether a cart line is monthly before and after the catalog loads?",
            "An absent product uses the -PLAN- or -NET- ID pattern. For a known product its price_unit wins, defaulting to one_time.",
        ),
        (
            "What causes an existing plan charge to be subtracted from the projected bill?",
            "A staged ID containing -PLAN- plus a known current plan price. The projection subtracts the current price, then adds staged monthly charges.",
        ),
        (
            "Where are plan comparison cell wording and order projection computed?",
            "The comparison backend examples/telecom/api/plan_matrix.py normalizes and formats dimensions. The storefront's lib/format.ts computes billAfterOrder.",
        ),
    ],
    "openbot": [
        (
            "How does the routine list choose between a schedule in words and a raw expression?",
            "The server formats recognized cron shapes with describeCron, returning the original expression for unsupported shapes. The list displays that schedule string.",
        ),
        (
            "How do two Sunday spellings affect the schedule title?",
            "The scheduler description treats weekday 7 as Sunday like 0 and deduplicates the same weekday before forming names.",
        ),
        (
            "How does the routines page distinguish no prior run from one currently under way?",
            "A missing lastRun displays Never run yet. A present record with null status displays Running…",
        ),
        (
            "Where are the schedule title and the last run chip decided?",
            "server/src/routines/schedule.ts supplies describeCron via the server store. app/src/components/routines/routines-list.tsx renders the schedule and maps the last-run status to its chip text.",
        ),
    ],
}


def setup(name):
    cases = dataset(name)
    sheet = (ROOT / "runs/direct-k5/cheatsheets" / (name + ".md")).read_text()
    root = OUT / name
    root.mkdir(parents=True, exist_ok=True)
    freeze(
        root / "config.json",
        json.loads(
            json.dumps(
                {
                    "model": MODEL,
                    "cases": cases,
                    "relationships": RELATIONS[name],
                    "rank": 16,
                    "learning_rate": LR,
                    "evaluation_draws": DRAWS,
                    "tool_budgets": BUDGETS,
                    "cap": CAP,
                    "final_effort": EFFORT,
                    "promote": "relations E2 exceeds base, sheet and outcome on both repositories",
                    "sheet_source": "runs/direct-k5/cheatsheets",
                    "data_seed": 70417,
                }
            )
        ),
    )
    return cases, sheet, root


def question(q, evaluation):
    fmt = (
        "an array containing the two results"
        if evaluation
        else "the single requested JSON value"
    )
    return q + "\nReturn only " + fmt + ", as valid JSON."


def score(answer, gold):
    candidate = answer.strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = "\n".join(candidate.splitlines()[1:-1])
    try:
        value = json.loads(candidate)
    except ValueError:
        return 0.0

    def same(a, b):
        if isinstance(a, bool) != isinstance(b, bool):
            return False
        return a == b

    if isinstance(gold, list):
        if not isinstance(value, list) or len(value) != len(gold):
            return 0.0
        return fmean(same(a, b) for a, b in zip(value, gold, strict=True))
    return float(same(value, gold))


async def play(sampler, name, q, b, sheet, sd):
    async with LIMIT:
        ep = await episode.play(
            sampler,
            name,
            q,
            b,
            CAP,
            65536,
            cheatsheet=sheet,
            seed=sd,
            final_effort=EFFORT,
        )
    if ep.failed or not ep.calls:
        raise RuntimeError(f"Incomplete episode on {name}: {ep.failed}")
    return ep


async def evaluate(sampler, name, arm, cases, sheet, root):
    path = root / (arm + "-eval.jsonl")
    done = {(r["i"], r["budget"], r["draw"]) for r in readrows(path)}

    async def one(i, b, d):
        q, g = cases["exam"][i]
        ep = await play(
            sampler,
            name,
            question(q, True),
            b,
            None if arm in ("base", "weights-only") else sheet,
            seed("relations-eval", name, i, b, d),
        )
        append(
            path,
            {
                "i": i,
                "budget": b,
                "draw": d,
                "score": score(ep.answer, g),
                "answer": ep.answer,
                "cost": ep.cost,
                "tools": ep.tool_calls,
                "cut": ep.truncated,
                "empty": not ep.answer.strip(),
            },
        )

    await asyncio.gather(
        *(
            one(i, b, d)
            for i in range(len(cases["exam"]))
            for b in BUDGETS
            for d in range(DRAWS)
            if (i, b, d) not in done
        )
    )
    print(name, arm, "evaluation complete", flush=True)


def readrows(path):
    return (
        [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    )


def supervised(name, q, answer):
    prompt = render.conversation(episode.opening(name, q, 0), effort=EFFORT)[0] + HEADER
    target = render.TOKENIZER.encode_ordinary(answer) + END
    ids = prompt + target
    return types.Datum(
        model_input=types.ModelInput.from_ints(ids[:-1]),
        loss_fn_inputs={
            "target_tokens": ids[1:],
            "weights": [0.0] * (len(prompt) - 1) + [1.0] * len(target),
        },
    )


async def warmup(trainer, name, cases):
    examples = [(question(q, False), wire(g)) for q, g in cases["warm"]] + RELATIONS[
        name
    ]
    random.Random(70417).shuffle(examples)
    for i in (0, 8):
        datums = [supervised(name, q, a) for q, a in examples[i : i + 8]]
        await trainer.forward_backward(datums, "cross_entropy")
        await trainer.optim_step(types.AdamParams(learning_rate=LR))
    print(name, "source relationship updates complete", flush=True)


def reward(credit, cost):
    # A shorter failed answer never earns a positive reward. Cap the cost discount at 12%.
    return credit * (1 - 0.12 * min(cost / 12000, 1))


async def outcome_update(
    trainer, sampler, name, arm, cases, sheet, root, step, indices
):
    async def group(i, b):
        q, g = cases["practice"][i]
        eps = await asyncio.gather(
            *(
                play(
                    sampler,
                    name,
                    question(q, False),
                    b,
                    sheet,
                    seed("relations-rl", name, step, i, b, d),
                )
                for d in range(4)
            )
        )
        credits = [score(e.answer, g) for e in eps]
        rewards = [reward(cr, e.cost) for cr, e in zip(credits, eps, strict=True)]
        avg = fmean(rewards)
        sd = math.sqrt(fmean((x - avg) ** 2 for x in rewards))
        # Floor scale so a negligible cost saving cannot dominate a correctness contrast.
        datums = []
        for ep, r in zip(eps, rewards, strict=True):
            if sd < 1e-10:
                continue
            # Equal total weight per rollout, independent of how much thinking it generated.
            adv = (r - avg) / max(sd, 0.15) * 128 / ep.output_tokens
            for call in ep.calls:
                ids = call.prompt + call.tokens
                n = len(call.prompt) - 1
                datums.append(
                    types.Datum(
                        model_input=types.ModelInput.from_ints(ids[:-1]),
                        loss_fn_inputs={
                            "target_tokens": ids[1:],
                            "logprobs": [0.0] * n + call.logprobs,
                            "advantages": [0.0] * n + [adv] * len(call.tokens),
                        },
                    )
                )
        append(
            root / (arm + "-train.jsonl"),
            {
                "step": step,
                "i": i,
                "budget": b,
                "credits": credits,
                "costs": [e.cost for e in eps],
                "cuts": [e.truncated for e in eps],
                "reward_sd": sd,
                "trained_calls": len(datums),
            },
        )
        return datums

    grouped = await asyncio.gather(*(group(i, b) for i, b in indices))
    datums = [d for group in grouped for d in group]
    if datums:
        await trainer.forward_backward(datums, "importance_sampling")
        await trainer.optim_step(types.AdamParams(learning_rate=LR))
    print(name, arm, "RL step", step, "active calls", len(datums), flush=True)


async def run(name, arm):
    load_dotenv(ROOT / ".env")
    cases, sheet, root = setup(name)
    with tinker.ServiceClient() as service:
        if arm == "controls":
            sampler = await service.create_sampling_client(base_model=MODEL)
            return await asyncio.gather(
                *(
                    evaluate(sampler, name, a, cases, sheet, root)
                    for a in ("base", "sheet")
                )
            )
        checkpoint = root / (arm + "-checkpoint.json")
        if checkpoint.exists():
            sampler = await service.create_sampling_client(
                model_path=json.loads(checkpoint.read_text())["path"]
            )
        else:
            # A partial training ledger cannot be resumed against fresh optimizer weights.
            partial = root / (arm + "-train.jsonl")
            if partial.exists():
                partial.rename(root / f"{arm}-interrupted-{time.time_ns()}.jsonl")
            trainer = await service.create_lora_training_client(
                base_model=MODEL, rank=16, seed=70417
            )
            print(name, arm, "training slot ready", flush=True)
            if arm == "relations":
                await warmup(trainer, name, cases)
            # Same four optimizer opportunities. The control spends both warm-up opportunities on extra outcome RL.
            schedule = [
                [(2, 0), (6, 5), (3, 5), (7, 0)],
                [(0, 5), (4, 0), (1, 0), (5, 5)],
                [(0, 0), (4, 5), (1, 5), (5, 0)],
                [(2, 5), (6, 0), (3, 0), (7, 5)],
            ]
            for step, indices in enumerate(schedule):
                if arm == "relations" and step < 2:
                    continue
                sampler = await trainer.save_weights_and_get_sampling_client()
                await outcome_update(
                    trainer, sampler, name, arm, cases, sheet, root, step, indices
                )
            ck = await trainer.save_weights_for_sampler(
                name="relation-pilot-" + name + "-" + arm
            )
            freeze(checkpoint, {"path": ck.path})
            sampler = await service.create_sampling_client(model_path=ck.path)
        await evaluate(sampler, name, arm, cases, sheet, root)


# Four pre-existing, independently authored explanation questions, one per definition.
TRANSFER = {
    "commerce": (
        "2a8c81cc214b310c37b7",
        "19126396efd27567519c",
        "6357a091942a4c9c07a7",
        "1c83ab2f871c8943e090",
    ),
    "openbot": (
        "197fd37a55c1fe19acf5",
        "142e373204604031f7b2",
        "7c9c53b5ebbf3dd151ad",
        "35c589277e290670dbc3",
    ),
}


async def transfer(name, arm):
    from .. import grade
    from ..config import CODEBASES
    from .explanation_pool import Judge

    load_dotenv(ROOT / ".env")
    cases, sheet, root = setup(name)
    with tinker.ServiceClient() as service:
        base = await service.create_sampling_client(base_model=MODEL)
        sampler = base
        if arm in ("outcome", "relations", "swapped", "weights-only"):
            src = (
                root
                if arm != "swapped"
                else OUT / ("openbot" if name == "commerce" else "commerce")
            )
            key = "relations" if arm in ("swapped", "weights-only") else arm
            ck = json.loads((src / (key + "-checkpoint.json")).read_text())["path"]
            sampler = await service.create_sampling_client(model_path=ck)
        if arm in ("swapped", "weights-only"):
            return await evaluate(sampler, name, arm, cases, sheet, root)
        questions = json.loads(
            (
                ROOT / "runs/train/explanatory-transfer-v1" / name / "questions.json"
            ).read_text()
        )
        dest = root / (arm + "-transfer.jsonl")
        done = {(r["id"], r["budget"]) for r in readrows(dest)}

        async def one(k, b):
            q = questions[k]
            ep = await play(
                sampler,
                name,
                q["question"],
                b,
                None if arm in ("base", "weights-only") else sheet,
                seed("relations-transfer", name, k, b),
            )
            graded = await grade.grade(Judge(base), CODEBASES[name], q, ep.answer)
            append(
                dest,
                {
                    "id": k,
                    "budget": b,
                    "cost": ep.cost,
                    "cut": ep.truncated,
                    "score": graded["score"],
                    "empty": not ep.answer.strip(),
                    "answer": ep.answer,
                    "claims": graded["claims"],
                },
            )

        await asyncio.gather(
            *(one(k, b) for k in TRANSFER[name] for b in BUDGETS if (k, b) not in done)
        )
        print(name, arm, "prose transfer finished", flush=True)


def paired_intervals(grids, phase, name):
    """Question bootstrap at fixed seed, source families, sampled answers and checkpoints."""
    ids = sorted({k[0] for k in grids["base"]})
    picks = np.random.default_rng(seed("relations-intervals", name, phase)).integers(
        0, len(ids), (4000, len(ids))
    )
    estimates = {}
    for arm, grid in grids.items():
        scale = 100 if phase == "eval" else 1
        array = np.array(
            [
                [
                    [
                        fmean(
                            grid[i, b, d][k]
                            for d in range(DRAWS if phase == "eval" else 1)
                        )
                        for k in ("cost", "score")
                    ]
                    for b in BUDGETS
                ]
                for i in ids
            ]
        )
        means = array[picks].mean(axis=1)
        estimates[arm] = np.array(
            [expertise([(cost, scale * sc) for cost, sc in row]) for row in means]
        )
    return {
        a: np.percentile(estimates["relations"] - estimates[a], [2.5, 97.5]).tolist()
        for a in estimates
        if a != "relations"
    }


def results():
    report = {}
    for name in ("commerce", "openbot"):
        cases, sheet, root = setup(name)
        table = {
            "checkpoints": {
                arm: json.loads((root / (arm + "-checkpoint.json")).read_text())["path"]
                for arm in ("relations", "outcome")
            },
            "sheet_sha256": hashlib.sha256(sheet.encode()).hexdigest(),
        }
        for phase in ("eval", "transfer"):
            systems = ARMS + ("swapped", "weights-only") if phase == "eval" else ARMS
            keys = (
                {
                    (i, b, d)
                    for i in range(len(cases["exam"]))
                    for b in BUDGETS
                    for d in range(DRAWS)
                }
                if phase == "eval"
                else {(k, b, 0) for k in TRANSFER[name] for b in BUDGETS}
            )
            entries = {}
            grids = {}
            for arm in systems:
                rows = readrows(root / (arm + "-" + phase + ".jsonl"))
                indexed = {
                    (r.get("i", r.get("id")), r["budget"], r.get("draw", 0)): r
                    for r in rows
                }
                if keys != indexed.keys() or len(keys) != len(rows):
                    raise ValueError(f"Incomplete {name} {arm} {phase} assessment")
                if phase == "eval" and any(
                    r["score"] != score(r["answer"], cases["exam"][r["i"]][1])
                    for r in rows
                ):
                    raise ValueError("Stored score differs from source oracle")
                grids[arm] = indexed
                cells = {}
                for b in BUDGETS:
                    rs = [r for r in rows if r["budget"] == b]
                    cells[b] = {
                        "credit": fmean(r["score"] for r in rs)
                        * (100 if phase == "eval" else 1),
                        "cost": fmean(r["cost"] for r in rs),
                        "cuts": sum(r["cut"] for r in rs),
                        "empty": sum(r["empty"] for r in rs),
                    }
                entries[arm] = {
                    "cells": cells,
                    "E2": expertise([(c["cost"], c["credit"]) for c in cells.values()]),
                }
            table[phase] = entries
            table[phase + "_relations_delta_interval"] = paired_intervals(
                grids, phase, name
            )
        counts = {}
        for arm in ("relations", "outcome"):
            groups = readrows(root / (arm + "-train.jsonl"))
            expected = 8 if arm == "relations" else 16
            if (
                len(groups) != expected
                or len({(r["step"], r["i"], r["budget"]) for r in groups}) != expected
            ):
                raise ValueError("Incomplete or duplicate training groups")
            counts[arm] = {
                "groups": len(groups),
                "mixed_correctness": sum(len(set(r["credits"])) > 1 for r in groups),
                "active_updates": len(
                    {r["step"] for r in groups if r["trained_calls"]}
                ),
            }
        table["training"] = counts
        report[name] = table
    write_json(OUT / "analysis" / "decision.json", report)
    for name, table in report.items():
        print(
            name,
            {
                phase: {a: round(t["E2"], 2) for a, t in table[phase].items()}
                for phase in ("eval", "transfer")
            },
            table["training"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm",
        choices=[
            "controls",
            "relations",
            "outcome",
            "report",
            "transfer",
            "swapped",
            "weights-only",
        ],
    )
    parser.add_argument("name", nargs="?", choices=["commerce", "openbot"])
    parser.add_argument("--system", choices=ARMS)
    args = parser.parse_args()
    if args.arm != "report" and args.name is None:
        parser.error("A repository is required for this operation")
    if args.arm == "transfer" and args.system is None:
        parser.error("Select a --system for the transfer check")
    if args.arm == "report":
        results()
    elif args.arm in ("transfer", "swapped", "weights-only"):
        asyncio.run(
            transfer(args.name, args.system if args.arm == "transfer" else args.arm)
        )
    else:
        folder = OUT / args.name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / (args.arm + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(run(args.name, args.arm))
