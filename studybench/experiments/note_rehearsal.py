"""Measure verified whole-turn target supply with correct and reassigned study notes."""

import argparse
import asyncio
import gzip
import hashlib
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..agent import _view
from ..config import MODEL, ROOT
from ..practice import mutation
from . import agreement, effort_data, effort_pool, practice_memory, worked_pool
from ..train import dependence, episode, render
from .agreement_stats import strict_credit
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/note-guided-rehearsal-v1"
ARMS = ("correct", "shuffled")


def setup(name, arm):
    if arm not in ARMS:
        raise ValueError("Unknown guidance condition")
    study = practice_memory.OUT / name
    bank = json.loads((study / "sources.json").read_text())
    manifest = json.loads((study / "config.json").read_text())
    if (
        dependence.digest(json.dumps(bank, sort_keys=True))
        != manifest["source_bank_sha256"]
    ):
        raise ValueError("The original note bank changed")
    cards = ledger(study / "cards.jsonl", ["task"], {(k,) for k in bank})
    if len(cards) != len(bank) or any(
        r["program_sha256"] != bank[k]["program_sha256"] for (k,), r in cards.items()
    ):
        raise ValueError("Missing note or different verified program")
    order = sorted(
        bank, key=lambda k: (agreement.seed("rehearsal-note-shuffle-v1", name, k), k)
    )
    _, source, pool = effort_pool.sources(name)
    old = json.loads((effort_pool.OUT / name / "config.json").read_text())
    if old["model"] != MODEL or old["pool_sha256"] != source["pool_sha256"]:
        raise ValueError("Archived control model or training questions changed")
    tasks, records, prompts, histories = {}, {}, {}, {}
    for j, k in enumerate(order):
        t = tasks[k] = pool[k]
        note_id = k if arm == "correct" else order[(j + 1) % len(order)]
        note = cards[(note_id,)]["card"]
        if arm == "shuffled" and note == cards[(k,)]["card"]:
            raise ValueError("Control note is identical to the correct note")
        ep = agreement.load_trace(
            agreement.trace_path(worked_pool.source_dir(name, source["tasks"][k]), t, 0)
        )
        last = ep.calls[-1]
        if last.tools or ep.tool_calls != 5 or ep.failed:
            raise ValueError("Study history is missing its ordinary terminal state")
        ref = old["tasks"][k]
        by_budget = {}
        for b, context in (
            (0, episode.opening(name, t.question, 0)),
            (5, _view(ep.messages[:-1], last.elided)),
        ):
            prior = ref["views"][str(b)]
            plain = render.conversation(context, None, 500)[0]
            if (
                context[:2] != episode.opening(name, t.question, b)
                or effort_pool.token_digest(plain) != prior["prompt_sha256"]["500"]
            ):
                raise ValueError("The note-free context differs from the archived one")
            guided = [
                episode.opening(name, t.question, b, cheatsheet=note)[0],
                *context[1:],
            ]
            ids, parser = render.conversation(guided, None, 500)
            if ids == plain or len(ids) >= agreement.WINDOW:
                raise ValueError("Unusable guided prompt")
            prompts[k, b, 500] = (ids, parser)
            by_budget[str(b)] = {
                "unguided_sha256": prior["prompt_sha256"]["500"],
                "prompt_sha256": effort_pool.token_digest(ids),
                "seeds": prior["seeds"],
                "prefix_input": prior["prefix_input"],
                "prefix_output": prior["prefix_output"],
            }
            histories[k, b] = prior["prefix_input"], prior["prefix_output"]
        records[k] = {
            "note_task": note_id,
            "note_sha256": dependence.digest(note),
            "multi": ref["multi"],
            "views": by_budget,
        }
    cfg = {
        "model": MODEL,
        "pool_sha256": old["pool_sha256"],
        "arm": arm,
        "tasks": records,
        "efforts": [500],
        "temperature": 1,
        "draws": effort_pool.DRAWS,
        "cap": agreement.CAP,
        "window": agreement.WINDOW,
    }
    witnesses = effort_pool.source_witnesses(
        name, {k: source["tasks"][k] for k in tasks}
    )
    return cfg, tasks, prompts, histories, witnesses


def inventory(name):
    _, _, unguided, _, _ = effort_pool.setup(name)
    root = OUT / name
    root.mkdir(exist_ok=True, parents=True)
    rows = {}
    chosen = {}
    excluded = []
    for arm in (*ARMS, "none"):
        guided = arm != "none"
        cfg, tasks, prompts, histories, witnesses = setup(
            name, arm if guided else "correct"
        )
        folder = (OUT / arm if guided else effort_pool.OUT) / name
        if guided and cfg != json.loads((folder / "config.json").read_text()):
            raise ValueError("Guided manifest changed")
        keys = {
            (k, b, 500, i)
            for k in tasks
            for b in (0, 5)
            for i in range(effort_pool.DRAWS)
        }
        if guided:
            records = ledger(
                folder / "scores.jsonl", ["task", "budget", "effort", "draw"], keys
            )
        else:
            previous = [
                json.loads(line)
                for line in (folder / "scores.jsonl").read_text().splitlines()
            ]
            matched = [r for r in previous if r["task"] in tasks and r["effort"] == 500]
            records = {(r["task"], r["budget"], 500, r["draw"]): r for r in matched}
            if len(matched) != len(records):
                raise ValueError("Duplicate archived controls")
        if records.keys() != keys:
            raise ValueError("Incomplete final-call grid")
        for (k, b, e, i), r in sorted(records.items()):
            ids, parser = (prompts if guided else unguided)[k, b, e]
            with gzip.open(effort_pool.artifact(folder, k, b, e, i), "rt") as f:
                obj = json.load(f)
            target = obj["tokens"]
            reply = render.reply(parser, target)
            pi, po = histories[k, b]
            if (
                r["input_tokens"] != len(ids)
                or r["output_tokens"] != len(target)
                or r["tokens_sha256"] != effort_pool.token_digest(target)
                or r["answer_sha256"] != dependence.digest(reply["content"])
                or r["cost"] != (pi + len(ids)) / 6 + po + len(target)
                or r["seed"] != cfg["tasks"][k]["views"][str(b)]["seeds"][i]
                or r["truncated"] != obj["truncated"]
                or r["tool_reply"] != bool(reply.get("tool_calls"))
                or r["empty"] != (not reply["content"].strip())
                or r["calibrated"] != (witnesses[k]["status"] == "calibrated")
            ):
                raise ValueError(
                    "Replayed response differs from its registered evaluation"
                )
            eligible = effort_data.accepted(r, target)
            if arm == "correct" and eligible:
                plain = unguided[k, b, e][0]
                if len(plain) + len(target) > agreement.WINDOW:
                    excluded.append([k, b, i])
                elif (k, b) not in chosen or len(target) < len(chosen[k, b]["target"]):
                    chosen[k, b] = {
                        "task": k,
                        "budget": b,
                        "draw": i,
                        "student": plain,
                        "teacher": ids,
                        "target": target,
                        "student_sha256": effort_pool.token_digest(plain),
                        "teacher_sha256": effort_pool.token_digest(ids),
                        "target_sha256": r["tokens_sha256"],
                        "note_sha256": cfg["tasks"][k]["note_sha256"],
                    }
            rows[arm, k, b, i] = (
                r["passed"],
                strict_credit(r) or 0,
                r["cost"],
                eligible,
                r["empty"],
                r["truncated"],
            )
    metrics = (
        "passed",
        "strict",
        "cost",
        "eligible_fraction",
        "empty_fraction",
        "capped_fraction",
    )
    by_budget = {}
    for b in (0, 5):
        arrays = {
            arm: np.array(
                [
                    [rows[arm, k, b, i] for i in range(effort_pool.DRAWS)]
                    for k in sorted(tasks)
                ]
            ).mean(axis=1)
            for arm in (*ARMS, "none")
        }
        means = {
            arm: dict(zip(metrics, a.mean(axis=0).tolist(), strict=True))
            for arm, a in arrays.items()
        }
        rng = np.random.default_rng(818)
        boot = rng.integers(len(tasks), size=(5000, len(tasks)))
        contrasts = {}
        for ref in ("shuffled", "none"):
            delta = arrays["correct"] - arrays[ref]
            intervals = np.quantile(
                delta[boot].mean(axis=1), [0.025, 0.975], axis=0
            ).T.tolist()
            contrasts["correct minus " + ref] = {
                m: {"delta": float(x), "task_95": bounds}
                for m, x, bounds in zip(
                    metrics, delta.mean(axis=0), intervals, strict=True
                )
            }
        by_budget[str(b)] = {"means": means, "paired": contrasts}
    direct = by_budget["0"]["means"]
    counts = {str(b): sum(key[1] == b for key in chosen) for b in (0, 5)}
    gate = (
        counts["0"] >= 8
        and counts["5"] >= 4
        and direct["correct"]["strict"] - direct["none"]["strict"] >= 0.15
        and direct["correct"]["strict"] - direct["shuffled"]["strict"] >= 0.10
        and direct["correct"]["cost"] <= 1.25 * direct["none"]["cost"]
    )
    payload = json.dumps(
        {f"{b}|{k}": obj for (k, b), obj in sorted(chosen.items())},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    tmp = root / "targets.tmp"
    tmp.write_bytes(gzip.compress(payload, compresslevel=3, mtime=0))
    tmp.replace(root / "targets.json.gz")
    result = {
        "tasks": len(tasks),
        "calibrated": sum(w["status"] == "calibrated" for w in witnesses.values()),
        "episodes": len(rows),
        "eligible_views": counts,
        "outside_student_window": excluded,
        "bundle_sha256": hashlib.sha256(payload).hexdigest(),
        "by_budget": by_budget,
        "advance": bool(gate),
    }
    freeze(root / "summary.json", result)
    print(
        name,
        counts,
        "correct direct strict",
        direct["correct"]["strict"],
        "advance",
        gate,
        flush=True,
    )
    return result


async def main(mode):
    for n in agreement.REPOS:
        for a in ARMS:
            cfg, *_ = setup(n, a)
            freeze(OUT / a / n / "config.json", cfg)
    if mode == "manifest":
        return
    if mode == "collect":
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        try:
            jobs = [
                effort_pool.collect(
                    n,
                    sampler,
                    directory=OUT / a,
                    build=lambda repo, arm=a: setup(repo, arm),
                )
                for n in agreement.REPOS
                for a in ARMS
            ]
            results = await asyncio.gather(*jobs, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            mutation.Copies.remove_all()
    decisions = {n: inventory(n)["advance"] for n in agreement.REPOS}
    freeze(
        OUT / "analysis" / "decision.json",
        {"repositories": decisions, "advance": all(decisions.values())},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("manifest", "collect", "report"))
    asyncio.run(main(parser.parse_args().mode))
