"""Matched supervised fine-tuning of verified or unfiltered Inkling worked answers."""

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from ..practice.corpus import CORPORA
from ..run import write_json
from ..train import data, dependence, episode, render
from .agreement import REPOS, WINDOW, append, load_trace, seed, trace_path
from .worked_pool import DRAWS, POOL, source_dir

ARMS = ("verified", "unfiltered")
HEADER = [render.TOKENIZER.encode_special("message_model"), render.ANSWER]
END = [render.TOKENIZER.encode_special("end_message"), *render.STOP]
LR, RANK, BATCH = 5e-5, 32, 4


@dataclass
class Pair:
    contexts: list[list[int]]
    texts: dict[str, list[int]]
    record: dict


def make_pair(task, rows, root):
    usable = {}
    traces = {}
    for row in rows:
        i = row["sample"]
        ep = load_trace(trace_path(root, task, i))
        if ep.failed or not ep.calls or row["answer_hash"] != dependence.digest(ep.answer):
            raise ValueError("Trace does not match the graded answer")
        traces[i] = ep
        if not ep.truncated and ep.answer.strip():
            tokens = render.TOKENIZER.encode_ordinary(ep.answer)
            if render.TOKENIZER.decode(tokens) != ep.answer:
                raise ValueError("Written answer tokenization did not round trip")
            usable[i] = (row, tokens)
    winners = [
        i
        for i, (r, _) in usable.items()
        if r["passed"] == 1 and r["audit"]["status"] == "tracked" and not r["audit"]["flags"]
    ]
    if not winners:
        return None
    verified = min(winners, key=lambda i: (len(usable[i][1]), i))
    control = min(usable, key=lambda i: seed("worked-control-v1", task.codebase, task.id, i))
    selected = dict(zip(ARMS, (verified, control), strict=True))
    direct = render.conversation(episode.opening(task.codebase, task.question, 0))[0]
    contexts = [direct + HEADER, traces[0].calls[-1].prompt + HEADER]
    texts = {arm: usable[i][1] + END for arm, i in selected.items()}
    record = {
        "samples": selected,
        "multi": len({d["path"] for d in task.defs}) > 1,
        "usable": len(usable),
        "verified_count": len(winners),
        "identical_text": texts["verified"] == texts["unfiltered"],
        "answer_hashes": {a: usable[i][0]["answer_hash"] for a, i in selected.items()},
        "control_passed": usable[control][0]["passed"],
        "control_fully_verified": control in winners,
        "answer_lengths": {a: len(v) for a, v in texts.items()},
        "context_lengths": [len(p) for p in contexts],
    }
    if max(record["context_lengths"]) + max(record["answer_lengths"].values()) > WINDOW:
        raise ValueError(f"Training pair exceeds the shared context window: {task.id}")
    return Pair(contexts, texts, record)


def dataset(name):
    cfg = json.loads((POOL / name / "config.json").read_text())
    source = CORPORA[name].out("contracts", "prompts.jsonl")
    if cfg["pool_sha256"] != dependence.digest(source.read_text()) or cfg["model"] != MODEL:
        raise ValueError("Practice pool or model changed")
    rows = list(map(json.loads, (POOL / name / "rollouts.jsonl").read_text().splitlines()))
    grid = {(k, i) for k in cfg["tasks"] for i in range(DRAWS)}
    if len(rows) != len(grid) or grid != {(r["task"], r["sample"]) for r in rows}:
        raise ValueError("Finish the candidate grid before training")
    fingerprint = dependence.digest(
        json.dumps(sorted(rows, key=lambda r: (r["task"], r["sample"])), sort_keys=True)
    )
    bundle = POOL / name / "pairs.json.gz"
    with (POOL / name / ".pairs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not bundle.exists():
            pairs = select_pairs(name, cfg, rows)
            payload = {
                "schema": 1,
                "candidates_sha256": fingerprint,
                "pairs": {k: vars(p) for k, p in pairs.items()},
            }
            tmp = bundle.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0))
            tmp.replace(bundle)
        blob = bundle.read_bytes()
    payload = json.loads(gzip.decompress(blob))
    if payload["schema"] != 1 or payload["candidates_sha256"] != fingerprint:
        raise ValueError("Archived training pairs do not match the candidate pool")
    pairs = {k: Pair(**p) for k, p in payload["pairs"].items()}
    if not pairs or not pairs.keys() <= cfg["tasks"].keys():
        raise ValueError("Invalid training pair IDs")
    spend = {m: sum(r[m] for r in rows) for m in ("input_tokens", "output_tokens", "cost")}
    return pairs, {
        "pool_sha256": cfg["pool_sha256"],
        "bundle_sha256": hashlib.sha256(blob).hexdigest(),
        "candidate_questions": len(cfg["tasks"]),
        "candidate_draws": len(rows),
        "shared_candidate_spend": spend,
        "pairs": {k: p.record for k, p in pairs.items()},
    }


def select_pairs(name, cfg, rows):
    train = {t.id: t for t in data.grouped_split(data.tasks(name))[0]}
    pairs = {}
    for k, label in cfg["tasks"].items():
        group = [r for r in rows if r["task"] == k]
        if any(r["source"] != label for r in group):
            raise ValueError("Candidate source mismatch")
        p = make_pair(train[k], group, source_dir(name, label))
        if p:
            pairs[k] = p
    if not pairs:
        raise RuntimeError("No eligible verified answers")
    return pairs


def matched_datum(context, text, active, padded):
    # Every context token is masked. Positions are zero-based in the answer target.
    content, kept = len(text) - len(END), active - len(END)
    if text[-len(END) :] != END or not 1 <= kept <= content or padded < len(text):
        raise ValueError("Invalid matched target")
    selected = {((2 * j + 1) * content) // (2 * kept) for j in range(kept)}
    weights = [0.0] * (len(context) - 1) + [float(i in selected) for i in range(content)] + [1.0] * len(END)
    extra = padded - len(text)
    full = context + text + [END[-1]] * extra
    weights += [0.0] * extra
    if len(weights) != len(full) - 1 or sum(weights) != active:
        raise ValueError("Loss mask or teacher-forcing shift is misaligned")
    return types.Datum(
        model_input=types.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={"target_tokens": full[1:], "weights": weights},
    )


def batch_data(keys, pairs, arm):
    datums = []
    for k in keys:
        p = pairs[k]
        lengths = p.record["answer_lengths"].values()
        datums.extend(matched_datum(view, p.texts[arm], min(lengths), max(lengths)) for view in p.contexts)
    return datums


def loss(batch, result):
    if len(batch) != len(result.loss_fn_outputs):
        raise RuntimeError("Incomplete training response")
    total, n, submitted = 0.0, 0, 0
    for item, output in zip(batch, result.loss_fn_outputs, strict=True):
        weights = item.loss_fn_inputs["weights"].data
        lp = output["logprobs"].data
        if len(lp) != len(weights):
            raise RuntimeError("Forward returned a different sequence length")
        total -= math.fsum(x for x, w in zip(lp, weights, strict=True) if w)
        n += int(sum(weights))
        submitted += len(weights)
    value = total / n
    if not math.isfinite(value):
        raise RuntimeError("Nonfinite weighted loss")
    return {"nll": value, "active_tokens": n, "forward_tokens": submitted}


def label(arm, run_seed):
    return f"worked-{arm}-s{run_seed}"


async def train(name, arm, run_seed):
    pairs, manifest = dataset(name)
    manifest["views"] = ["direct", "ordinary_k5_draw0_final_prompt"]
    await train_pairs(name, arm, run_seed, label(arm, run_seed), pairs, manifest)


async def train_pairs(name, arm, run_seed, run_name, pairs, manifest):
    """Train a matched target arm from frozen contexts and exact target token IDs."""
    out = ROOT / "runs/train" / run_name / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        order = sorted(pairs)
        random.Random(run_seed).shuffle(order)
        cfg = {
            **manifest,
            "model": MODEL,
            "seed": run_seed,
            "arm": arm,
            "order": order,
            "batch_questions": BATCH,
            "learning_rate": LR,
            "rank": RANK,
        }
        if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg:
            raise ValueError("Training manifest changed")
        write_json(out / "config.json", cfg)
        checkpoint = out / "checkpoint.json"
        if checkpoint.exists():
            print("Completed", checkpoint, flush=True)
            return
        load_dotenv(ROOT / ".env")
        print(f"{name} {arm}: requesting the free trainer", flush=True)
        service = tinker.ServiceClient()
        runner = await service.create_lora_training_client(base_model=MODEL, rank=RANK, seed=run_seed)
        print(f"{name} {arm}: trainer ready, measuring initial loss", flush=True)
        probe = batch_data(order[:BATCH], pairs, arm)
        initial = loss(probe, await runner.forward(probe, "cross_entropy"))
        # A failed partial run is retrained from base, with a fresh attempt log.
        metrics = out / "metrics.jsonl"
        if metrics.exists():
            metrics.rename(out / f"metrics-interrupted-{time.time_ns()}.jsonl")
        print(f"{name} {arm} training on {len(order)} questions", flush=True)
        for start in range(0, len(order), BATCH):
            keys = order[start : start + BATCH]
            batch = batch_data(keys, pairs, arm)
            fb = loss(batch, await runner.forward_backward(batch, "cross_entropy"))
            await runner.optim_step(types.AdamParams(learning_rate=LR))
            row = {"step": start // BATCH + 1, "questions": keys, **fb}
            append(metrics, row)
            print(
                f"{name} {arm} step {row['step']}, {fb['active_tokens']} active tokens, NLL {fb['nll']:.4f}",
                flush=True,
            )
        final = loss(probe, await runner.forward(probe, "cross_entropy"))
        if final["nll"] == initial["nll"]:
            raise ValueError("Weights produced identical pre/post loss on the fixed training probe")
        print(f"{name} {arm}: saving endpoint and optimizer state", flush=True)
        ck = await runner.save_weights_for_sampler(name=f"{run_name}-{name}-final")
        state = await runner.save_state(name=f"{run_name}-{name}-state")
        write_json(
            checkpoint,
            {
                "sampler": ck.path,
                "state": state.path,
                "probe_before": initial,
                "probe_after": final,
                "steps": (len(order) + BATCH - 1) // BATCH,
            },
        )
        print(f"{name} {arm} saved {ck.path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("codebase", choices=REPOS)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    asyncio.run(train(a.codebase, a.arm, a.seed))
