"""Compare ordinary and note-conditioned supervision on identical verified native turns."""

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json
import math
import random
import time

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from . import agreement, effort_pool, note_rehearsal, worked
from ..train import render
from .opening_query import freeze

ARMS = ("without", "with")
EPOCHS, BATCH, RANK, LR = 4, 4, 32, 0.0001


def root(name, arm):
    return ROOT / "runs/train" / f"rehearse-{arm}-s0" / name


def read(path):
    return json.loads(path.read_text())


def dataset(name):
    folder = note_rehearsal.OUT / name
    summary = read(folder / "summary.json")
    decision = read(note_rehearsal.OUT / "analysis" / "decision.json")
    if (
        not decision["advance"]
        or not all(decision["repositories"].values())
        or not summary["advance"]
    ):
        raise ValueError("Both study-only supply gates must pass")
    cfg = read(note_rehearsal.OUT / "correct" / name / "config.json")
    blob = gzip.decompress((folder / "targets.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != summary["bundle_sha256"]:
        raise ValueError("Rehearsal target bundle changed")
    bundle, views = json.loads(blob), {}
    for key, rec in bundle.items():
        k, b = rec["task"], rec["budget"]
        src = cfg["tasks"][k]["views"][str(b)]
        target = rec["target"]
        if (
            key != f"{b}|{k}"
            or len(rec["teacher"]) + len(target) > agreement.WINDOW
            or len(rec["student"]) + len(target) > agreement.WINDOW
            or target[-len(worked.END) :] != worked.END
            or not all(
                effort_pool.token_digest(rec[v]) == rec[v + "_sha256"]
                for v in ("student", "teacher", "target")
            )
            or rec["student_sha256"] != src["unguided_sha256"]
            or rec["teacher_sha256"] != src["prompt_sha256"]
            or rec["note_sha256"] != cfg["tasks"][k]["note_sha256"]
        ):
            raise ValueError("Native training example differs from its frozen source")
        split = render.split_point(target)
        if not 0 < split < len(target) or render.THINKING in target[split:]:
            raise ValueError(
                "Expected an ordinary reasoning segment followed by a visible answer"
            )
        views[key] = {
            field: value
            for field, value in rec.items()
            if field not in ("teacher", "student", "target")
        }
        views[key].update(
            thinking_prefix=split,
            target_length=len(target),
            teacher_length=len(rec["teacher"]),
            student_length=len(rec["student"]),
        )
    if any(
        sum(v["budget"] == int(b) for v in views.values()) != num
        for b, num in summary["eligible_views"].items()
    ):
        raise ValueError("Frozen view coverage changed")
    order = []
    for epoch in range(1, EPOCHS + 1):
        keys = sorted(bundle)
        random.Random(agreement.seed("native-rehearsal-order", name, 0, epoch)).shuffle(
            keys
        )
        order.append(keys)
    manifest = {
        "model": MODEL,
        "rank": RANK,
        "learning_rate": LR,
        "seed": 0,
        "epochs": EPOCHS,
        "batch": BATCH,
        "orders": order,
        "pool_sha256": cfg["pool_sha256"],
        "bundle_sha256": summary["bundle_sha256"],
        "views": views,
        "mass_per_segment_per_view": 256,
        "endpoint_epochs": [1, 4],
    }
    return bundle, manifest


def datum(rec, arm):
    context = rec["student" if arm == "without" else "teacher"]
    target = rec["target"]
    split = render.split_point(target)
    pad = max(len(rec["student"]), len(rec["teacher"])) - len(context)
    stream = context + target + [worked.END[-1]] * pad
    weights = (
        [0.0] * (len(context) - 1)
        + [256.0 / split] * split
        + [256.0 / (len(target) - split)] * (len(target) - split)
        + [0.0] * pad
    )
    if len(stream) - 1 != len(weights) or not math.isclose(math.fsum(weights), 512):
        raise ValueError("Shifted target mask or example weighting differs")
    return types.Datum(
        model_input=types.ModelInput.from_ints(stream[:-1]),
        loss_fn_inputs={"target_tokens": stream[1:], "weights": weights},
    )


def measure(batch, result):
    numerator, denom, active, total = 0.0, 0.0, 0, 0
    for d, field in zip(batch, result.loss_fn_outputs, strict=True):
        weights = d.loss_fn_inputs["weights"].data
        lp = field["logprobs"].data
        numerator -= math.fsum(w * x for w, x in zip(weights, lp, strict=True) if w)
        denom += math.fsum(weights)
        active += sum(bool(w) for w in weights)
        total += len(weights)
    nll = numerator / denom
    if not math.isfinite(nll):
        raise ValueError("Nonfinite weighted rehearsal loss")
    return {
        "nll": nll,
        "weight": denom,
        "active_tokens": active,
        "forward_tokens": total,
    }


async def train(name, arm, manifest_only=False):
    records, manifest = dataset(name)
    out = root(name, arm)
    out.mkdir(parents=True, exist_ok=True)
    freeze(out / "config.json", {**manifest, "arm": arm})
    if manifest_only:
        return
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = []
        for e in range(1, EPOCHS + 1):
            p = out / f"epoch-{e}.json"
            if not p.exists():
                break
            prior = read(p)
            if (
                prior["epoch"] != e
                or prior["bundle_sha256"] != manifest["bundle_sha256"]
            ):
                raise ValueError("Resume state differs from the study")
            saved.append(prior)
        if len(saved) == EPOCHS:
            print(name, arm, "already completed", flush=True)
            return
        # Only the epoch-one and epoch-four samplers are experimental endpoints.
        # Resume from the last durable optimizer state, including older per-epoch
        # saves. Capturing a new optimizer state at every epoch exhausts free storage.
        resume = next((r for r in reversed(saved) if r.get("state")), None)
        first_epoch = resume["epoch"] + 1 if resume else 1
        load_dotenv(ROOT / ".env")
        svc = tinker.ServiceClient()
        try:
            print(name, arm, "requesting free trainer", flush=True)
            runner = (
                await svc.create_training_client_from_state_with_optimizer(
                    resume["state"]
                )
                if resume
                else await svc.create_lora_training_client(
                    base_model=MODEL, rank=RANK, seed=0
                )
            )

            def batch(keys):
                return [datum(records[k], arm) for k in keys]

            probe = batch(manifest["orders"][0][:BATCH])
            before = (
                read(out / "probe-before.json")
                if saved
                else measure(probe, await runner.forward(probe, "cross_entropy"))
            )
            if not saved:
                # A new base retry may have small distributed reduction differences.
                from ..run import write_json

                write_json(out / "probe-before.json", before)
            for e in range(first_epoch, EPOCHS + 1):
                keys = manifest["orders"][e - 1]
                rows = []
                journal = out / f"epoch-{e}-steps.jsonl"
                if journal.exists():
                    journal.rename(
                        out / f"epoch-{e}-interrupted-{time.time_ns()}.jsonl"
                    )
                for i in range(0, len(keys), BATCH):
                    selection = keys[i : i + BATCH]
                    datums = batch(selection)
                    result = measure(
                        datums, await runner.forward_backward(datums, "cross_entropy")
                    )
                    await runner.optim_step(types.AdamParams(learning_rate=LR))
                    row = {
                        "epoch": e,
                        "step": len(rows) + 1,
                        "views": selection,
                        **result,
                    }
                    rows.append(row)
                    agreement.append(journal, row)
                    print(
                        name,
                        arm,
                        e,
                        row["step"],
                        "NLL",
                        round(result["nll"], 4),
                        flush=True,
                    )
                after = measure(probe, await runner.forward(probe, "cross_entropy"))
                if before["nll"] == after["nll"]:
                    raise ValueError("Before and after probe losses are identical")
                if e <= len(saved):
                    # An intermediate epoch was replayed from the last optimizer
                    # state. Keep the original dose checkpoint and its lineage.
                    prior = saved[e - 1]
                    agreement.append(
                        out / "replayed-epochs.jsonl",
                        {
                            "epoch": e,
                            "previous_probe": prior["probe"],
                            "replayed_probe": after,
                            "previous_sampler": prior["sampler"],
                        },
                    )
                    continue
                ck = None
                if e in manifest["endpoint_epochs"]:
                    ck = await runner.save_weights_for_sampler(
                        name=f"rehearse-{arm}-{name}-e{e}"
                    )
                result = {
                    "epoch": e,
                    "arm": arm,
                    "bundle_sha256": manifest["bundle_sha256"],
                    "steps": len(rows),
                    "sampler": ck.path if ck else None,
                    "state": None,
                    "probe": after,
                    **{
                        k: sum(r[k] for r in rows)
                        for k in ("active_tokens", "forward_tokens", "weight")
                    },
                }
                freeze(out / f"epoch-{e}.json", result)
                print(
                    name,
                    arm,
                    "epoch",
                    e,
                    "saved",
                    "probe NLL",
                    round(after["nll"], 4),
                    flush=True,
                )
        except BaseException:
            await svc.close("errored")
            raise
        else:
            await svc.close("success")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=agreement.REPOS)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--manifest-only", action="store_true")
    args = p.parse_args()
    asyncio.run(train(args.name, args.arm, args.manifest_only))
