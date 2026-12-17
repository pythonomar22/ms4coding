"""Plan and launch the two sibling continuations. The shared trainer and masks are unchanged."""
import argparse
import asyncio
import json
import random
from dataclasses import replace
from unittest.mock import patch

from ...config import PAID_MODEL, RUNS_DIR
from ...train import sft
from ..confirm.freeze import protect
from .freeze import freeze
from .lessons import ARMS
from .material import build
from .source import ADAPTERS, DOC, rows

CAP = 48
RUNS = {a: f"study-contrast-{a}" for a in ARMS}


def checkpoint(name, arm):
    label = ADAPTERS[name] if arm == "parent" else RUNS[arm]
    record = list(rows(RUNS_DIR / "train" / label / name / "checkpoints.jsonl"))[-1]
    if record["epoch"] != 3 or not record["sampler"].endswith(f"/{label}-{name}"):
        raise ValueError("Unexpected checkpoint")
    return record


def price(cfg, train):
    rng = random.Random(cfg.seed)
    probe = rng.sample(train, min(sft.PROBE, len(train)))
    steps = sum(len(sft.batches(rng.sample(train, len(train)), cfg.batch, cfg.batch_tokens))
                for _ in range(cfg.epochs))
    tokens = sum(d.model_input.length for d in train) * cfg.epochs
    checks = sum(d.model_input.length for d in probe) * (cfg.epochs + 1)
    return dict(examples=len(train), steps=steps, train_tokens=tokens, probe_tokens=checks,
                digest=sft.digest(train), estimated_usd=(tokens + checks) * .75 / 1e6)


def plan(name, arm):
    return DOC / f"{name}-{arm}-plan.json"


def check_plans():
    total = 0.
    for name in ADAPTERS:
        data = [json.loads(plan(name, a).read_text()) for a in ARMS]
        for key in ("replay_digest", "replay_targets", "decisions", "files", "shared", "examples_by_kind", "sha256"):
            if data[0][key] != data[1][key]:
                raise ValueError(f"Unmatched training material for {name}, field {key}")
        total += sum(d["estimated_usd"] for d in data)
    if total > CAP:
        raise ValueError("Over the training allocation")
    return total


async def main(name, arm, launch):
    freeze()
    folder = RUNS_DIR / "train" / ADAPTERS[name] / name
    parent = sft.Config(**json.loads((folder / "config.json").read_text()))
    cfg = replace(parent, run=RUNS[arm], from_state=checkpoint(name, "parent")["state"],
                  save_state=False, base_model=PAID_MODEL, lr=.0001, batch_tokens=60000, ttl_days=14)
    if cfg.epochs != 3 or cfg.save_every or cfg.limit or cfg.dry_run:
        raise ValueError("Unexpected parent settings")
    material, metadata = await build(name, arm, parent)
    stats = price(cfg, material)
    if launch and not plan(name, arm).exists():
        raise ValueError("Run the offline checks before launching")
    protect(plan(name, arm), dict(**metadata, **stats, lr=cfg.lr, seed=cfg.seed, batch_tokens=cfg.batch_tokens))
    print(name, arm, stats, "sites", metadata["decisions"], flush=True)
    if launch:
        print("All four continuations USD", check_plans(), flush=True)
        # Keep this experiment out of the live study-set builder. Supply the already verified datums.
        with patch.object(sft, "material", return_value=(material, [], 0)):
            await sft.main(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ADAPTERS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.name, args.arm, args.launch))
