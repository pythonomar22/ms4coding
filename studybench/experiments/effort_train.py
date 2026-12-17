"""Train a matched verifier-selected whole-final-turn adapter at ordinary inference effort."""

import argparse
import asyncio
import gzip
import hashlib
import json

from . import effort_pool as pool
from . import worked
from .agreement import REPOS


def label(effort, seed):
    return f"full-final-e{effort}-s{seed}"


def dataset(name):
    root = pool.OUT / name
    decision = json.loads((pool.OUT / "analysis" / "summary.json").read_text())
    cfg = json.loads((root / "config.json").read_text())
    result = json.loads((root / "summary.json").read_text())
    if not decision["advance"] or result["gate"] != decision["repositories"][name]:
        raise ValueError("The registered two-repository target-supply rule did not pass")
    payload = gzip.decompress((root / "targets.json.gz").read_bytes())
    if hashlib.sha256(payload).hexdigest() != result["bundle_sha256"]:
        raise ValueError("Target bundle changed")
    bundle = json.loads(payload)
    pairs = {}
    records = {f"{x['budget']}|{x['task']}": x for x in result["selected"]}
    if set(bundle) != set(records):
        raise ValueError("Missing or extra training views")
    for k, p in bundle.items():
        r = p["record"]
        if (
            r != records[k]
            or pool.token_digest(p["context"])
            != cfg["tasks"][r["task"]]["views"][str(r["budget"])]["prompt_sha256"]["900"]
        ):
            raise ValueError("A training view differs from the normal-effort prompt")
        if {e: len(tokens) for e, tokens in p["targets"].items()} != r["lengths"]:
            raise ValueError("Target length differs from the frozen selection")
        pairs[k] = worked.Pair([p["context"]], p["targets"], {**r, "answer_lengths": r["lengths"]})
    manifest = {
        "pool_sha256": cfg["pool_sha256"],
        "bundle_sha256": result["bundle_sha256"],
        "views": ["direct or ordinary final k5 prompt at effort 0.9"],
        "batch_unit": "task/view",
        "target_unit": "entire model turn including reasoning and termination",
        "pairs": records,
        "supply_gate": result["gate"],
    }
    return pairs, manifest


async def train(name, effort, seed):
    pairs, cfg = dataset(name)
    await worked.train_pairs(name, str(effort), seed, label(effort, seed), pairs, cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=REPOS)
    p.add_argument("effort", type=int, choices=pool.EFFORTS)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    asyncio.run(train(a.name, a.effort, a.seed))
