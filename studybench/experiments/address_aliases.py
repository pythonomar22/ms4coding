"""Translate a frozen index of observed declarations into one search alias per file."""

import asyncio
import json
import time
from collections import defaultdict

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import address_study as study
from . import agreement
from ..train import render
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

PROMPT = """A repository study tool observed the following public file paths and declared identifiers. Write one short plain-language search alias for each file, using ordinary words a colleague might use to ask about the component. Use up to 24 words per file. Include only concepts supported by these names. Return a JSON object mapping each supplied numeric id to its alias. No paths, code, new identifiers or explanations in the aliases."""


def groups(addresses):
    files = defaultdict(set)
    for p, _, s in addresses:
        files[p].add(s)
    batch_size = max(6, (len(files) + 49) // 50)
    rows = []
    for p, syms in sorted(files.items()):
        names = sorted(syms)
        if len(names) > 60:
            names = [names[i * (len(names) - 1) // 59] for i in range(60)]
        rows.append((p, names))
    return [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]


def prompt(batch):
    data = [{"id": i, "file": p, "symbols": syms} for i, (p, syms) in enumerate(batch)]
    return PROMPT + "\n\n" + json.dumps(data, ensure_ascii=False)


def accept(obj, batch):
    if not isinstance(obj, dict) or any(
        k not in {str(i) for i in range(len(batch))} for k in obj
    ):
        return {}
    out = {}
    for i, (p, _) in enumerate(batch):
        s = obj.get(str(i))
        if (
            isinstance(s, str)
            and s.strip()
            and len(s.split()) <= 24
            and len(render.TOKENIZER.encode_ordinary(s)) <= 60
        ):
            out[p] = " ".join(s.split())
    return out


async def author(n, sampler):
    root = study.OUT / n
    cfg = read(root / "config.json")
    addresses = read(root / "addresses.json")
    if study.digest(addresses) != cfg["addresses_sha256"]:
        raise ValueError("Study index changed")
    batches = groups(addresses)
    if not 0 < len(batches) <= 50:
        raise ValueError("Invalid number of author calls")
    msgs = [prompt(v) for v in batches]
    freeze(
        root / "alias-design.json",
        {
            "model": MODEL,
            "prompt": PROMPT,
            "batch_hashes": [study.digest(m) for m in msgs],
            "source": cfg["addresses_sha256"],
            "cap": 4096,
            "temperature": 0,
            "effort": 500,
        },
    )
    expected = {(i,) for i in range(len(batches))}
    dest = root / "alias-responses.jsonl"
    old = ledger(dest, ["batch"], expected)

    async def one(i):
        msg = msgs[i]
        seed = agreement.seed("study-address-alias", n, i)
        start = time.time()
        val, usage = await completion(sampler, msg, seed, cap=4096)
        agreement.append(
            dest,
            {
                "batch": i,
                "seed": seed,
                "usage": usage,
                "text": val,
                "prompt_sha256": study.digest(msg),
                "start": start,
                "end": time.time(),
            },
        )

    await run_all([one(i) for (i,) in sorted(expected - old.keys())])
    rows = ledger(dest, ["batch"], expected)
    aliases = {}
    for (i,), r in rows.items():
        if r["prompt_sha256"] != study.digest(msgs[i]) or r["seed"] != agreement.seed(
            "study-address-alias", n, i
        ):
            raise ValueError("Alias completion provenance changed")
        if not r["usage"]["cut"]:
            aliases.update(accept(parse_json(r["text"]), batches[i]))
    if rows.keys() != expected:
        raise ValueError("Incomplete study authoring")
    freeze(root / "aliases.json", aliases)
    costs = {
        m: sum(v["usage"][m] for v in rows.values()) for m in ("input", "output", "cut")
    }
    costs.update(
        calls=len(rows),
        files=cfg["files"],
        accepted=len(aliases),
        elapsed_seconds=max(r["end"] for r in rows.values())
        - min(r["start"] for r in rows.values()),
    )
    freeze(root / "alias-costs.json", costs)
    print(n, costs, flush=True)


async def main():
    raw = read(study.OUT / "analysis/raw-screen.json")
    if not raw["acquisition_passed"]:
        raise ValueError("Acquisition screen failed")
    load_dotenv(ROOT / ".env")
    service = tinker.ServiceClient()
    sampler = await service.create_sampling_client(base_model=MODEL)
    await run_all([author(n, sampler) for n in study.REPOS])


if __name__ == "__main__":
    asyncio.run(main())
