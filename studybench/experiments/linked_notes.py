"""Author and independently check study notes about an operation and its callees."""

import asyncio
import time

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, linked_source
from ..train import dependence, render
from . import explanation_pool as pool
from .opening_query import freeze, ledger
from .paired_behavior import run_all

REVIEW = """Check this study note against the displayed implementations. Return JSON with three booleans: supported (all material claims follow from the supplied code), joined (the note explains how a caller condition or choice and a callee's behavior jointly produce an outcome), concrete (it predicts a specific observable result). Give a short reason. Do not edit the note."""


def entry(text, bundle, usage):
    obj = pool.parse_json(text)
    fields = ("note", "question", "root_quote", "callee_quote")
    if (
        usage["cut"]
        or not isinstance(obj, dict)
        or not all(isinstance(obj.get(k), str) and obj[k].strip() for k in fields)
    ):
        return None
    note, question, root_quote, callee_quote = [obj[k].strip() for k in fields]
    root, callees = bundle["caller"], bundle["callees"]
    if not (
        len(render.TOKENIZER.encode_ordinary(note)) <= 180
        and len(render.TOKENIZER.encode_ordinary(question)) <= 65
        and 5 <= len(root_quote) <= 150
        and 5 <= len(callee_quote) <= 150
        and root_quote != callee_quote
        and root_quote in root["excerpt"]
        and any(callee_quote in v["excerpt"] for v in callees.values())
    ):
        return None
    locator = root["path"] + " — " + root["qual"] + " → " + ", ".join(callees)
    return {
        "path": root["path"],
        "qual": root["qual"],
        "locator": locator,
        "stem": locator + " " + note,
        "note": note,
        "question": question,
        "root_quote": root_quote,
        "callee_quote": callee_quote,
    }


async def collect(n, sampler, kind, prompts):
    dest = linked_source.OUT / n / (kind + ".jsonl")
    keys = {(k,) for k in prompts}
    existing = ledger(dest, ["definition"], keys)

    async def one(k):
        msg = prompts[k]
        seed = agreement.seed("linked-" + kind + "-v1", n, k)
        start = time.time()
        value, usage = await pool.completion(sampler, msg, seed, temperature=0)
        agreement.append(
            dest,
            {
                "definition": k,
                "prompt_sha256": dependence.digest(msg),
                "seed": seed,
                "response": value,
                "usage": usage,
                "started": start,
                "ended": time.time(),
            },
        )

    await run_all([one(k) for (k,) in sorted(keys - existing.keys())])
    rows = ledger(dest, ["definition"], keys)
    if rows.keys() != keys or any(
        r["prompt_sha256"] != dependence.digest(prompts[k]) for (k,), r in rows.items()
    ):
        raise ValueError("Missing or inconsistent study records")
    totals = {f: sum(r["usage"][f] for r in rows.values()) for f in ("input", "output")}
    totals.update(
        calls=len(rows),
        seconds=max((r["ended"] for r in rows.values()), default=0)
        - min((r["started"] for r in rows.values()), default=0),
    )
    return rows, totals


async def study(n, sampler):
    root = linked_source.OUT / n
    cfg = pool.read(root / "config.json")
    sites = cfg["selected"]
    prompts = {
        k: cfg["prompt"] + "\n\n" + linked_source.display(v) for k, v in sites.items()
    }
    rows, costs = await collect(n, sampler, "authors", prompts)
    bank = {
        k: row
        for (k,), v in sorted(rows.items())
        if (row := entry(v["response"], sites[k], v["usage"]))
    }
    freeze(root / "bank.json", bank)
    selected = sorted(
        bank, key=lambda k: (agreement.seed("linked-review-v1", n, k), k)
    )[:12]
    checks = {
        k: REVIEW
        + "\n\n"
        + linked_source.display(sites[k])
        + "\n\nNote:\n"
        + bank[k]["note"]
        for k in selected
    }
    audits, review_costs = await collect(n, sampler, "reviews", checks)
    review = {}
    for (k,), row in audits.items():
        v = pool.parse_json(row["response"])
        review[k] = (
            v
            if not row["usage"]["cut"]
            and isinstance(v, dict)
            and all(
                isinstance(v.get(f), bool) for f in ("supported", "joined", "concrete")
            )
            else None
        )
    result = {
        "eligible": cfg["eligible"],
        "retained": len(bank),
        "authors": costs,
        "reviews": review_costs,
        "note_tokens": sum(
            len(render.TOKENIZER.encode_ordinary(v["note"])) for v in bank.values()
        ),
        "checked": review,
    }
    write_json(root / "study-cost.json", result)
    print(
        n, "retained", len(bank), "of", len(rows), "reviewed", len(review), flush=True
    )


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all([study(n, sampler) for n in linked_source.REPOS])


if __name__ == "__main__":
    asyncio.run(main())
