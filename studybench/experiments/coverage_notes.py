"""Write one source-grounded study entry per trace-selected function."""

import asyncio
import time

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, coverage_source
from ..train import dependence, render
from . import explanation_pool as pool
from .opening_query import freeze, ledger
from .paired_behavior import run_all


def entry(text, site, usage):
    obj = pool.parse_json(text)
    if usage["cut"] or not isinstance(obj, dict):
        return None
    if any(not isinstance(obj.get(k), str) for k in ("note", "question", "quote")):
        return None
    note, question, quote = [obj[k].strip() for k in ("note", "question", "quote")]
    if not (
        0 < len(render.TOKENIZER.encode_ordinary(note)) <= 160
        and 0 < len(render.TOKENIZER.encode_ordinary(question)) <= 65
        and 5 <= len(quote) <= 160
        and quote in site["excerpt"]
    ):
        return None
    locator = site["path"] + " — " + site["qual"]
    return {
        "qual": site["qual"],
        "path": site["path"],
        "locator": locator,
        "stem": locator + " " + note,
        "note": note,
        "question": question,
        "quote": quote,
    }


async def study(n, sampler):
    root = coverage_source.OUT / n
    cfg = pool.read(root / "config.json")
    sites = cfg["selected"]
    path = root / "authors.jsonl"
    keys = {(k,) for k in sites}
    existing = ledger(path, ["definition"], keys)

    async def one(k):
        site = sites[k]
        msg = (
            cfg["prompt"]
            + "\n\n"
            + site["path"]
            + " — "
            + site["qual"]
            + "\n"
            + site["excerpt"]
        )
        if site["context"]:
            msg += "\n\nReferenced local definitions and constants:\n" + site["context"]
        start = time.time()
        text, usage = await pool.completion(
            sampler, msg, agreement.seed("coverage-study-v1", n, k), temperature=0
        )
        agreement.append(
            path,
            {
                "definition": k,
                "prompt_sha256": dependence.digest(msg),
                "response": text,
                "usage": usage,
                "started": start,
                "ended": time.time(),
            },
        )

    await run_all([one(k) for (k,) in sorted(keys - existing.keys())])
    rows = ledger(path, ["definition"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete study calls")
    bank = {
        k: b
        for (k,), r in sorted(rows.items())
        if (b := entry(r["response"], sites[k], r["usage"]))
    }
    freeze(root / "bank.json", bank)
    summary = {
        "eligible": cfg["eligible_functions"],
        "writer_calls": len(rows),
        "retained": len(bank),
        "input": sum(r["usage"]["input"] for r in rows.values()),
        "output": sum(r["usage"]["output"] for r in rows.values()),
        "writer_seconds": max(r["ended"] for r in rows.values())
        - min(r["started"] for r in rows.values()),
    }
    write_json(root / "study-cost.json", summary)
    print(n, summary, flush=True)


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all([study(n, sampler) for n in agreement.REPOS])


if __name__ == "__main__":
    asyncio.run(main())
