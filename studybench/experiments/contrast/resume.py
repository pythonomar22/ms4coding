"""Recover interrupted main acquisition without giving partial records extra attempts."""
import argparse
import asyncio
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ...config import MODEL
from ...llm import LLM, Throttle
from ...practice import mutation
from .acquire import propose
from .freeze import freeze
from .source import ADAPTERS, OUT, append, checkout, eligible, frame, partition, rows
from .verify import targets


def continued(client, prior):
    history = []
    for i, r in enumerate(prior):
        if r["try"] != i or not r["issue"] or r["model"] != MODEL or r["effort"] != .99:
            raise ValueError("Expected only consecutive rejected attempts")
        history += [{"role": "assistant", "content": r["content"][:8000]},
                    {"role": "user", "content": f"Revise the experiment. {r['issue']}\nNo tools. Return JSON only."}]

    async def chat(messages, **kwargs):
        return await client.chat([messages[0], *history, *messages[1:]], **kwargs)
    return SimpleNamespace(model=client.model, throttle=client.throttle, chat=chat)


async def resume(name):
    freeze()
    log, results = (OUT / name / p for p in ("main-calls.jsonl", "main.jsonl"))
    done = {r["id"] for r in rows(results)}
    prior = defaultdict(list)
    for r in rows(log):
        prior[r["id"]].append(r)
    missing = [item for item in frame(name) if item["id"] not in done]
    client = LLM(MODEL, Throttle(16, floor=1))

    async def finish(item):
        key, path = item["id"], item["path"]
        count = len(prior[key])
        if count >= 3 or not eligible(item) or not targets(name, item):
            raise ValueError("Invalid outstanding request")
        with TemporaryDirectory(dir=results.parent) as tmp:
            part = Path(tmp) / "new.jsonl"
            result, issue = await propose(continued(client, prior[key]), name, item, part, 3 - count)
            for row in rows(part):
                append(log, {**row, "try": count + row["try"]})
        append(results, dict(id=key, path=path, partition=partition(path), issue=issue, **(result or {})))

    print(name, len(missing), "partial or missing setups", flush=True)
    try:
        await asyncio.gather(*(finish(item) for item in missing))
    finally:
        await client.client.close()
        mutation.Copies.remove_all()
    checkout(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ADAPTERS)
    asyncio.run(resume(parser.parse_args().name))
