"""Replay successful trials before making predictions. The study labels come from execution alone."""
import argparse
import asyncio
import json
from collections import Counter

from ...config import MODEL
from ...practice import model, mutation
from ...practice.contracts import canon
from .acquire import SCHEMA, accepted
from .source import ADAPTERS, OUT, append, checkout, eligible, frame, order, partition, rows
from .verify import verify


def identity(record):
    return order(json.dumps(record, sort_keys=True))


def checked(name, phase):
    path = OUT / name
    decisions = [r for r in accepted(path / f"{phase}.jsonl") if eligible(r)]
    results = {r["id"]: r for r in rows(path / f"{phase}-replay.jsonl")}
    for row in decisions:
        if results[row["id"]]["digest"] != identity(row):
            raise ValueError("Changed decision")
        if results[row["id"]]["ok"]:
            yield row


async def replay(name, phase):
    path = OUT / name
    log = path / f"{phase}-replay.jsonl"
    setups = {item["id"]: item for item in frame(name)}
    calls = {}
    for r in rows(path / f"{phase}-calls.jsonl"):
        if r["model"] != MODEL or r["effort"] != .99:
            raise ValueError("Wrong model or effort")
        if not r["issue"]:
            calls[r["id"]] = r
    results = list(rows(path / f"{phase}.jsonl"))
    ids = {r["id"] for r in results}
    if len(ids) != len(results) or (phase == "main" and ids != setups.keys()):
        raise ValueError("Unexpected number of completed setups")
    for r in results:
        if r["path"] != setups[r["id"]]["path"] or r["partition"] != partition(r["path"]):
            raise ValueError("Incorrect source file or split")
    done = {r["id"] for r in rows(log)}
    slots = asyncio.Semaphore(5)

    async def one(row):
        key = row["id"]
        proposal, _, issues = model.parse(calls[key]["content"], SCHEMA)
        if issues or any(canon(row[k]) != canon(v) for k, v in proposal.items()):
            raise ValueError("Mismatch with Inkling proposal")
        async with slots:
            new, issue = await verify(name, setups[key], proposal)
        ok = bool(new and all(canon(row[k]) == canon(v) for k, v in new.items()))
        append(log, dict(id=key, digest=identity(row), ok=ok, issue=issue or ("" if ok else "label mismatch")))

    decisions = [r for r in accepted(path / f"{phase}.jsonl") if eligible(r)]
    try:
        await asyncio.gather(*(one(r) for r in decisions if r["id"] not in done))
    finally:
        mutation.Copies.remove_all()
    checkout(name)
    valid = list(checked(name, phase))
    print(name, "setups", len(ids), "distinct", len(decisions), "replayed", len(valid),
          "files", len({r["path"] for r in valid}), dict(Counter(r["partition"] for r in valid)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ADAPTERS)
    parser.add_argument("phase", choices=("smoke", "pilot", "main"))
    args = parser.parse_args()
    asyncio.run(replay(args.name, args.phase))
