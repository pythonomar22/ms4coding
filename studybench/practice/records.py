"""Resumable JSONL files and bounded concurrency, shared by every stage."""
import asyncio
import json
from pathlib import Path


def read(path: Path) -> list[dict]:
    """The file's complete lines (a line still being appended has no newline yet and is left out)."""
    if not path.exists():
        return []
    text = path.read_text()
    return [json.loads(l) for l in text.splitlines(keepends=True) if l.endswith("\n") and l.strip()]


def keys(path: Path, key) -> set:
    """The keys already recorded (`key` maps a row to its key)."""
    return {key(r) for r in read(path)}


def append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def write(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


async def each(items, fn, concurrency: int):
    """await fn(item) for every item, at most `concurrency` at a time; a failure is printed, not raised."""
    sem = asyncio.Semaphore(concurrency)

    async def one(item):
        async with sem:
            try:
                await fn(item)
            except Exception as e:  # noqa: BLE001 -- no record: a rerun retries this item
                print(f"FAILED {str(item)[:100]}: {type(e).__name__}: {str(e)[:300]}", flush=True)
    await asyncio.gather(*(one(i) for i in items))
