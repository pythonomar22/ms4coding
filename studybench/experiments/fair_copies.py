"""One-off (2026-11-28): fair copies for the corrected practice answers already on disk.

usage: python -m studybench.experiments.fair_copies <codebase> [--concurrency 48] [--show N]
-> runs/study/<codebase>/answers.jsonl rewritten; the file as it was is kept as answers-repair-replies.jsonl

Until today study_exam stored a corrected answer as the correction's own reply. Half to two thirds of those open by
talking about the correction ("You were right, that attribute does not exist", "Corrected program:"), and the
adapters trained on them opened 37% of their exam answers the same way (the base model: 2%). study_exam now writes
a fair copy after a correction; this gives the same to the answers written before. A corrected answer whose copy
does not pass keeps its old text only if that text does not talk about a correction; otherwise it stops being study
material. Resumable (answers-copied.jsonl); --show prints N copies and writes nothing.
"""
import argparse
import asyncio
import collections
import hashlib
import json

import tinker
from dotenv import load_dotenv

from ..agent import ANSWER_NOW
from ..config import MODEL, ROOT
from ..train import episode, study_exam


async def main(name: str, concurrency: int, show: int) -> None:
    load_dotenv(ROOT / ".env")
    out = study_exam.OUT / name
    rows = [json.loads(line) for line in open(out / "answers.jsonl")]
    done_path = out / "answers-copied.jsonl"
    done = {(r["id"], r["sample"]) for r in map(json.loads, open(done_path))} if done_path.exists() and not show else set()
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    extra, gate, counts = study_exam.howto(name), asyncio.Semaphore(concurrency), collections.Counter()
    todo = [r for r in rows if (r["id"], r["sample"]) not in done]
    if show:
        todo = [r for r in todo if r["runs"] and r["repairs"]][:show]
    print(f"[{name}] {len(todo)} answers to go through ({len(done)} done)", flush=True)

    async def one(row: dict) -> None:
        if row["runs"] and row["repairs"] and not row.get("copied"):
            reads = len(row["messages"][2]["tool_calls"])
            messages = (episode.opening(name, row["messages"][1]["content"], reads, extra) + row["messages"][2:-1]
                        + [{"role": "user", "content": ANSWER_NOW.format(budget=reads)}])
            seed = int.from_bytes(hashlib.sha256(f"{row['id']}|{row['sample']}".encode()).digest()[:4], "big") % 2**30
            old = row["messages"][-1]["content"]
            async with gate:
                copy = await study_exam.fair_copy(sampler, name, messages, old, seed, 200, 12_000)
            if copy is not None:
                row = {**row, "copied": True, "messages": row["messages"][:-1] + [
                    {**row["messages"][-1], "content": copy["content"]}]}  # the thinking stays the first attempt's
                counts["copied"] += 1
            elif study_exam.CORRECTION.search(study_exam.prose(old)):
                row = {**row, "runs": False, "problem": "talks about its correction and no fair copy of it passed"}
                counts["dropped"] += 1
            else:
                counts["kept as it was"] += 1
        if show:
            print(json.dumps(row["messages"][-1], indent=1)[:2600], "\n", flush=True)
            return
        with open(done_path, "a") as f:
            f.write(json.dumps(row) + "\n")
    await asyncio.gather(*(one(r) for r in todo))
    print(f"[{name}] {dict(counts)}", flush=True)
    if not show:
        (out / "answers.jsonl").rename(out / "answers-repair-replies.jsonl")
        done_path.rename(out / "answers.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--show", type=int, default=0)
    a = p.parse_args()
    asyncio.run(main(a.codebase, a.concurrency, a.show))
