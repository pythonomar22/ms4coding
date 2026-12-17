"""Diagnostic: exam_rl's marker on a self-test's answers to unseen practice questions (points the model wrote itself):
do its marks go with the evidence the episode showed and with a program that runs?
usage: mark_practice.py <codebase> <selftest file name> [concurrency]"""
import asyncio, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import tinker
from dotenv import load_dotenv
from studybench.config import MODEL
from studybench.train import exam_rl

async def main(name, file, conc):
    load_dotenv(ROOT / ".env")
    qs = {q["id"]: q for q in map(json.loads, open(ROOT / "runs/study" / name / "questions.jsonl"))}
    rows = [json.loads(l) for l in open(ROOT / "runs/study" / name / file)]
    marker = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    gate = asyncio.Semaphore(conc)
    async def one(r):
        answer = next((m.get("content") or "" for m in reversed(r["messages"]) if m["role"] == "assistant"), "")
        if not answer.strip(): return None
        async with gate:
            m = await exam_rl.marked(marker, name, qs[r["id"]], answer, 200, 3)
        return None if m is None else (m, r["shown"] / r["spans"], bool(r.get("runs")), r["cost"], r["wide"])
    got = [x for x in await asyncio.gather(*(one(r) for r in rows)) if x]
    print(f"{file}: {len(got)} of {len(rows)} answers marked; mean mark {statistics.fmean(x[0] for x in got):.2f} (sd {statistics.pstdev(x[0] for x in got):.2f}); "
          f"r(mark, evidence shown) {statistics.correlation([x[0] for x in got], [x[1] for x in got]):.2f}")
    for label, sel in (("program runs", lambda x: x[2]), ("does not", lambda x: not x[2]), ("no evidence shown", lambda x: x[1] == 0), ("half or more", lambda x: x[1] >= 0.5),
                       ("narrow", lambda x: not x[4]), ("wide", lambda x: x[4])):
        v = [x[0] for x in got if sel(x)]
        if v: print(f"   {label:18s} n={len(v):3d}  mean mark {statistics.fmean(v):.2f}")
asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8))
