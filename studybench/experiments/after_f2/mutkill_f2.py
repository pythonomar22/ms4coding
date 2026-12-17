"""The same mutation check on study-f2's kept answers (answers.jsonl), for comparison."""
import asyncio, collections, json, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from studybench.practice import mutation
from studybench.train import grade

async def main(name, n):
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/runs/study/{name}/questions.jsonl")}
    rows = [json.loads(l) for l in open(f"{ROOT}/runs/study/{name}/answers.jsonl")]
    rows = [r for r in rows if r["runs"] and r["id"] in qs and "~" not in qs[r["id"]]["group"]]
    rows = random.Random(3).sample(rows, n)
    gate, out = asyncio.Semaphore(6), []
    async def one(r):
        q = qs[r["id"]]
        nodes = [{"path": e["path"], "start": e["start"], "end": e["end"], "qual": ""} for e in q["evidence"]]
        program = grade.program(r["messages"][-1]["content"])
        async with gate:
            v = await mutation.verify(name, program, nodes, f"{r['id']}:{r['sample']}", 5.0, 6, stop_first=True)
        out.append("caught at a check" if v["verified"] else "changed, not at a check" if any(mutation.changed(t) for t in v["tried"])
                   else "no mutant of the evidence run" if not v["tried"] else "unaffected")
    await asyncio.gather(*(one(r) for r in rows))
    print(name, "study-f2 answers,", n, "programs:", {k: f"{v} ({v / n:.0%})" for k, v in collections.Counter(out).most_common()})
asyncio.run(main(sys.argv[1], int(sys.argv[2])))
