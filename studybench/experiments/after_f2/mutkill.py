"""Diagnostic: do worked answers' programs test the code their question is about? Mutants of the evidence lines.
usage: mutkill.py <codebase> <n> [per_behaviour=6]"""
import asyncio, collections, json, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from studybench.practice import mutation
from studybench.train import study_work

async def main(name, n, per):
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/runs/study/{name}/questions.jsonl")}
    rows = [json.loads(l) for l in open(f"{ROOT}/runs/study/{name}/worked.jsonl")]
    rows = random.Random(3).sample([r for r in rows if r["runs"]], n)
    gate, out = asyncio.Semaphore(6), []
    async def one(r):
        q = qs[r["id"]]
        nodes = [{"path": e["path"], "start": e["start"], "end": e["end"], "qual": ""} for e in q["evidence"]]
        async with gate:
            t0 = time.time()
            v = await mutation.verify(name, r["program"], nodes, f"{r['id']}:{r['sample']}", 5.0, per, stop_first=True)
        tier = "caught at a check" if v["verified"] else "changed, not at a check" if any(mutation.changed(t) for t in v["tried"]) \
            else "no mutant of the evidence run" if not v["tried"] else "unaffected"
        out.append((tier, v["candidates"], len(v["tried"]), round(time.time() - t0), bool(v.get("never_runs"))))
    await asyncio.gather(*(one(r) for r in rows))
    c = collections.Counter(o[0] for o in out)
    print(name, n, "programs:", {k: f"{v} ({v / n:.0%})" for k, v in c.most_common()})
    print("mutant candidates per program: mean %.1f; tried mean %.1f; seconds mean %.0f; never runs the evidence lines: %d" % (
        sum(o[1] for o in out) / n, sum(o[2] for o in out) / n, sum(o[3] for o in out) / n, sum(o[4] for o in out)))
asyncio.run(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 6))
