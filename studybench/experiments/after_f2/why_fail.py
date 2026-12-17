"""Diagnostic: what stops the programs of an adapter's dev answers from running. usage: why_fail.py <codebase> <run>"""
import asyncio, glob, json, re, statistics, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from studybench.train import study_exam
async def main(name, run):
    gate = asyncio.Semaphore(12); rows = []
    async def one(f):
        t = json.load(open(f))
        g = ROOT / "runs" / run / "grades" / "codex_gpt-6.1-terra" / name / "nostudy" / "k5" / Path(f).name
        async with gate:
            p = await study_exam.fault(name, t["answer"]) if t["answer"].strip() else "no answer"
        rows.append((p, json.load(open(g))["score"] if g.exists() else None, Path(f).name))
    await asyncio.gather(*(one(f) for f in sorted(glob.glob(str(ROOT / "runs" / run / "trials" / name / "nostudy" / "k5" / "*.json")))))
    kinds = collections.defaultdict(list)
    for p, s, f in rows:
        if p.startswith("exit"):
            lines = [l for l in p.splitlines() if l.strip()]
            m = next((re.match(r"(\w+(\.\w+)*(Error|Exception|Violation|Exit)\w*)", l) for l in reversed(lines) if re.match(r"(\w+(\.\w+)*(Error|Exception|Violation|Exit)\w*)", l)), None)
            k = m.group(1).split(".")[-1] if m else "other: " + lines[-1][:60]
        else:
            k = "rule: " + p[:50] if p else "RUNS"
        kinds[k].append((s, f, p))
    for k, v in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        sc = [s for s, _, _ in v if s is not None]
        print(f"{len(v):4d}  {statistics.fmean(sc) if sc else float('nan'):5.1f}  {k}")
    json.dump({k: [(s, f, p[-700:]) for s, f, p in v] for k, v in kinds.items()}, open(ROOT / "runs" / "validate" / "probes" / f"why-{run}-{name}.json", "w"), indent=1)
asyncio.run(main(sys.argv[1], sys.argv[2]))
