"""Diagnostic (development sets only): does "the answer's program runs" go with the judge's score?
usage: runs_vs_grade.py <codebase> <run dir> [budget]  -> a cached jsonl beside this script and a summary."""
import asyncio, glob, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from studybench.train import study_exam, search_probe

async def main(name, run, budget):
    out = ROOT / "runs" / "validate" / "probes" / f"runs-{run}-{name}-{budget}.jsonl"
    done = {json.loads(l)["trial"]: json.loads(l) for l in open(out)} if out.exists() else {}
    devs = {}
    for d in ("a", "b"):
        for l in open(ROOT / "devsets" / d / f"{name}.jsonl"):
            q = json.loads(l); devs[q["id"]] = q
    gate = asyncio.Semaphore(12)
    files = sorted(glob.glob(str(ROOT / "runs" / run / "trials" / name / "nostudy" / budget / "*.json")))
    async def one(f):
        key = Path(f).name
        if key in done: return
        t = json.load(open(f))
        g = ROOT / "runs" / run / "grades" / "codex_gpt-6.1-terra" / name / "nostudy" / budget / key
        if not g.exists(): return
        score = json.load(open(g))["score"]
        async with gate:
            problem = await study_exam.fault(name, t["answer"]) if t["answer"].strip() else "no answer"
        q = devs[t["question_id"]]
        ev = q["evidence"] if isinstance(q["evidence"], list) else eval(q["evidence"])
        spans = [(e["path"], e["start_line"], e["end_line"]) for e in ev]
        reads = [r for m in t["messages"] if m["role"] == "assistant" and m.get("tool_calls") for r in search_probe.requested(m)]
        share = search_probe.shown(spans, reads)[1] / len(spans)
        row = {"trial": key, "score": score, "runs": not problem, "problem": problem[:200], "share": share,
               "cost": t["input_tokens"] / 6 + t["output_tokens"]}
        done[key] = row
        with open(out, "a") as fh: fh.write(json.dumps(row) + "\n")
    await asyncio.gather(*(one(f) for f in files))
    rows = list(done.values())
    print(f"{run} {name} {budget}: {len(rows)} trials, runs {statistics.fmean(r['runs'] for r in rows):.0%}, score {statistics.fmean(r['score'] for r in rows):.1f}")
    for label, rs in (("runs", [r for r in rows if r["runs"]]), ("does not", [r for r in rows if not r["runs"]])):
        if rs: print(f"  {label:9s} n={len(rs):4d} score {statistics.fmean(r['score'] for r in rs):5.1f}  evidence shown {statistics.fmean(r['share'] for r in rs):.0%}")
    for lo, hi in ((0, 0.01), (0.01, 0.5), (0.5, 0.999), (0.999, 2)):
        b = [r for r in rows if lo <= r["share"] < hi]
        if b:
            a_, n_ = [r["score"] for r in b if r["runs"]], [r["score"] for r in b if not r["runs"]]
            print(f"  evidence {lo:.2f}-{hi:.2f}: n={len(b):3d}  runs {len(a_):3d} -> {statistics.fmean(a_) if a_ else float('nan'):5.1f}   does not {len(n_):3d} -> {statistics.fmean(n_) if n_ else float('nan'):5.1f}")
    kinds = {}
    for r in rows:
        if not r["runs"]:
            k = r["problem"].split(":")[0][:60]
            kinds.setdefault(k, []).append(r["score"])
    for k, v in sorted(kinds.items(), key=lambda kv: -len(kv[1]))[:8]:
        print(f"    {len(v):4d}  {statistics.fmean(v):5.1f}  {k}")
asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "k5"))
