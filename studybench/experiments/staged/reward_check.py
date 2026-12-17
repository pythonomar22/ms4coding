"""Before any policy-gradient training (2026-12-04): does a reward made of what the sandbox checks exactly
(train/reward.py) and of the model's own mark order a question's answers as the judge of record does?
Development answers only (privileged: for measuring, never for study).

usage: python -m studybench.experiments.staged.reward_check <codebase> <run dir name> [<run dir name> ...] [--budget k5]
           [--mark EFFORT ...]
-> runs/validate/probes/reward-<run>-<codebase>-<budget>.jsonl (one row a trial: the rungs, cached; with --mark also
   the stage's own marker at that effort, in thousandths: exam_rl.marked, given the development question's rubric
   statements as the points and its evidence lines), then a summary over all the runs given: each rung's rate and the
   judge's score with and without it, and, within a question, how a reward built from the rungs and from the model's
   own mark follows the judge's score.
"""
import argparse
import asyncio
import glob
import json
import random
import statistics
from pathlib import Path

import tinker
from dotenv import load_dotenv

from ...config import MODEL, ROOT
from ...train import exam_rl, reward

TERRA, INKLING = "codex_gpt-6.1-terra", "tinker_thinkingmachines_Inkling-2-Mini_peft_65536_free"


def questions(name: str) -> dict:
    """Each development question as the stage's marker takes a practice question: its evidence ranges and points."""
    out = {}
    for d in ("a", "b"):
        for line in open(ROOT / "devsets" / d / f"{name}.jsonl"):
            q = json.loads(line)
            ev = q["evidence"] if isinstance(q["evidence"], list) else json.loads(q["evidence"])
            out[q["id"]] = {"question": q["question"], "points": [c["statement"] for c in q["rubric"]],
                            "evidence": [{"path": e["path"], "start": e["start_line"], "end": e["end_line"]} for e in ev]}
    return out


async def rungs(name: str, run: str, budget: str, gate: asyncio.Semaphore, efforts: list[int], marker) -> list[dict]:
    out = ROOT / "runs" / "validate" / "probes" / f"reward-{run}-{name}-{budget}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["trial"]: r for r in map(json.loads, open(out))} if out.exists() else {}
    known, marking = questions(name), asyncio.Semaphore(48)

    async def mark(f: str):
        key, t = Path(f).name, json.load(open(f))
        row = done.get(key)
        for effort in efforts:
            if row is not None and f"mark{effort}" not in row and (t.get("answer") or "").strip():
                async with marking:
                    row[f"mark{effort}"] = await exam_rl.marked(marker, name, known[t["question_id"]], t["answer"], effort, 0)

    async def one(f: str):
        key = Path(f).name
        t = json.load(open(f))
        grade = lambda judge: ROOT / "runs" / run / "grades" / judge / name / "nostudy" / budget / key  # noqa: E731
        if key in done or not grade(TERRA).exists():
            return
        async with gate:
            got = await reward.checks(name, t.get("answer") or "", known[t["question_id"]]["evidence"])
        row = {"trial": key, "question": t["question_id"], "score": json.load(open(grade(TERRA)))["score"],
               "own": json.load(open(grade(INKLING)))["score"] if grade(INKLING).exists() else None,
               "cost": t["input_tokens"] / 6 + t["output_tokens"], **got}
        done[key] = row
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    files = sorted(glob.glob(str(ROOT / "runs" / run / "trials" / name / "nostudy" / budget / "*.json")))
    await asyncio.gather(*map(one, files))
    if efforts:
        await asyncio.gather(*map(mark, files))
        out.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
    return list(done.values())


def within(rows: list[dict], value) -> tuple[float, float, float, float]:
    """Within a question: (the judge's mean score of the answer `value` ranks highest, of a random answer, of the
    judge's own best; the share of pairs the judge scores 10 points or more apart that `value` orders the same way,
    ties counting half)."""
    by = {}
    for r in rows:
        by.setdefault(r["question"], []).append(r)
    rng, top, mean, best, agree, pairs = random.Random(0), [], [], [], 0.0, 0
    for group in by.values():
        if len(group) < 2:
            continue
        high = max(map(value, group))
        top.append(statistics.fmean(r["score"] for r in group if value(r) == high))
        mean.append(statistics.fmean(r["score"] for r in group))
        best.append(max(r["score"] for r in group))
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if abs(a["score"] - b["score"]) >= 10:
                    pairs += 1
                    d = (value(a) - value(b)) * (a["score"] - b["score"])
                    agree += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
    _ = rng
    if not top:
        return 0.0, 0.0, 0.0, 0.0
    return statistics.fmean(top), statistics.fmean(mean), statistics.fmean(best), agree / max(1, pairs)


async def main(a) -> None:
    gate, marker = asyncio.Semaphore(a.concurrency), None
    if a.mark:
        load_dotenv(ROOT / ".env")
        marker = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    rows = [r for run in a.runs for r in await rungs(a.codebase, run, a.budget, gate, a.mark, marker)]
    print(f"{a.codebase} {a.budget}: {len(rows)} trials of {', '.join(a.runs)}; judge's mean {statistics.fmean(r['score'] for r in rows):.1f}")
    for rung in reward.RUNGS:
        yes, no = [r["score"] for r in rows if r[rung]], [r["score"] for r in rows if not r[rung]]
        print(f"  {rung:8s} {len(yes) / len(rows):5.0%}   judge's score with it {statistics.fmean(yes) if yes else 0:5.1f}, without {statistics.fmean(no) if no else 0:5.1f}")
    views = {"the ladder alone": (rows, lambda r: reward.ladder(r)),
             "runs alone": (rows, lambda r: float(r["runs"])),
             "imports alone": (rows, lambda r: float(r["imports"]))}
    for effort in sorted({int(k[4:]) for r in rows for k in r if k.startswith("mark")}):
        key = f"mark{effort}"
        marked = [r for r in rows if r.get(key) is not None]
        print(f"  marker at effort {effort / 1000}: {len(marked)} of {len(rows)} answers marked; mean mark "
              f"{statistics.fmean(r[key] for r in marked):.3f}; correlation with the judge over all answers "
              f"{statistics.correlation([r[key] for r in marked], [r['score'] for r in marked]):.2f}")
        views[f"mark@{effort / 1000} alone"] = (marked, lambda r, key=key: r[key])
        for w in (0.25, 0.5, 1.0, 2.0):
            views[f"mark@{effort / 1000} + {w} ladder"] = (marked, lambda r, key=key, w=w: r[key] + w * reward.ladder(r))
    print("  within a question: the judge's score of the answer ranked highest / of a random one / of the judge's best; pairs ordered as the judge")
    for label, (rs, value) in views.items():
        if rs:
            top, mean, best, agree = within(rs, value)
            print(f"  {label:24s} {top:5.1f} / {mean:5.1f} / {best:5.1f};  {agree:.0%}   ({len(rs)} trials)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("runs", nargs="+")
    p.add_argument("--budget", default="k5")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--mark", type=int, nargs="*", default=[], help="also mark with the stage's marker at these efforts "
                   "(thousandths), e.g. --mark 200 900")
    asyncio.run(main(p.parse_args()))
