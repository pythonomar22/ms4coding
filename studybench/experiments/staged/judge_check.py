"""Before a reward judged as the exam is (2026-12-04): does Inkling 2 Mini, given the exam's own grader prompt,
order a question's answers as the judge of record does, and does it still at low effort (a fifth of the price)?
Development answers only (privileged: for measuring, never for study).

usage: python -m studybench.experiments.staged.judge_check <codebase> <run dir name> [...] [--budget k5]
           [--efforts 200,900] [--model thinkingmachines/Inkling-2-Mini] [--concurrency 48]
-> runs/validate/probes/judge-<run>-<codebase>-<budget>.jsonl (one row a trial: Terra's score, and the base model's
   under each effort by exam_rl.judged), then for each effort: the two means, their correlation, how pairs of one
   question's answers that Terra separates are ordered, and Terra's score of the answer the base model ranks first.
"""
import argparse
import asyncio
import collections
import glob
import itertools
import json
import statistics
from pathlib import Path

import tinker
from dotenv import load_dotenv

from ...config import ROOT
from ...train import exam_rl

TERRA = "codex_gpt-6.1-terra"


def questions(name: str) -> dict:
    return {(q := json.loads(line))["id"]: q for d in ("a", "b") for line in open(ROOT / "devsets" / d / f"{name}.jsonl")}


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    marker = await tinker.ServiceClient().create_sampling_client(base_model=a.model)
    known, gate = questions(a.codebase), asyncio.Semaphore(a.concurrency)
    efforts = [int(e) for e in a.efforts.split(",")]
    rows = []
    for run in a.runs:
        out = ROOT / "runs" / "validate" / "probes" / f"judge-{run}-{a.codebase}-{a.budget}.jsonl"
        done = {r["trial"]: r for r in map(json.loads, open(out))} if out.exists() else {}

        async def one(f: str, run=run, done=done):
            key, t = Path(f).name, json.load(open(f))
            graded = ROOT / "runs" / run / "grades" / TERRA / a.codebase / "nostudy" / a.budget / key
            if not graded.exists() or not (t.get("answer") or "").strip():
                return
            row = done.setdefault(key, {"trial": key, "question": t["question_id"],
                                        "score": json.load(open(graded))["score"]})
            for effort in efforts:
                if f"exam{effort}" not in row:
                    async with gate:
                        got = await exam_rl.judged(marker, a.codebase, known[t["question_id"]], t["answer"], effort, 0)
                    row[f"exam{effort}"] = None if got is None else 100 * got

        await asyncio.gather(*map(one, sorted(glob.glob(str(ROOT / "runs" / run / "trials" / a.codebase / "nostudy" / a.budget / "*.json")))))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
        rows += [{**r, "run": run} for r in done.values()]
    for effort in efforts:
        got = [r for r in rows if r.get(f"exam{effort}") is not None]
        x, y = [r["score"] for r in got], [r[f"exam{effort}"] for r in got]
        mx, my = statistics.fmean(x), statistics.fmean(y)
        r = sum((p - mx) * (q - my) for p, q in zip(x, y)) / (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** .5
        print(f"\neffort {effort / 1000}: {len(got)} of {len(rows)} answers judged; Terra {mx:.1f}, the base model {my:.1f}; "
              f"correlation {r:.2f}")
        groups = collections.defaultdict(list)
        for row in got:
            groups[row["run"], row["question"]].append((row["score"], row[f"exam{effort}"]))
        for gap in (10, 30):
            signs = [(a1 - a2) * (c1 - c2) for g in groups.values() for (a1, c1), (a2, c2) in itertools.combinations(g, 2)
                     if abs(a1 - a2) >= gap]
            print(f"  pairs Terra separates by {gap}+: {len(signs)}; ordered the same way {sum(s > 0 for s in signs) / len(signs):.0%}, "
                  f"tied {sum(s == 0 for s in signs) / len(signs):.0%}, reversed {sum(s < 0 for s in signs) / len(signs):.0%}")
        full = [g for g in groups.values() if len(g) >= 3]
        pick = [statistics.fmean(t for t, c in g if c == max(c for _, c in g)) for g in full]
        print(f"  of a question's answers: any one {statistics.fmean(statistics.fmean(t for t, _ in g) for g in full):.1f}, "
              f"the base model's first choice {statistics.fmean(pick):.1f}, Terra's own {statistics.fmean(max(t for t, _ in g) for g in full):.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("runs", nargs="+")
    p.add_argument("--budget", default="k5")
    p.add_argument("--efforts", default="200,900")
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini", help="the judge's model id (the paid one: no pauses)")
    p.add_argument("--concurrency", type=int, default=48)
    asyncio.run(main(p.parse_args()))
