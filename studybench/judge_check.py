"""Calibrate a judge: gold answers should score ~100, another question's gold answer ~0.

usage: python -m studybench.judge_check [questions per codebase, default 10] [judge spec]
The mismatched answer is the gold answer of a different question on the same topic, so it is
fluent, code-grounded and on-topic, but answers the wrong question.
"""
import asyncio
import json
import statistics
import sys

from .config import CODEBASES, JUDGE, TESTSET_DIR
from .grade import grade
from .judges import make_judge


async def main(n: int, spec: str):
    judge = make_judge(spec, concurrency=64)
    jobs = []
    for name, cb in CODEBASES.items():
        qs = [json.loads(line) for line in open(TESTSET_DIR / f"{name}.jsonl")]
        for q in qs[:n]:
            other = next(o for o in qs if o["topic"] == q["topic"] and o["id"] != q["id"])
            jobs.append((name, "gold", grade(judge, cb, q, q["gold_answer"])))
            jobs.append((name, "mismatched", grade(judge, cb, q, other["gold_answer"])))
    scores = await asyncio.gather(*(job for *_, job in jobs))
    print(f"judge: {spec}\n{'codebase':9s} {'gold':>12s} {'mismatched':>12s}")
    for name in CODEBASES:
        cells = []
        for kind in ("gold", "mismatched"):
            v = [g["score"] for (cb, k, _), g in zip(jobs, scores) if cb == name and k == kind]
            cells.append(f"{statistics.fmean(v):6.1f} ±{statistics.stdev(v):4.1f}")
        print(f"{name:9s} " + " ".join(cells))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 10,
                     sys.argv[2] if len(sys.argv) > 2 else JUDGE))
