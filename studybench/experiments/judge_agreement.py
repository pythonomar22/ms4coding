"""Two judges on the same answers: does the interim judge (Inkling 2 Mini) rank systems as the judge of record (Terra)?

usage: python -m studybench.experiments.judge_agreement --arm "no study=runs/dev-base-e90,runs/devb-base-e90" \
           --arm "f2=runs/dev-f2-e90,runs/dev-b-f2-e90" ... [--a codex:gpt-6.1-terra] [--b tinker:...]

Only answers graded by both judges count (runs/validate/calibrate-inkling.sh grades rollout 0 of each question).
Prints, per arm and budget: answers, mean score under each judge, their difference and correlation; then each arm
minus every other on the questions both answered, under each judge, with 95% bootstrap intervals over questions.
The second table is the one that matters: recipes are chosen by differences, not by levels.
"""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from ..config import INKLING_JUDGE, ROOT
from ..judges import judge_dirname


def scores(runs: list[str], a: str, b: str) -> dict[tuple, tuple[float, float]]:
    """(codebase, budget, question) -> (judge a's score, judge b's) for every answer both graded (a question's first
    rollout graded by both)."""
    out = {}
    for run in runs:
        ga, gb = ROOT / run / "grades" / judge_dirname(a), ROOT / run / "grades" / judge_dirname(b)
        for path in gb.rglob("*.json"):
            rel = path.relative_to(gb)
            if rel.parts[1] not in ("nostudy", "cheatsheet") or not (ga / rel).exists():
                continue
            cb, condition, budget, name = rel.parts
            if condition != "nostudy":
                continue
            out[cb, budget, name.rsplit("__r", 1)[0]] = (json.loads((ga / rel).read_text())["score"],
                                                          json.loads(path.read_text())["score"])
    return out


def interval(xs: list[float], boots: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(boots))
    return means[int(0.025 * boots)], means[int(0.975 * boots) - 1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help='"name=run,run"')
    p.add_argument("--a", default="codex:gpt-6.1-terra", help="the judge of record")
    p.add_argument("--b", default=INKLING_JUDGE, help="the interim judge")
    args = p.parse_args()
    arms = {spec.partition("=")[0]: scores(spec.partition("=")[2].split(","), args.a, args.b) for spec in args.arm}
    print(f"| arm | budget | answers | {args.a} | {args.b} | b minus a | correlation |\n|---|---|--:|--:|--:|--:|--:|")
    for name, s in arms.items():
        for budget in ("direct", "k5"):
            pairs = [v for k, v in s.items() if k[1] == budget]
            if len(pairs) > 2:
                xa, xb = [x for x, _ in pairs], [y for _, y in pairs]
                print(f"| {name} | {budget} | {len(pairs)} | {statistics.fmean(xa):.1f} | {statistics.fmean(xb):.1f} | "
                      f"{statistics.fmean(xb) - statistics.fmean(xa):+.1f} | {statistics.correlation(xa, xb):.2f} |")
    print(f"\n| arm minus arm | budget | questions | under {args.a} | under {args.b} |\n|---|---|--:|--:|--:|")
    names = list(arms)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            for budget in ("direct", "k5"):
                common = [k for k in arms[x] if k[1] == budget and k in arms[y]]
                if len(common) < 10:
                    continue
                da = [arms[x][k][0] - arms[y][k][0] for k in common]
                db = [arms[x][k][1] - arms[y][k][1] for k in common]
                ia, ib = interval(da), interval(db)
                print(f"| {x} minus {y} | {budget} | {len(common)} | {statistics.fmean(da):+.1f} [{ia[0]:+.1f}, {ia[1]:+.1f}] | "
                      f"{statistics.fmean(db):+.1f} [{ib[0]:+.1f}, {ib[1]:+.1f}] |")


if __name__ == "__main__":
    main()
