"""Arms compared under the interim judge (Inkling 2 Mini), on the answers it graded, until Terra regrades them.

usage: python -m studybench.experiments.inkling_compare --arm "no study=runs/dev-base-e90,runs/devb-base-e90" \
           --arm "arm A=runs/dev-recite-f2a-e90,runs/dev-b-recite-f2a-e90" ... [--reference "no study"] [--codebase commerce]

The references were graded by Inkling on rollout 0 only (runs/validate/calibrate-inkling.sh), so every arm is read
on rollout 0 of each question ("r0"); an arm graded on every rollout is also read as its mean over rollouts ("all":
less noise on its side, same questions, set against the other arm's rollout 0). Per budget: accuracy @ cost; each
arm minus the reference, paired by question, with 95% bootstrap intervals; and E2 of the (direct, k5) curve with
the same pairing. Rules (NOTES.md, calibration): never set an Inkling number against a Terra one; a gap of three
points or less is unresolved; Terra regrades before anything counts.
"""
import argparse
import random
import statistics
from collections import defaultdict

from ..config import INKLING_JUDGE, ROOT
from ..expertise import expertise
from ..judges import judge_dirname
from ..report import cost, load

BUDGETS = ("direct", "k5")


def graded(runs: list[str], codebase: str) -> dict:
    """(budget, question) -> {rollout: (score, 0-100; cost)} for the no-study condition (a studied adapter's too)."""
    out = defaultdict(dict)
    for run in runs:
        for r in load(ROOT / run, ROOT / run / "grades" / judge_dirname(INKLING_JUDGE)):
            if r["score"] is not None and r["condition"] == "nostudy" and r["codebase"] == codebase:
                out[r["budget"], r["question_id"]][r["rollout"]] = (r["score"], cost(r))
    return out


def read(cell: dict, mode: str) -> tuple[float, float]:
    """(score, cost) of one question: rollout 0, or the mean over every graded rollout."""
    xs = [cell[0]] if mode == "r0" else list(cell.values())
    return statistics.fmean(s for s, _ in xs), statistics.fmean(c for _, c in xs)


def e2(data: dict, questions: list[str], mode: str) -> float:
    return expertise([(statistics.fmean(read(data[b, q], mode)[1] for q in questions),
                       statistics.fmean(read(data[b, q], mode)[0] for q in questions)) for b in BUDGETS])


def interval(xs: list[float]) -> tuple[float, float]:
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help='"name=run,run"')
    p.add_argument("--reference", help="the arm every other is set against (default: the first)")
    p.add_argument("--codebase", default="commerce")
    p.add_argument("--boots", type=int, default=2000)
    a = p.parse_args()
    arms = {s.partition("=")[0]: graded(s.partition("=")[2].split(","), a.codebase) for s in a.arm}
    ref = a.reference or next(iter(arms))
    modes = {name: ("r0", "all") if any(len(c) > 1 for c in d.values()) else ("r0",) for name, d in arms.items()}
    # questions every arm answered at both budgets, rollout 0 graded
    qs = sorted(set.intersection(*({q for (b, q), c in d.items() if 0 in c and all(
        0 in d.get((x, q), {}) for x in BUDGETS)} for d in arms.values())))
    print(f"{a.codebase}: {len(qs)} questions graded by Inkling on rollout 0 for every arm, at both budgets\n")
    print("| arm | read | direct | k5 | E2 |\n|---|---|--:|--:|--:|")
    for name, d in arms.items():
        for mode in modes[name]:
            cells = [f"{statistics.fmean(read(d[b, q], mode)[0] for q in qs):.1f}% @ "
                     f"{statistics.fmean(read(d[b, q], mode)[1] for q in qs):,.0f}" for b in BUDGETS]
            print(f"| {name} | {mode} | {cells[0]} | {cells[1]} | {e2(d, qs, mode):.2f} |")
    rng = random.Random(0)
    samples = [rng.choices(qs, k=len(qs)) for _ in range(a.boots)]
    print(f"\n| arm minus {ref} (its rollout 0) | read | direct | k5 | E2 |\n|---|---|--:|--:|--:|")
    for name, d in arms.items():
        if name == ref:
            continue
        for mode in modes[name]:
            cells = []
            for b in BUDGETS:
                diff = {q: read(d[b, q], mode)[0] - read(arms[ref][b, q], "r0")[0] for q in qs}
                lo, hi = interval([statistics.fmean(diff[q] for q in s) for s in samples])
                cells.append(f"{statistics.fmean(diff.values()):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            lo, hi = interval([e2(d, s, mode) - e2(arms[ref], s, "r0") for s in samples])
            cells.append(f"{e2(d, qs, mode) - e2(arms[ref], qs, 'r0'):+.2f} [{lo:+.2f}, {hi:+.2f}]")
            print(f"| {name} | {mode} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
