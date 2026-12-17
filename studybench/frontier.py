"""Compare systems on expertise when each may be run at several inference settings.

usage: python -m studybench.frontier --arm "no study=runs/a:nostudy,runs/b:nostudy" --arm "studied=runs/c:nostudy" ...
           [--versus studied] [--codebases a,b] [--judge codex:gpt-6.1-terra] [--boots 2000] [--out FILE.json] [--strict]

An arm is one system; each `run:condition` it lists adds that run's budgets as points of the system's accuracy-cost
curve (a run is one reasoning effort, so listing several efforts lets the system use its best one at every cost).
Expertise is the paper's weighted area under the best accuracy reached at or below each cost (expertise.py), per
codebase, then averaged over codebases. Every arm must have answered the same questions. Intervals are 95%
bootstrap intervals over questions (all rollouts of a question stay together); differences are paired (the same
resampled questions for both arms): every arm minus the first, and each --versus arm minus every other arm.
A trial that failed to generate leaves a question with fewer rollouts: the table says how many are missing in which
cell, and --strict refuses to compare. With several efforts joined, an arm's curve takes the best of noisy points
measured on the same questions: choose efforts on development questions before reading an exam this way.
"""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .config import JUDGE, ROOT
from .expertise import expertise
from .judges import judge_dirname
from .report import cost, load


def points(arm: list[tuple[str, str]], judge: str, only: tuple[str, ...] = ()) -> dict:
    """codebase -> (run, budget) -> question -> [(score, cost) per rollout] (`only`: these codebases)."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for run, condition in arm:
        run_dir = ROOT / run
        for r in load(run_dir, run_dir / "grades" / judge_dirname(judge)):
            if r["condition"] == condition and (not only or r["codebase"] in only):
                if r["score"] is None:
                    raise ValueError(f"ungraded trial in {run}: grade the run first")
                out[r["codebase"]][run, r["budget"]][r["question_id"]].append((r["score"], cost(r)))
    return out


def curve(cells: dict, questions: list[str]) -> list[tuple[float, float]]:
    """One (mean cost, mean score) per point over the given questions (with repeats, for the bootstrap)."""
    out = []
    for by_question in cells.values():
        rows = [x for q in questions for x in by_question[q]]
        out.append((statistics.fmean(c for _, c in rows), statistics.fmean(s for s, _ in rows)))
    return out


def interval(values: list[float]) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def compare(arms: dict[str, list[tuple[str, str]]], judge: str, boots: int, versus: tuple[str, ...] = (),
            only: tuple[str, ...] = ()) -> dict:
    data = {name: points(arm, judge, only) for name, arm in arms.items()}
    first, rng = next(iter(arms)), random.Random(0)
    codebases = sorted(set.intersection(*(set(d) for d in data.values())))
    result = {"judge": judge, "arms": {k: [f"{r}:{c}" for r, c in v] for k, v in arms.items()}, "codebases": {},
              "missing": [], "versus": {}}
    draws = {name: [0.0] * boots for name in arms}  # mean over codebases, per bootstrap draw
    boot = {}                                       # (arm, codebase) -> expertise per bootstrap draw
    for cb in codebases:
        questions = sorted(next(iter(data[first][cb].values())))
        for name in arms:
            for (run, budget), by_question in data[name][cb].items():
                if sorted(by_question) != questions:
                    raise ValueError(f"{name} {run} {budget} answered different {cb} questions")
                full = max(map(len, by_question.values()))
                if short := sum(full - len(v) for v in by_question.values()):
                    result["missing"].append(f"{short} of {full * len(questions)} trials missing: {cb} {run} {budget} ({name})")
        samples = [rng.choices(questions, k=len(questions)) for _ in range(boots)]
        entry = {"questions": len(questions), "arms": {}}
        for name in arms:
            cells = data[name][cb]
            boot[name, cb] = [expertise(curve(cells, s)) for s in samples]
            for i, v in enumerate(boot[name, cb]):
                draws[name][i] += v / len(codebases)
            entry["arms"][name] = {
                "expertise": expertise(curve(cells, questions)), "interval": interval(boot[name, cb]),
                "points": {f"{run} {budget}": {"accuracy": acc, "cost": c} for (run, budget), (c, acc)
                           in zip(cells, curve(cells, questions))}}
        result["codebases"][cb] = entry

    def minus(a: str, b: str) -> dict:
        """Arm a minus arm b: per codebase and on average, each (difference, low, high)."""
        e = {cb: result["codebases"][cb]["arms"] for cb in codebases}
        out = {cb: (e[cb][a]["expertise"] - e[cb][b]["expertise"],
                    *interval([x - y for x, y in zip(boot[a, cb], boot[b, cb])])) for cb in codebases}
        out["mean"] = (statistics.fmean(out[cb][0] for cb in codebases),
                       *interval([x - y for x, y in zip(draws[a], draws[b])]))
        return out

    result["mean"] = {name: {
        "expertise": statistics.fmean(result["codebases"][cb]["arms"][name]["expertise"] for cb in codebases),
        "interval": interval(draws[name]), "minus_first": minus(name, first)["mean"]} for name in arms}
    result["versus"] = {a: {b: minus(a, b) for b in arms if b != a} for a in versus}
    return result


def table(result: dict) -> str:
    first = next(iter(result["arms"]))
    lines = []
    for cb, entry in result["codebases"].items():
        lines += [f"\n## {cb} ({entry['questions']} questions)", "", "| arm | point | accuracy | cost |", "|---|---|--:|--:|"]
        for name, a in entry["arms"].items():
            lines += [f"| {name} | {p} | {v['accuracy']:.1f} | {v['cost']:,.0f} |" for p, v in a["points"].items()]
    lines += ["", "## Expertise", "", "| arm | " + " | ".join(result["codebases"]) + f" | mean | minus {first} (mean) |",
              "|---|" + "--:|" * (len(result["codebases"]) + 2)]
    for name in result["arms"]:
        cells = [f"{e['arms'][name]['expertise']:.2f} [{e['arms'][name]['interval'][0]:.2f}, {e['arms'][name]['interval'][1]:.2f}]"
                 for e in result["codebases"].values()]
        m = result["mean"][name]
        d, lo, hi = m["minus_first"]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {m['expertise']:.2f} | "
                     + ("" if name == first else f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]") + " |")
    for a, others in result["versus"].items():
        lines += ["", f"## {a} minus each other arm (paired)", "", "| minus | " + " | ".join(result["codebases"]) + " | mean |",
                  "|---|" + "--:|" * (len(result["codebases"]) + 1)]
        lines += [f"| {b} | " + " | ".join(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for d, lo, hi in diff.values()) + " |"
                  for b, diff in others.items()]
    if result["missing"]:
        lines += ["", "Incomplete cells (their means are over the trials present):"] + [f"- {m}" for m in result["missing"]]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help='"name=run:condition,run:condition,..."')
    p.add_argument("--judge", default=JUDGE)
    p.add_argument("--boots", type=int, default=2000)
    p.add_argument("--out", type=Path, help="also write the full result as JSON")
    p.add_argument("--versus", action="append", default=[], help="an arm to compare with every other arm (repeatable)")
    p.add_argument("--strict", action="store_true", help="refuse to compare when any trial is missing")
    p.add_argument("--codebases", type=lambda s: tuple(s.split(",")), default=(),
                   help="compare on these codebases only (a run still being answered for the others)")
    a = p.parse_args()
    arms = {}
    for spec in a.arm:
        name, _, runs = spec.partition("=")
        arms[name] = [tuple(item.rsplit(":", 1)) for item in runs.split(",")]
    result = compare(arms, a.judge, a.boots, tuple(a.versus), a.codebases)
    if a.strict and result["missing"]:
        raise SystemExit("\n".join(result["missing"]))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1))
    print(table(result))
