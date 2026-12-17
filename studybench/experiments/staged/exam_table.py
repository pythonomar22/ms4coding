"""The exam looks as tables: the studied systems beside no study and the cheatsheet, per codebase and over them.

usage: python -m studybench.experiments.staged.exam_table [--k20 | --long | --original] [--codebases commerce,openbot,dspy,openclaw]
           [--generated] [--boots 4000] [--out FILE.json]
-> per codebase, each system's accuracy @ cost at each budget and its expertise with a 95% interval over
   questions, then each method's paired differences from the references; last, over the codebases together:
   accuracy over all their questions, expertise as the mean of the codebases', and the same differences.

Without --k20 (exam look 10): recitation and the recipe beside no study, the cheatsheet and study-f2, closed book
and at five calls, E2. With --k20 (exam look 11): the recipe beside no study and the cheatsheet at the three
budgets, the 20-call trials read from their own runs (the paid id); E2 is the expertise of the first two points
and E3 of the three, and each system's gain from five calls to twenty is given with the recipe's gain less each
baseline's. With --long (exam look 12): the same table with the recipe whose teacher's rows are written at five and
at twenty calls beside it, its differences taken from the two baselines and from the recipe. With --original: the
questions the paper's authors released (testsets/original: DSPy 30, OpenClaw 20; runs/orig-*), a table of its own:
no study, the cheatsheet and that recipe's adapters at the three budgets. With --generated a trial costs the
tokens it generated and nothing for those it read, as the paper's Table 1 counts (ours: input / 6 + output).

Reads the exam runs' trials and Terra's grades (runs/test-*-e90); it answers nothing and grades nothing. The
intervals are bootstrap intervals over questions, a question's rollouts kept together, the questions of each
codebase resampled within it; a difference resamples the same questions for both sides. A system with no graded
answers at some budget of a codebase is left out of that codebase and of the summary over codebases.
"""
import argparse
import json
import random
import statistics

from ... import report
from ...config import JUDGE
from ...expertise import expertise
from ...frontier import interval, points

FIRST, LAST = ("direct", "k5"), ("k20",)  # the budgets a run holds: the free id's runs, and the paid id's 20-call runs
RUNS = {"no study": [("runs/test-base-e90", "nostudy", FIRST), ("runs/test-base-k20-e90", "nostudy", LAST)],
        "cheatsheet": [("runs/test-base-e90", "cheatsheet", FIRST), ("runs/test-base-k20-e90", "cheatsheet", LAST)],
        "study-f2": [("runs/test-f2-e90", "nostudy", FIRST)],
        "recitation": [("runs/test-recite-e90", "nostudy", FIRST)],
        "the recipe": [("runs/test-recipe-e90", "nostudy", FIRST), ("runs/test-recipe-k20-e90", "nostudy", LAST)],
        "recipe, long rows": [("runs/test-long-e90", "nostudy", FIRST), ("runs/test-long-k20-e90", "nostudy", LAST)]}
ORIGINAL = {"no study": [("runs/orig-base-e90", "nostudy", FIRST), ("runs/orig-base-k20-e90", "nostudy", LAST)],
            "cheatsheet": [("runs/orig-base-e90", "cheatsheet", FIRST), ("runs/orig-base-k20-e90", "cheatsheet", LAST)],
            "recipe, long rows": [("runs/orig-long-e90", "nostudy", FIRST), ("runs/orig-long-k20-e90", "nostudy", LAST)]}
LOOKS = {  # view -> (systems, budgets, methods, references)
    "k5": (("no study", "cheatsheet", "study-f2", "recitation", "the recipe"), ("direct", "k5"),
           ("recitation", "the recipe"), ("no study", "cheatsheet", "study-f2")),
    "k20": (("no study", "cheatsheet", "the recipe"), ("direct", "k5", "k20"), ("the recipe",), ("no study", "cheatsheet")),
    "long": (("no study", "cheatsheet", "the recipe", "recipe, long rows"), ("direct", "k5", "k20"), ("recipe, long rows",),
             ("no study", "cheatsheet", "the recipe")),
    "original": (("no study", "cheatsheet", "recipe, long rows"), ("direct", "k5", "k20"), ("recipe, long rows",),
                 ("no study", "cheatsheet"))}


def cells(systems: tuple[str, ...], budgets: tuple[str, ...], codebases: tuple[str, ...], runs: dict = RUNS) -> dict:
    """system -> codebase -> budget -> question -> [(score, cost) per rollout], over the system's runs."""
    out = {}
    for name in systems:
        out[name] = {}
        for run, condition, holds in runs[name]:
            if not set(holds) & set(budgets):
                continue  # (a run not asked for is not read: its trials may still be ungraded)
            for cb, by_run in points([(run, condition)], JUDGE, codebases).items():
                for (_, budget), by_question in by_run.items():
                    if budget in budgets and budget in holds:
                        out[name].setdefault(cb, {})[budget] = dict(by_question)
    return out


def point(cell: dict, questions: list[str]) -> tuple[float, float]:
    """(mean cost, mean score in points) of a cell over the questions (with repeats, for the bootstrap)."""
    rows = [x for q in questions for x in cell[q]]
    return statistics.fmean(c for _, c in rows), statistics.fmean(s for s, _ in rows)  # (grades are in points)


def score(cell: dict, questions: list[str]) -> float:
    return point(cell, questions)[1]


def table(data: dict, codebases: tuple[str, ...], budgets: tuple[str, ...], methods: tuple[str, ...],
          references: tuple[str, ...], boots: int = 4000) -> dict:
    rng = random.Random(0)
    systems = tuple(data)
    have = {cb: [a for a in systems if set(budgets) <= set(data[a].get(cb, {}))] for cb in codebases}
    asked = {cb: sorted(set.intersection(*(set(data[a][cb][b]) for a in have[cb] for b in budgets))) if have[cb] else []
             for cb in codebases}
    draws = [{cb: [rng.choice(qs) for _ in qs] for cb, qs in asked.items()} for _ in range(boots)]
    everywhere = [a for a in systems if all(a in have[cb] for cb in codebases)]
    measures = {f"E{k}": budgets[:k] for k in range(2, len(budgets) + 1)}  # E2: the first two points; E3: all three
    steps = list(zip(budgets[1:-1], budgets[2:]))  # the gains read: five calls to twenty (not closed book to five)

    def e(a: str, cb: str, over: tuple[str, ...], qs: list[str]) -> float:
        return expertise([point(data[a][cb][b], qs) for b in over])

    def spread(value) -> tuple[float, float, float]:
        """value(questions by codebase) at the questions asked, and the 95% interval of its bootstrap draws."""
        return (value(asked), *interval([value(d) for d in draws]))

    def values(scope: tuple[str, ...]) -> dict:
        """name -> value(questions by codebase) for a scope of codebases: accuracy pooled over their questions,
        expertise averaged over them."""
        def accuracy(a, b):
            return lambda d: statistics.fmean(s for cb in scope for q in d[cb] for s, _ in data[a][cb][b][q])

        def measure(a, over):
            return lambda d: statistics.fmean(e(a, cb, over, d[cb]) for cb in scope)

        def minus(f, g):
            return lambda d: f(d) - g(d)

        arms = have[scope[0]] if len(scope) == 1 else everywhere
        out = {"arms": {}, "differences": {}, "gains": {}}
        for a in arms:
            out["arms"][a] = {**{b: accuracy(a, b)(asked) for b in budgets},
                              **{m: spread(measure(a, over)) for m, over in measures.items()}}
            if len(scope) == 1:
                out["arms"][a]["cost"] = {b: point(data[a][scope[0]][b], asked[scope[0]])[0] for b in budgets}
                out["arms"][a]["answers"] = {b: sum(map(len, data[a][scope[0]][b].values())) for b in budgets}
            for lo, hi in steps:
                out["gains"][f"{a}, {lo} to {hi}"] = spread(minus(accuracy(a, hi), accuracy(a, lo)))
        for m in methods:
            for ref in references + tuple(x for x in methods if x != m and len(scope) > 1):
                if m in arms and ref in arms:
                    out["differences"][f"{m} minus {ref}"] = {
                        **{b: spread(minus(accuracy(m, b), accuracy(ref, b))) for b in budgets},
                        **{k: spread(minus(measure(m, over), measure(ref, over))) for k, over in measures.items()}}
                    for lo, hi in steps:
                        out["gains"][f"{m}'s gain less {ref}'s, {lo} to {hi}"] = spread(
                            minus(minus(accuracy(m, hi), accuracy(m, lo)), minus(accuracy(ref, hi), accuracy(ref, lo))))
        return out

    return {"budgets": list(budgets), "questions": {cb: len(asked[cb]) for cb in codebases},
            "codebases": {cb: values((cb,)) for cb in codebases if have[cb]},
            "all": values(tuple(codebases)) if everywhere else {"arms": {}, "differences": {}, "gains": {}}}


def show(result: dict) -> str:
    budgets = result["budgets"]
    signed = lambda v: f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
    between = lambda v: f"{v[0]:5.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    lines = []

    def block(title: str, part: dict):
        lines.append(title)
        for a, r in part["arms"].items():
            at = (lambda b: f" @ {r['cost'][b]:7,.0f}") if "cost" in r else (lambda b: "")
            lines.append(f"  {a:11s} " + " | ".join(f"{b} {r[b]:5.1f}%{at(b)}" for b in budgets) + " | " +
                         " | ".join(f"{m} {between(r[m])}" for m in r if m.startswith("E")) +
                         (f"  ({'+'.join(str(r['answers'][b]) for b in budgets)} answers)" if "answers" in r else ""))
        for name, d in part["differences"].items():
            lines.append(f"     {name}: " + "; ".join(f"{k} {signed(v)}" for k, v in d.items()))
        for name, v in part["gains"].items():
            lines.append(f"     gain, {name}: {signed(v)}")

    for cb, part in result["codebases"].items():
        block(f"== {cb} ({result['questions'][cb]} questions)", part)
    if result["all"]["arms"]:
        block(f"== all {len(result['codebases'])} codebases (accuracy over every question; expertise the mean of the codebases')",
              result["all"])
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k20", action="store_true", help="exam look 11: three budgets and E3, for no study, the "
                   "cheatsheet and the recipe")
    p.add_argument("--long", action="store_true", help="exam look 12: the same with the recipe whose teacher's rows "
                   "are written at five and at twenty calls, against the two baselines and the recipe")
    p.add_argument("--original", action="store_true", help="the original StudyBench questions (DSPy 30, OpenClaw "
                   "20), apart from the exams: no study, the cheatsheet and exam look 12's adapters")
    p.add_argument("--codebases", default="", help="default: the four exams' (with --original: dspy,openclaw)")
    p.add_argument("--generated", action="store_true", help="cost as the paper counts it: generated tokens only")
    p.add_argument("--boots", type=int, default=4000)
    p.add_argument("--out", default="", help="also write the numbers to this JSON file")
    a = p.parse_args()
    if a.generated:
        report.INPUT_TOKEN_WEIGHT = 0  # (report.cost reads it at each call: input tokens are then free)
    names = tuple((a.codebases or ("dspy,openclaw" if a.original else "commerce,openbot,dspy,openclaw")).split(","))
    systems, budgets, methods, references = LOOKS["original" if a.original else "long" if a.long else "k20" if a.k20 else "k5"]
    result = table(cells(systems, budgets, names, ORIGINAL if a.original else RUNS), names, budgets, methods, references, a.boots)
    print(show(result))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
