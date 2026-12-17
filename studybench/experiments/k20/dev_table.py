"""The development sets as a three-budget table: accuracy @ cost closed book, at five calls and at twenty, E2, E3.

usage: python -m studybench.experiments.k20.dev_table --arm "NAME=runs/a:nostudy,runs/b:nostudy" ...
           [--method NAME ...] [--reference NAME ...] [--budgets direct,k5,k20] [--boots 4000] [--out FILE.json]
-> exam_table's table (per codebase and over them: accuracy @ cost, expertise with intervals over questions, each
   method's paired differences from each reference, the gains from five calls to twenty) for systems named here

An arm is one system: every `run:condition` it lists gives the budgets that run holds, and runs of the two
development sets are joined (their questions have different ids), so a codebase's cell is all its development
questions. Reads trials and Terra's grades; answers nothing and grades nothing. By default the first arms are the
references and the last is the method.
"""
import argparse
import json

from ...config import JUDGE
from ...frontier import points
from ..staged.exam_table import show, table


def cells(arm: list[tuple[str, str]], budgets: tuple[str, ...]) -> dict:
    """codebase -> budget -> question -> [(score, cost) per rollout], over the arm's runs."""
    out = {}
    for run, condition in arm:
        for cb, by_run in points([(run, condition)], JUDGE).items():
            for (_, budget), by_question in by_run.items():
                if budget in budgets:
                    out.setdefault(cb, {}).setdefault(budget, {}).update(by_question)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, metavar="NAME=run:condition,...")
    p.add_argument("--method", action="append", default=[])
    p.add_argument("--reference", action="append", default=[])
    p.add_argument("--budgets", default="direct,k5,k20")
    p.add_argument("--codebases", default="commerce,openbot")
    p.add_argument("--boots", type=int, default=4000)
    p.add_argument("--out", default="")
    a = p.parse_args()
    budgets, names = tuple(a.budgets.split(",")), tuple(a.codebases.split(","))
    arms = dict(item.split("=", 1) for item in a.arm)
    data = {name: cells([tuple(r.rsplit(":", 1)) for r in runs.split(",")], budgets) for name, runs in arms.items()}
    methods = tuple(a.method) or (list(arms)[-1],)
    references = tuple(a.reference) or tuple(n for n in arms if n not in methods)
    result = table(data, names, budgets, methods, references, a.boots)
    print(show(result))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
