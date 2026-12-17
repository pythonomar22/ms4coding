"""Recipes compared over every development set, codebase and training seed at once: the ruler for choosing one.

usage: python -m studybench.pooled --arm "f2=runs/dev-f2-e90,runs/dev-b-f2-e90;runs/dev-f2s-e90,runs/dev-b-f2s-e90" \
           --arm "recitation=...;..." [--reference f2] [--baselines nostudy=runs/dev-base-e90,runs/devb-base-e90 ...]
           [--judge codex:gpt-6.1-terra] [--boots 2000] [--out FILE.json]

An arm is one recipe: its training seeds separated by ";", each seed the runs that hold its answers (any codebase or
development set; a run's trials are taken whole, condition `nostudy`, or `run:condition`). A cell is one codebase's
one development set (commerce a, commerce b, OpenBot a, OpenBot b). Within a cell a question's score and cost at a
budget are the mean over its rollouts, then over the arm's seeds. Expertise (E2) is computed per cell from the mean
direct and k5 points and averaged over the cells; accuracy and cost are reported per codebase with both sets pooled
(every question weighs the same) and over everything.

Why pooled and by seed (NOTES.md, 2026-11-30): two trainings of one recipe differ per question by 12-14 points of k5
score, so one set of 42 questions cannot see a difference under about 4-5 points; four cells and two seeds can see
about 2. Intervals are 95% bootstrap intervals over questions within each cell (a question's rollouts and seeds stay
together), the same draws for every arm, so differences are paired. They do not cover seed noise beyond the seeds
given: that is why each seed's own pooled numbers are printed beside the mean.

The milestone check (user, 2026-11-30), for every arm but the reference: E2 above the reference's beyond noise (the
paired interval of the difference above zero, and every seed of the arm above the reference's mean), and on each
codebase k5 accuracy at or above every baseline's.
"""
import argparse
import json
import random
import statistics
from collections import defaultdict

from .config import JUDGE, ROOT
from .expertise import expertise
from .judges import judge_dirname
from .report import cost, load

BUDGETS = ("direct", "k5")
SET_OF = {"dev": "a", "dev-b": "b", "dev-c": "c"}


def runs_of(spec: str) -> list[tuple[str, str]]:
    return [tuple(r.rsplit(":", 1)) if ":" in r else (r, "nostudy") for r in spec.split(",") if r]


def seed_cells(runs: list[tuple[str, str]], judge: str) -> dict:
    """(codebase, set) -> budget -> question -> [(score, cost)] for one seed; the models seen per codebase."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for run, condition in runs:
        run_dir = ROOT / run
        exam = {}
        for path in (run_dir / "trials").rglob("*.json"):  # the exam each question belongs to
            trial = json.loads(path.read_text())
            exam[trial["question_id"]] = SET_OF.get(trial.get("exam", "dev"), trial.get("exam"))
        for r in load(run_dir, run_dir / "grades" / judge_dirname(judge)):
            if r["condition"] != condition or r["budget"] not in BUDGETS:
                continue
            if r["score"] is None:
                raise ValueError(f"ungraded trial in {run}: grade the run first")
            out[r["codebase"], exam[r["question_id"]]][r["budget"]][r["question_id"]].append((r["score"], cost(r)))
    return out


def arm_cells(seeds: list[dict]) -> dict:
    """(codebase, set) -> budget -> question -> (score, cost): rollouts averaged, then seeds; and how many seeds."""
    out = defaultdict(lambda: defaultdict(dict))
    for cell in set().union(*seeds):
        for budget in BUDGETS:
            questions = set().union(*(s[cell][budget] for s in seeds if cell in s))
            for q in questions:
                per_seed = [s[cell][budget][q] for s in seeds if cell in s and q in s[cell][budget]]
                out[cell][budget][q] = (statistics.fmean(statistics.fmean(x for x, _ in v) for v in per_seed),
                                        statistics.fmean(statistics.fmean(c for _, c in v) for v in per_seed))
    return out


def point(cells: dict, budget: str, questions: list[tuple]) -> tuple[float, float]:
    """(mean score, mean cost) at a budget over (cell, question) pairs."""
    rows = [cells[cell][budget][q] for cell, q in questions]
    return statistics.fmean(s for s, _ in rows), statistics.fmean(c for _, c in rows)


def summary(cells: dict, sample: dict) -> dict:
    """For one draw of questions (cell -> questions): E2 per cell, its mean per codebase and over cells, and
    accuracy @ cost per codebase (sets pooled) and over everything."""
    cell_e2 = {cell: expertise([(c, s) for s, c in (point(cells, b, [(cell, q) for q in qs]) for b in BUDGETS)])
               for cell, qs in sample.items()}
    e2 = {"mean": statistics.fmean(cell_e2.values())}
    for cb in sorted({cb for cb, _ in sample}):
        e2[cb] = statistics.fmean(v for (c, _), v in cell_e2.items() if c == cb)
    acc = {}
    for scope in sorted({cb for cb, _ in sample}) + ["all"]:
        pairs = [(cell, q) for cell, qs in sample.items() if scope in ("all", cell[0]) for q in qs]
        for b in BUDGETS:
            acc[scope, b] = point(cells, b, pairs)
    return {"cells": cell_e2, "e2": e2, "acc": acc}


def interval(values: list[float]) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def compare(arms: dict[str, list[list[tuple[str, str]]]], judge: str, boots: int, reference: str | None,
            baselines: tuple[str, ...]) -> dict:
    per_seed = {name: [seed_cells(s, judge) for s in seeds] for name, seeds in arms.items()}
    cells = {name: arm_cells(s) for name, s in per_seed.items()}
    shared = sorted(set.intersection(*(set(c) for c in cells.values())))
    questions = {}
    for cell in shared:  # questions every arm answered at both budgets
        qs = set.intersection(*(set(cells[n][cell][b]) for n in cells for b in BUDGETS))
        questions[cell] = sorted(qs)
    rng = random.Random(0)
    draws = [{cell: rng.choices(qs, k=len(qs)) for cell, qs in questions.items()} for _ in range(boots)]
    full = {n: summary(c, questions) for n, c in cells.items()}
    boot = {n: [summary(c, d) for d in draws] for n, c in cells.items()}
    seeds = {}
    for n in cells:
        seeds[n] = []
        for s in per_seed[n]:
            own = arm_cells([s])
            if all(cell in own for cell in questions):
                seeds[n].append(summary(own, {cell: [q for q in qs if all(q in own[cell][b] for b in BUDGETS)]
                                              for cell, qs in questions.items()}))
    result = {"judge": judge, "cells": [f"{cb} {st}" for cb, st in shared],
              "questions": {f"{cb} {st}": len(q) for (cb, st), q in questions.items()},
              "missing": sorted(f"{n}: {cb} {st}" for n in cells for cb, st in set(cells[n]) - set(shared)),
              "arms": {}, "versus": {}}
    scopes = sorted({cb for cb, _ in shared}) + ["all"]
    for n in cells:
        result["arms"][n] = {
            "seeds": len(arms[n]),
            "e2": {k: (v, *interval([b["e2"][k] for b in boot[n]])) for k, v in full[n]["e2"].items()},
            "e2_cells": {f"{cb} {st}": full[n]["cells"][cb, st] for cb, st in shared},
            "points": {f"{scope} {b}": {"accuracy": full[n]["acc"][scope, b][0], "cost": full[n]["acc"][scope, b][1]}
                       for scope in scopes for b in BUDGETS},
            "per_seed": [{"e2": s["e2"]["mean"], "k5": s["acc"]["all", "k5"][0], "direct": s["acc"]["all", "direct"][0]}
                         for s in seeds[n]]}

    def minus(a: str, b: str) -> dict:
        d = {f"e2 {k}": (full[a]["e2"][k] - full[b]["e2"][k],
                         *interval([x["e2"][k] - y["e2"][k] for x, y in zip(boot[a], boot[b])]))
             for k in full[a]["e2"]}
        for scope in scopes:
            for bud in BUDGETS:
                d[f"{bud} {scope}"] = (full[a]["acc"][scope, bud][0] - full[b]["acc"][scope, bud][0],
                                       *interval([x["acc"][scope, bud][0] - y["acc"][scope, bud][0]
                                                  for x, y in zip(boot[a], boot[b])]))
        return d
    for a in cells:
        result["versus"][a] = {b: minus(a, b) for b in cells if b != a}
    if reference:
        result["milestone"] = {}
        for a in cells:
            if a == reference or a in baselines:
                continue
            d = result["versus"][a][reference]["e2 mean"]
            ref_mean = full[reference]["e2"]["mean"]
            above = d[1] > 0 and all(s["e2"] > ref_mean for s in result["arms"][a]["per_seed"])
            k5 = {cb: {b: result["versus"][a][b][f"k5 {cb}"] for b in baselines} for cb in scopes if cb != "all"}
            result["milestone"][a] = {"e2_above_reference": above, "e2_minus_reference": d,
                                      "k5_minus_baselines": k5,
                                      "k5_at_or_above_baselines": all(v[0] >= 0 for cb in k5.values() for v in cb.values())}
    return result


def table(r: dict) -> str:
    lines, scopes = [], sorted({c.split()[0] for c in r["cells"]}) + ["all"]
    lines += [f"Cells: {', '.join(f'{c} ({r['questions'][c]} q)' for c in r['cells'])}; judge {r['judge']}.", "",
              "| arm | seeds | " + " | ".join(f"{s} direct | {s} k5" for s in scopes) + " | E2 (mean of cells) |",
              "|---|--:|" + "--:|" * (2 * len(scopes) + 1)]
    for n, a in r["arms"].items():
        cells = [f"{a['points'][f'{s} {b}']['accuracy']:.1f}% @ {a['points'][f'{s} {b}']['cost']:,.0f}"
                 for s in scopes for b in BUDGETS]
        e = a["e2"]["mean"]
        lines.append(f"| {n} | {a['seeds']} | " + " | ".join(cells) + f" | {e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}] |")
    lines += ["", "| arm | " + " | ".join(r["cells"]) + " | per seed: E2 / k5 / direct (all cells) |",
              "|---|" + "--:|" * (len(r["cells"]) + 1)]
    for n, a in r["arms"].items():
        seeds = "; ".join(f"{s['e2']:.1f} / {s['k5']:.1f} / {s['direct']:.1f}" for s in a["per_seed"])
        lines.append(f"| {n} | " + " | ".join(f"{a['e2_cells'][c]:.2f}" for c in r["cells"]) + f" | {seeds} |")
    for a, others in r["versus"].items():
        if r.get("milestone") is not None and a not in r["milestone"]:
            continue
        lines += ["", f"**{a} minus each other arm (paired):**", "",
                  "| minus | E2 | " + " | ".join(f"k5 {s}" for s in scopes) + " | direct all |",
                  "|---|--:|" + "--:|" * (len(scopes) + 1)]
        for b, d in others.items():
            fmt = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
            lines.append(f"| {b} | {fmt(d['e2 mean'])} | " + " | ".join(fmt(d[f'k5 {s}']) for s in scopes)
                         + f" | {fmt(d['direct all'])} |")
    for a, m in (r.get("milestone") or {}).items():
        lines += ["", f"Milestone check, {a}: E2 above the reference beyond noise: {'yes' if m['e2_above_reference'] else 'no'}"
                  f" ({m['e2_minus_reference'][0]:+.2f} [{m['e2_minus_reference'][1]:+.2f}, {m['e2_minus_reference'][2]:+.2f}]);"
                  f" k5 at or above every baseline on each codebase: {'yes' if m['k5_at_or_above_baselines'] else 'no'} ("
                  + "; ".join(f"{cb} " + ", ".join(f"{b} {v[0]:+.1f}" for b, v in d.items())
                              for cb, d in m["k5_minus_baselines"].items()) + ")."]
    if r["missing"]:
        lines += ["", "Cells left out because some arm lacks them: " + ", ".join(r["missing"])]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help='"name=run,run;run,run" (seeds separated by ;)')
    p.add_argument("--reference", help="the arm a milestone must beat (e.g. f2)")
    p.add_argument("--baselines", default="no study,cheatsheet", help="arms that are baselines (k5 bar), comma-separated")
    p.add_argument("--judge", default=JUDGE)
    p.add_argument("--boots", type=int, default=2000)
    p.add_argument("--out", help="also write the full result as JSON")
    a = p.parse_args()
    arms = {}
    for spec in a.arm:
        name, _, seeds = spec.partition("=")
        arms[name] = [runs_of(s) for s in seeds.split(";")]
    baselines = tuple(b for b in a.baselines.split(",") if b in arms)
    result = compare(arms, a.judge, a.boots, a.reference, baselines)
    if a.out:
        (ROOT / a.out).write_text(json.dumps(result, indent=1, default=str))
    print(table(result))


if __name__ == "__main__":
    main()
