"""Decompose observed baseline cost and errors to locate room to improve both budgets."""

from collections import Counter

import numpy as np

from ..run import write_json
from . import agreement, budget_bounds, coverage_eval
from . import checkpoint_effort as ck
from . import checkpoint_replication as repeat
from . import inference_repeatability as variability
from .explanation_pool import read

OUT = repeat.OUT / "headroom"


def repository(n, pop):
    root, ex = ck.design(n, pop, "controls")
    original = ck.archived(n, pop, "controls") or root
    new, rep = repeat.design(n, pop, "controls")
    qs = ex[0]
    ks = sorted(qs)
    wt = variability.weights([qs[k]["definition"] for k in ks], pop)
    records = {0: [], 5: []}
    obs = {}
    costgrid = {b: [] for b in records}
    early = Counter()
    for rd, (r, e) in enumerate(((original, ex), (new, rep))):
        a = coverage_eval.source_rows(r, e, "answers.jsonl")
        g = coverage_eval.source_rows(r, e, "grades.jsonl")
        for j, k in enumerate(ks):
            w = wt[j] / 4
            for b, observations in records.items():
                for i in (0, 1):
                    key = ("base", k, b, i)
                    row = a[key]
                    grade = g[key]["score"]
                    calls = row["calls"]
                    inp = sum(c[0] for c in calls)
                    out = sum(c[1] for c in calls)
                    if (
                        row["failed"]
                        or not calls
                        or abs(inp / 6 + out - row["cost"]) > 1e-6
                    ):
                        raise ValueError("Unverifiable baseline cost")
                    observations.append((w, row, grade))
                    costgrid[b].append(np.array((row["cost"], grade)) * w)
                    if b == 5:
                        count = row["tool_calls"]
                        early[count] += 1
                        if rd:
                            ob = row["observation_metrics"]
                            cls = (
                                "all_lines"
                                if ob["all_lines"]
                                else (
                                    "all_spans_partial_lines"
                                    if ob["all_spans_touched"]
                                    else ("some_spans" if ob["any_span"] else "no_span")
                                )
                            )
                            obs.setdefault(cls, []).append((w * 2, grade, count))
    original_cells = np.array([[np.sum(costgrid[b], axis=0) for b in (0, 5)]])
    got = budget_bounds.frontier(original_cells)[0]
    verified = read(repeat.OUT / f"{n}-{pop}" / "result.json")["conditions"][
        "base_pooled"
    ]["E2"]
    if abs(got - verified) > 1e-8:
        raise ValueError("Baseline E2 reconstruction failed")
    bybudget = {}
    for b, rows in records.items():

        def mean(f, current=rows):
            return sum(w * f(r, g) for w, r, g in current)

        bybudget[b] = {
            "cost": mean(lambda r, g: r["cost"]),
            "accuracy": mean(lambda r, g: g),
            "input_cost": mean(lambda r, g: r["input_tokens"] / 6),
            "all_output_cost": mean(lambda r, g: r["output_tokens"]),
            "last_reply_output": mean(lambda r, g: r["calls"][-1][1]),
            "prior_output": mean(lambda r, g: sum(c[1] for c in r["calls"][:-1])),
            "empty_pct": 100 * mean(lambda r, g: not r["answer"].strip()),
            "finished_before_budget_pct": 100 * mean(lambda r, g, budget=b: r["tool_calls"] < budget)
            if b
            else None,
        }
    potentials = {}
    for j, b in enumerate((0, 5)):
        for label, costdiff, accdiff in (
            ("perfect_accuracy", 0, 100 - original_cells[0, j, 1]),
            ("half_input_same_score", -0.5 * bybudget[b]["input_cost"], 0),
            (
                "half_final_output_same_score",
                -0.5 * bybudget[b]["last_reply_output"],
                0,
            ),
        ):
            v = original_cells.copy()
            v[0, j, :] += [costdiff, accdiff]
            potentials[f"{b}_{label}"] = float(budget_bounds.frontier(v)[0] - got)
    groups = {
        name: {
            "n": len(items),
            "weight_percent": 100 * sum(w for w, _, _ in items),
            "accuracy": sum(w * g for w, g, _ in items) / sum(w for w, _, _ in items),
            "contribution_to_lost_k5_credit": sum(w * (100 - g) for w, g, _ in items),
        }
        for name, items in obs.items()
    }
    out = {
        "questions": len(ks),
        "draws_at_each_budget": len(ks) * 4,
        "cost_accuracy": bybudget,
        "E2": float(got),
        "hypothetical_E2_gain": potentials,
        "k5_tool_calls_raw": dict(sorted(early.items())),
        "repeat_only_annotation_coverage": groups,
    }
    write_json(OUT / f"{n}-{pop}.json", out)
    return out


def main():
    for pop in ck.COHORTS:
        by = {n: repository(n, pop) for n in agreement.REPOS}

        def avg(x):
            return float(np.mean(x))

        res = {
            "conditions": {
                str(b): {
                    m: avg([r["cost_accuracy"][b][m] for r in by.values()])
                    for m in by[agreement.REPOS[0]]["cost_accuracy"][b]
                    if m != "finished_before_budget_pct" or b
                }
                for b in (0, 5)
            },
            "hypothetical_E2_gain": {
                k: avg([v["hypothetical_E2_gain"][k] for v in by.values()])
                for k in by[agreement.REPOS[0]]["hypothetical_E2_gain"]
            },
            "repeat_observed_error_contributions": {
                k: avg(
                    [
                        v["repeat_only_annotation_coverage"]
                        .get(k, {})
                        .get("contribution_to_lost_k5_credit", 0)
                        for v in by.values()
                    ]
                )
                for k in (
                    "all_lines",
                    "all_spans_partial_lines",
                    "some_spans",
                    "no_span",
                )
            },
        }
        write_json(OUT / f"pooled-{pop}.json", res)
        print(pop, res, flush=True)


if __name__ == "__main__":
    main()
