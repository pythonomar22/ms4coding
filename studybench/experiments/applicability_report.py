"""Replay exact matched answering branches and add both measured routing-call costs."""

from collections import Counter

import numpy as np

from ..run import write_json
from . import (
    agreement,
    closed_transfer,
    rule_dspy,
    rule_guides,
    rule_report,
    rule_specificity,
    rule_transfer,
)
from .explanation_pool import read
from .guide_applicability import OUT, PAIRS, POPS, design
from .opening_query import ledger


def answer_grid(n, pop, qs):
    policies = {"A", "B", "base", "sheet"}
    if pop == "broad":
        out = {}
        new = read(OUT / f"{n}-{pop}" / "config.json")
        for d in (rule_specificity.OUT / n, closed_transfer.OUT / "controls" / n):
            cfg = read(d / "config.json")
            if (
                new["questions"]
                != {k: v["question_sha256"] for k, v in cfg["tasks"].items()}
                or cfg["seed"] != 24977
            ):
                raise ValueError("Broad reference differs from routed prompt")
            for a, k, b, i, credit, cost, _, _, _ in read(d / "grid.json")["rows"]:
                key = a, k, b, i
                if key in out:
                    raise ValueError("Duplicate broad response")
                out[key] = (100 * credit, cost)
        samples = 4
    else:
        root = rule_dspy.D if n == "dspy" else rule_guides.OUT / n
        cfg = read(root / "config.json")
        ks = {
            (a, k, b, i)
            for a in cfg["sheets"]
            for k in qs
            for b in (0, 5)
            for i in range(2)
        }
        rows = ledger(root / "episodes.jsonl", rule_transfer.FIELDS, ks)
        if rows.keys() != ks:
            raise ValueError("Incomplete original draw grid")
        out = {
            (a, k, b, i): (r["credit"] * 100, r["cost"])
            for (a, k, b, i), r in rows.items()
            if a in policies
        }
        samples = 2
    if out.keys() != {
        (a, k, b, i)
        for a in policies
        for k in qs
        for b in (0, 5)
        for i in range(samples)
    }:
        raise ValueError("Answer grid has different study and control cells")
    return out, samples


def report(n, pop):
    qs, guides, study = design(n, pop)
    root = OUT / f"{n}-{pop}"
    routing = read(root / "decisions.json")
    answers, samples = answer_grid(n, pop, qs)
    observed = {}
    for k, v in qs.items():
        fam = v["definition"] if pop == "broad" else v["family"]
        observed.setdefault(fam, []).append(k)
    strata = Counter()
    cells = {}
    for a, g in guides.items():
        for variant in ("base", "sheet", "always", "guided", "literal", "ideal"):
            arr = []
            for fam, ids in sorted(observed.items()):
                family = []
                for k in ids:
                    route = routing[a][k]
                    if pop == "broad":
                        overlap = read(rule_specificity.OUT / n / "config.json")[
                            "overlap"
                        ][a][k]
                        hit = overlap["symbol"]
                        assigned = hit
                    else:
                        hit = fam in g["families"]
                        assigned = fam in study["assignment"][a]
                    chosen = (
                        a
                        if {
                            "always": True,
                            "guided": route["show"],
                            "literal": route["literal"],
                            "ideal": hit,
                        }.get(variant, False)
                        else "sheet"
                        if variant == "sheet"
                        else "base"
                    )
                    reader_cost = (
                        route["input"] / 6 + route["output"]
                        if variant == "guided"
                        else 0
                    )
                    if variant == "guided":
                        kind = (
                            "covered"
                            if hit
                            else "entry_missing"
                            if assigned
                            else "outside"
                        )
                        strata[kind, "questions"] += 1
                        strata[kind, "accepted"] += route["show"]
                        strata[kind, "reader_cost"] += reader_cost
                    item = []
                    for b in (0, 5):
                        draws = [answers[chosen, k, b, i] for i in range(samples)]
                        acc, cost = np.mean(draws, axis=0)
                        item.append([acc, cost + reader_cost])
                    family.append(item)
                arr.append(np.mean(family, axis=0))
            cells[a, variant] = np.array(arr)

    def get(weights):
        v = {
            key: rule_report.endpoints(np.einsum("rf,fbm->rbm", weights, arr))
            for key, arr in cells.items()
        }
        return {
            variant: (v["A", variant] + v["B", variant]) / 2
            for a, variant in v
            if a == "A"
        }

    fs = len(observed)
    point = get(np.full((1, fs), 1 / fs))
    draws = get(
        np.random.default_rng(agreement.seed("applicability-ci", n, pop)).multinomial(
            fs, np.ones(fs) / fs, size=5000
        )
        / fs
    )

    def summary(p, d):
        return {
            "conditions": {
                a: dict(zip(rule_report.METRICS, x[0], strict=True))
                for a, x in p.items()
            },
            "contrasts": {
                f"{a} minus {b}": {
                    m: {
                        "delta": float(p[a][0, i] - p[b][0, i]),
                        "family_95": np.percentile(
                            d[a][:, i] - d[b][:, i], [2.5, 97.5]
                        ).tolist(),
                    }
                    for i, m in enumerate(rule_report.METRICS)
                }
                for a, b in PAIRS
            },
        }

    result = summary(point, draws)
    result["family_count"] = fs
    result["activations"] = {
        kind: {
            "eligible_questions": strata[kind, "questions"],
            "accepted": strata[kind, "accepted"],
            "mean_reader_cost": strata[kind, "reader_cost"] / strata[kind, "questions"],
        }
        for kind in ("covered", "entry_missing", "outside")
        if strata[kind, "questions"]
    }
    result["fixed_guides"] = {
        a: {
            variant: dict(
                zip(
                    rule_report.METRICS,
                    rule_report.endpoints([arr.mean(axis=0)])[0],
                    strict=True,
                )
            )
            for (arm, variant), arr in cells.items()
            if arm == a
        }
        for a in guides
    }
    write_json(root / "result.json", result)
    return point, draws, summary


def main():
    by = {(n, p): report(n, p) for n, p in POPS}
    pooled = {}
    for pop in ("exact", "broad"):
        keys = [(n, pop) for n in agreement.REPOS]
        pt, bs = (
            {a: np.mean([by[k][i][a] for k in keys], axis=0) for a in by[keys[0]][0]}
            for i in (0, 1)
        )
        pooled[pop] = by[keys[0]][2](pt, bs)
    third = read(OUT / "dspy-exact/result.json")

    def beats_both(c):
        return c["guided"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])

    individual = {
        k: read(OUT / f"{k[0]}-{k[1]}" / "result.json")["conditions"] for k in by
    }
    passed = (
        all(beats_both(c) for (n, p), c in individual.items() if p == "exact")
        and all(
            c["guided"]["k5_credit"] >= c["base"]["k5_credit"] - 5
            for c in individual.values()
        )
        and pooled["exact"]["contrasts"]["guided minus base"]["E2"]["family_95"][0] > 0
        and third["contrasts"]["guided minus base"]["E2"]["family_95"][0] > 0
        and pooled["broad"]["contrasts"]["guided minus base"]["E2"]["family_95"][0] > -2
    )
    write_json(
        OUT / "analysis/decision.json",
        {"advance": bool(passed), "application": pooled, "dspy": third},
    )
    print(
        "Applicability",
        passed,
        {k: v["contrasts"]["guided minus base"]["E2"] for k, v in pooled.items()},
        third["contrasts"]["guided minus base"]["E2"],
    )


if __name__ == "__main__":
    main()
