"""Add independently measured one-time study tokens to each deployment budget at fixed reuse."""

import math

import numpy as np

from ..config import ROOT
from ..run import write_json
from . import (
    agreement,
    budget_bounds,
    compact_source_replication,
    passage_content,
    passage_study,
)
from .explanation_pool import read

OUT = ROOT / "runs/train/compact-study-amortization-v1/analysis/result.json"
HORIZONS = (1, 10, 50, 100, 500, 1000, 5000, 10000)


def study_costs(n):
    d = read(passage_study.OUT / n / "study.json")
    sh = read(ROOT / "runs/direct-k5/cheatsheets" / (n + ".json"))
    if not (
        sum(r["prompt_tokens"] for r in sh["calls"]) == sh["input_tokens"]
        and sum(r["completion_tokens"] for r in sh["calls"]) == sh["output_tokens"]
    ):
        raise ValueError("Incomplete original sheet accounting")
    return {
        "base": 0.0,
        "raw": 0.0,
        "descriptions": d["study_input"] / 6 + d["study_output"],
        "sheet": sh["input_tokens"] / 6 + sh["output_tokens"],
    }


def measured(n, p):
    if p == "fresh":
        d = read(compact_source_replication.OUT / n / "result.json")["analyses"]["all"][
            "conditions"
        ]
    else:
        d = read(passage_content.OUT / f"{n}-{p}" / "result.json")["conditions"]
    study = study_costs(n)
    cells = {}
    cross = {}
    for a, c in study.items():
        vals = d["retrieved" if a == "raw" and p != "fresh" else a]
        native = np.array(
            [[vals[b + "_cost"], 100 * vals[b + "_passed"]] for b in ("k0", "k5")]
        )
        curve = {}
        for h in (*HORIZONS, math.inf):
            actual = native.copy()
            actual[:, 0] += c / h
            result = float(budget_bounds.frontier(actual[None])[0])
            curve["infinite" if math.isinf(h) else str(h)] = result
        if abs(curve["infinite"] - vals["E2"]) > 1e-7:
            raise ValueError("Serving-only envelope differs from original result")
        cells[a] = {
            "study": c,
            "direct": native[0].tolist(),
            "k5": native[1].tolist(),
            "E2": curve,
        }
    for b in ("base", "raw"):
        cross[b] = {}
        for budget in ("direct", "k5"):
            savings = cells[b][budget][0] - cells["descriptions"][budget][0]
            cross[b][budget] = {
                "saving_per_answer": savings,
                "answers_to_recover": math.ceil(study["descriptions"] / savings)
                if savings > 0
                else None,
            }
    return {"conditions": cells, "token_crossover_against": cross}


def main():
    groups = [*passage_content.screen.GROUPS, *[(n, "fresh") for n in agreement.REPOS]]
    points = {f"{n}-{p}": measured(n, p) for n, p in groups}
    pooled = {}
    for p in ("primary", "secondary", "documented", "fresh"):
        repos = [points[f"{n}-{g}"]["conditions"] for n, g in groups if g == p]
        pooled[p] = {
            h: {a: float(np.mean([r[a]["E2"][h] for r in repos])) for a in repos[0]}
            for h in repos[0]["descriptions"]["E2"]
        }
    write_json(OUT, {"repositories": points, "mean_repository_E2": pooled})
    print(
        "Verified all serving-only endpoints and recomputed the amortized envelopes",
        flush=True,
    )


if __name__ == "__main__":
    main()
