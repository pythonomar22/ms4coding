"""Descriptive comparisons at aligned policies and equal mean costs."""
import argparse
import json

import numpy as np

from ..publication.tables import area, interval, repository_weights
from . import statistics

DEFAULT = ("direct", "k5", "k20")
MENUS = {"default": DEFAULT, "expanded": (*statistics.SHORT_MODES, *DEFAULT), "tools": DEFAULT[1:]}
LIMITS = (10000, 20000, 40000, 80000)


def envelope(cost, score, limit):
    """Best mixture at a mean cost limit. One linear constraint needs at most two policies."""
    cheap = cost <= limit
    if not cheap.any(axis=1).all():
        raise ValueError("No policy fits the budget in at least one draw")
    best = np.where(cheap, score, -np.inf).max(axis=1)
    for i in range(cost.shape[1]):
        for j in range(cost.shape[1]):
            mask = cheap[:, i] & ~cheap[:, j]
            if mask.any():
                x, y = cost[mask, i], score[mask, i]
                fraction = (limit - x) / (cost[mask, j] - x)
                best[mask] = np.maximum(best[mask], y + fraction * (score[mask, j] - y))
    return best


def factors(trained_cost, trained_score, control_cost, control_score):
    """Replace costs first, then scores first. Average the two allocations, preserving additivity."""
    control = area(control_cost, control_score, 3000)
    treated = area(trained_cost, trained_score, 3000)
    costs_first = area(trained_cost, control_score, 3000)
    scores_first = area(control_cost, trained_score, 3000)
    cost = ((costs_first - control) + (treated - scores_first)) / 2
    score = ((scores_first - control) + (treated - costs_first)) / 2
    return dict(control=control, trained=treated, difference=treated - control, costs_first=costs_first,
                scores_first=scores_first, cost_component=cost, score_component=score)


def analyze(keys, cells, topic=False):
    results = {}
    repos = sorted({q[1] for q in keys})
    mixtures = {limit: {} for limit in LIMITS}
    for menu, policies in MENUS.items():
        by_repo = {}
        for name in repos:
            group = tuple(q for q in keys if q[1] == name)
            w = repository_weights(keys, name, topic)

            def point(arm, field):
                return w @ np.column_stack([statistics.values(cells[arm, b], group, field) for b in policies])

            trained = point("long", "cost"), point("long", "score")
            by_repo[name] = {a: factors(*trained, point(a, "cost"), point(a, "score")) for a in ("base", "sheet")}
            if menu == "expanded":
                for a in ("base", "sheet", "long"):
                    x, y = point(a, "cost"), point(a, "score")
                    for limit, totals in mixtures.items():
                        totals[a] = totals.get(a, 0) + envelope(x, y, limit) / len(repos)
        results[menu] = {arm: {k: interval(np.mean([d[arm][k] for d in by_repo.values()], axis=0))
                               for k in draws} for arm, draws in by_repo[repos[0]].items()}
    results["mean_budget"] = {}
    for limit, totals in mixtures.items():
        for a in ("base", "sheet"):
            totals[f"long vs {a}"] = totals["long"] - totals[a]
        results["mean_budget"][str(limit)] = {a: interval(values) for a, values in totals.items()}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--four", action="store_true", help="Use the four-suite numerical export after selection")
    if p.parse_args().four:
        from ..transfer import statistics as source
    else:
        source = statistics
    data = source.load(source.DOC / "measurements.csv")
    results = {"questions": analyze(*data), "topics": analyze(*data, topic=True)}
    (source.DOC / "decomposition.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    print(results["questions"]["default"]["base"])
