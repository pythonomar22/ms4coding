"""Check whether learned language for raw passages improves source coverage across files."""

from collections import Counter, defaultdict
from functools import cache

import numpy as np

from ..run import write_json
from . import (
    agreement,
    api_cues,
    dspy_workflows,
    structural_coverage,
)
from . import (
    corpus_passages as corpus,
)
from .explanation_pool import read
from .opening_query import freeze
from .passage_study import OUT

ARMS = ("retrieved", "cross_raw", "cross_studied", "cross_permuted")
METRICS = ("line_fraction", *structural_coverage.METRICS)
GROUPS = [(n, p) for n in agreement.REPOS for p in ("primary", "secondary")] + [
    ("dspy", "documented")
]


@cache
def sources(n):
    bank = corpus.bank(n)
    notes = read(OUT / n / "index.json")
    if notes.keys() != bank.keys():
        raise ValueError("Incomplete study index")
    order = api_cues.rotation(
        n + "-passage-study", {k: v["path"] for k, v in bank.items()}
    )

    def index(items):
        return corpus.lexical_index(
            {k: {"path": "", "content": txt} for k, txt in items.items()}
        )

    return (
        bank,
        corpus.postings(n),
        index(notes),
        index({k: notes[j] for k, j in order.items()}),
    )


def choose(bank, raw, learned, wrong, q):
    original = corpus.top_passages(bank, raw, q)
    if not original:
        return {a: [] for a in ARMS}
    k = original[0]

    def best_other(index):
        return next(
            (
                j
                for j in corpus.ranked_passages(index, q)
                if bank[j]["path"] != bank[k]["path"]
            ),
            None,
        )

    baseline = best_other(raw)
    result = {"retrieved": original}
    for a, other in (
        ("cross_raw", baseline),
        ("cross_studied", best_other(learned) or baseline),
        ("cross_permuted", best_other(wrong) or baseline),
    ):
        result[a] = [k, other] if other is not None else [k]
    return result


def metrics(bank, picks, target):
    visible = defaultdict(set)
    for key in picks:
        x = bank[key]
        visible[x["path"]].update(range(x["a"], x["b"] + 1))
    _, lines = target
    numerator = sum(len(visible.get(p, set()) & nums) for p, nums in lines.items())
    return [
        numerator / sum(map(len, lines.values())),
        *structural_coverage.coverage(visible, target),
    ]


def screen(n, p):
    q, _, cfg = dspy_workflows.design() if n == "dspy" else corpus.design(n, p)[1]
    bank, *indexes = sources(n)
    picks = {k: choose(bank, *indexes, v["question"]) for k, v in q.items()}
    if any(row["retrieved"] != cfg["passages"][k] for k, row in picks.items()):
        raise ValueError("Baseline passage selection changed")
    targets = {k: structural_coverage.evidence(v) for k, v in q.items()}
    folder = OUT / f"{n}-{p}"
    freeze(folder / "passages.json", picks)
    scores = {}
    for group in ("all", "multi_file"):
        keys = [k for k in q if group == "all" or len(targets[k][1]) > 1]
        if not keys:
            continue
        freq = Counter(q[k]["definition"] for k in keys)
        weights = [
            1 / freq[q[k]["definition"]] if p != "secondary" else 1 for k in keys
        ]
        arms = {}
        for a in ARMS:
            arms[a] = {}
            for view in ("pair", "second"):
                rows = [
                    metrics(
                        bank,
                        picks[k][a] if view == "pair" else picks[k][a][1:],
                        targets[k],
                    )
                    for k in keys
                ]
                arms[a][view] = dict(
                    zip(
                        METRICS,
                        np.average(rows, weights=weights, axis=0).tolist(),
                        strict=True,
                    )
                )
        scores[group] = {
            "questions": len(keys),
            "arms": arms,
            "fraction_studied_same_as_raw_cross": float(
                np.average(
                    [picks[k]["cross_studied"] == picks[k]["cross_raw"] for k in keys],
                    weights=weights,
                )
            ),
        }
    write_json(folder / "screen.json", scores)
    return scores


def main():
    results = {(n, p): screen(n, p) for n, p in GROUPS}
    scores = {
        p: {
            a: float(
                np.mean(
                    [
                        z["all"]["arms"][a]["pair"]["line_fraction"]
                        for (_, pop), z in results.items()
                        if pop == p
                    ]
                )
            )
            for a in ARMS
        }
        for p in ("primary", "secondary", "documented")
    }
    change = {p: row["cross_studied"] - row["cross_raw"] for p, row in scores.items()}
    hard = ("secondary", "documented")
    checks = {
        "five_points_and_content_specific": any(
            change[p] >= 0.05
            and scores[p]["cross_studied"] > scores[p]["cross_permuted"]
            for p in hard
        ),
        "hold_both_hard_populations": all(change[p] >= 0 for p in hard),
        "retain_primary_coverage": scores["primary"]["cross_studied"]
        >= scores["primary"]["retrieved"] - 0.05,
    }
    result = {
        "coverage": scores,
        "studied_minus_raw_cross": change,
        "checks": checks,
        "advance": all(checks.values()),
    }
    write_json(OUT / "analysis/decision.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
