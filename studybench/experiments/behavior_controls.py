"""Compare verified observation payloads, learned lessons and raw code at matched native draws."""

import argparse
import asyncio
import json
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, rule_transfer
from ..train import dependence
from . import (
    corpus_passages as corpus,
)
from . import (
    portable_behavior_eval as portable,
)
from . import predict_correct_eval as exact
from . import predict_correct_study as study
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/behavior-notebook-controls-v1"
PAIRS = [
    ("retrieved", b)
    for b in (
        "simple_observed",
        "learned_observed",
        "simple_lesson",
        "full_source",
        "base",
        "sheet",
    )
] + [
    ("learned_observed", "simple_observed"),
    ("simple_lesson", "simple_observed"),
    ("simple_observed", "base"),
    ("simple_observed", "sheet"),
    ("full_source", "base"),
]
GROUPS = portable.GROUPS


@cache
def design(n, g):
    olddir, (qs, old, cfg) = portable.design(n, g)
    pages = {
        r["view"]: r["lesson"]
        for r in map(
            json.loads, (study.OUT / n / "lessons.jsonl").read_text().splitlines()
        )
        if r["kind"] == "passive" and r["edition"] == 0 and r["lesson"]
    }
    items = study.materials(n)
    fs = study.beh.frame(n)[0]
    index = corpus.lexical_index(
        {
            k: {
                "path": "",
                "content": fs[items[k]["family"]]["record"]["task"]
                + "\n"
                + study.beh.api.wire(items[k]["path"]),
            }
            for k in pages
        }
    )
    simple = {
        k: next(iter(corpus.ranked_passages(index, v["question"])), None)
        for k, v in qs.items()
    }
    learned = cfg["choices"]
    observations = {
        k: "Past observations for output property "
        + study.beh.api.wire(items[k]["path"])
        + ":\n"
        + study.beh.api.wire(items[k]["demos"])
        for k in pages
    }
    queries = {k: corpus.select(n, v["question"]) for k, v in qs.items()}
    source = corpus.bank(n)
    ctx = {
        k: corpus.INTRO + "\n\n" + "\n\n".join(source[j]["text"] for j in keys)
        if keys
        else None
        for k, keys in queries.items()
    }
    texts = {
        "learned_observed": {k: observations.get(j) for k, j in learned.items()},
        "simple_observed": {k: observations.get(j) for k, j in simple.items()},
        "simple_lesson": {k: pages.get(j) for k, j in simple.items()},
        "full_source": ctx,
    }
    root = OUT / f"{n}-{g}"
    spec = {
        **cfg,
        "simple_choices": simple,
        "source_passages": queries,
        "contexts": {
            a: {k: dependence.digest(t) if t else None for k, t in by.items()}
            for a, by in texts.items()
        },
    }
    freeze(root / "config.json", spec)
    return root, (qs, texts, spec), olddir, (qs, old, cfg)


def archived(data):
    _, exp, folder, prior = data
    questions, _, cfg = exp
    qs, arms, old = prior
    if qs != questions or any(
        old[k] != cfg[k]
        for k in (
            "model",
            "commit",
            "seed",
            "samples",
            "budgets",
            "final_effort",
            "temperature",
            "window",
        )
    ):
        raise ValueError("Archive has different inputs or inference settings")
    keys = {
        (a, k, b, i)
        for a in arms
        for k in qs
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    rows = ledger(folder / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if rows.keys() != keys:
        raise ValueError("Portable reference run is incomplete")
    result = {}
    # When original arms independently drew the same prompt, consistently use the
    # learned retrieval arm as its archived reference, ensuring a paired ablation.
    for key in sorted(keys, key=lambda key: (key[0] != "retrieved", key)):
        a, k, b, i = key
        t = arms[a][k] if isinstance(arms[a], dict) else arms[a]
        result.setdefault((k, b, i, t), rows[key])
    return result


async def main(only):
    data = {(n, g): design(n, g) for n in agreement.REPOS for g in GROUPS}
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                rule_transfer.run(
                    n, s, folder=d[0], experiment=d[1], shared_draws=archived(d)
                )
                for (n, _), d in data.items()
            ]
        )
    per = {}
    labels = {}
    for (n, g), (folder, ex, olddir, old) in data.items():
        seed = agreement.seed("portable-source-bootstrap", n, g)
        new, inv, _ = exact.exact_results(n, ex, folder, seed)
        prev, _, _ = exact.exact_results(n, old, olddir, seed)
        pts = {**prev, **new}
        per[n, g] = pts
        new_rows = [
            json.loads(row)
            for row in (folder / "episodes.jsonl").read_text().splitlines()
        ]
        extra = {
            "assigned": len(new_rows),
            "newly_sampled": sum("reused" not in r for r in new_rows),
        }
        if g == "covered":
            lookup = read(study.OUT / n / "questions.json")
            old_rows = [
                json.loads(row)
                for row in (olddir / "episodes.jsonl").read_text().splitlines()
            ]
            for a in pts:
                families = {}
                for r in new_rows + old_rows:
                    if r["arm"] != a or r["budget"] != 0:
                        continue
                    k = r["task"]
                    for seen, hit in zip(
                        lookup[k]["seen_values"], r["hits"], strict=True
                    ):
                        if not seen:
                            families.setdefault(lookup[k]["family"], []).append(hit)
                labels[n, a] = (
                    100 * np.mean([np.mean(v) for v in families.values()])
                    if families
                    else None
                )
        write_json(
            folder / "result.json",
            {
                **exact.summarize(pts, PAIRS),
                "episodes": inv,
                "draw_reuse": extra,
                "direct_credit_unseen_labels": {
                    a: r for (repo, a), r in labels.items() if n == repo
                }
                if g == "covered"
                else {},
            },
        )
    pooled = {}
    for g in GROUPS:
        pooled[g] = {
            a: np.mean([per[n, g][a] for n in agreement.REPOS], axis=0)
            for a in per[agreement.REPOS[0], g]
        }
    result = {g: exact.summarize(pts, PAIRS) for g, pts in pooled.items()}
    c = result["covered"]["comparisons"]
    checks = {
        "learned_over_simple_lower": c["retrieved minus simple_observed"]["E2"][
            "source_95"
        ][0]
        > 0,
        "learned_payload_positive": c["retrieved minus learned_observed"]["E2"][
            "estimate"
        ]
        > 0,
        "within_two_uncovered": result["uncovered"]["comparisons"][
            "retrieved minus simple_observed"
        ]["E2"]["estimate"]
        >= -2,
        "positive_each_covered": all(
            per[n, "covered"]["retrieved"][0, 0]
            > per[n, "covered"]["simple_observed"][0, 0]
            for n in agreement.REPOS
        ),
    }
    mixture = portable.mixed_results(per, pooled["uncovered"])
    write_json(
        OUT / "analysis/result.json",
        {
            "strata": result,
            "equal_mixture_before_frontier": exact.summarize(mixture, PAIRS),
            "checks": checks,
            "additional_value": all(checks.values()),
        },
    )
    print(
        "Lesson vs raw experience",
        {
            g: result[g]["comparisons"]["retrieved minus simple_observed"]["E2"]
            for g in GROUPS
        },
        checks,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
