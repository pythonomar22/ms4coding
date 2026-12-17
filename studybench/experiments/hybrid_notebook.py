"""Combine question-selected verified experience and a prewritten production-source index."""

import argparse
import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, api_cues, behavior_explanations, oracle_locations, passage_content, rule_transfer
from ..train import dependence
from . import (
    compact_source_replication as fresh,
)
from . import (
    corpus_passages as corpus,
)
from . import (
    curriculum_eval as curriculum,
)
from . import (
    explanation_eval as ev,
)
from . import (
    memory_replica_report as stats,
)
from . import (
    predict_correct_eval as exact,
)
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/hybrid-study-notebook-v1"


def compact_exact(n):
    qs, _, cfg = curriculum.design(n)
    bank = corpus.bank(n)
    notes, _ = passage_content.annotations(n)
    pages = {}
    for k, ids in cfg["full_source"].items():
        content = [bank[j]["text"].partition("\n")[0] + "\n" + notes[j] for j in ids]
        pages[k] = corpus.INTRO + "\n\n" + "\n\n".join(content) if ids else None
    cfg = {
        **cfg,
        "compact_sha256": {
            k: dependence.digest(p) if p else None for k, p in pages.items()
        },
    }
    freeze(OUT / (n + "-exact") / "config.json", cfg)
    return qs, {"compact": pages}, cfg


async def practical(n, s, only):
    qs, _, cfg = fresh.design(n)
    folder = OUT / (n + "-fresh")
    cfg = {
        **cfg,
        "rotated": api_cues.rotation(
            "hybrid-fresh-" + n, {k: v["definition"] for k, v in qs.items()}
        ),
    }
    route, pages, cfg = await behavior_explanations.route(
        n, "fresh", s, only, qs, cfg, folder
    )
    sub = {k: v for k, v in qs.items() if route[k]["show"]}
    context = {
        "study": {k: pages[k] for k in sub},
        "reassigned": {k: pages[cfg["rotated"][k]] for k in sub},
    }
    if sub and not only:
        await ev.run(n, s, folder=folder, design=(sub, context, cfg), share_draws=True)
    print(n, "fresh accepted", len(sub), "/", len(qs), flush=True)
    return folder, (sub, context, cfg), route


EXACT_CONTROLS = ("base", "sheet", "full_source", "compact")
FALLBACKS = {"hybrid": "compact", "gate": "base", "raw_hybrid": "full_source"}
EXACT_PAIRS = [
    (a + "_" + g, c)
    for g in ("covered", "uncovered", "mixture")
    for a in FALLBACKS
    for c in EXACT_CONTROLS
]
EXACT_PAIRS += [
    ("hybrid_" + g, a + "_" + g)
    for g in ("covered", "uncovered", "mixture")
    for a in ("gate", "raw_hybrid")
]
BROAD_PAIRS = [
    (a, c)
    for a in ("hybrid", "raw_hybrid", "gate")
    for c in ("base", "sheet", "compact", "full_source")
]
BROAD_PAIRS += [("hybrid", a) for a in ("reassigned", "gate", "raw_hybrid")]


def exact_report(n, new):
    source = curriculum.study.OUT / n
    dest = OUT / (n + "-exact")
    qs, original, cfg = curriculum.design(n)
    decisions = read(source / "decisions.json")

    def records(folder, texts):
        keys = {
            (a, k, b, i)
            for a in texts
            for k in qs
            for b in cfg["budgets"]
            for i in range(cfg["samples"])
        }
        rows = ledger(folder / "episodes.jsonl", rule_transfer.FIELDS, keys)
        if rows.keys() != keys:
            raise ValueError("Incomplete component evaluation")
        return rows

    raw = {**records(source / "assessment", original), **records(dest, new[1])}
    arms = (
        *EXACT_CONTROLS,
        *[a + "_" + g for a in FALLBACKS for g in curriculum.GROUPS],
    )
    rows = {}
    for k in qs:
        home = cfg["books"][k]
        for b in cfg["budgets"]:
            for i in range(cfg["samples"]):
                for a in EXACT_CONTROLS:
                    rows[a, k, b, i] = raw[a, k, b, i]
                for g, book in (
                    ("covered", home),
                    ("uncovered", next(x for x in curriculum.BOOKS if x != home)),
                ):
                    decision = decisions[book][k]
                    for a, c in FALLBACKS.items():
                        arm = a + "_" + g
                        r = raw[book if decision["show"] else c, k, b, i]
                        calls = decision["calls"] + r["calls"]
                        inp, out = np.sum(calls, axis=0).tolist()
                        rows[arm, k, b, i] = {
                            **r,
                            "arm": arm,
                            "input": inp,
                            "output": out,
                            "calls": calls,
                            "cost": inp / 6 + out,
                        }
    pts, _, _ = exact.exact_results(
        n,
        (qs, dict.fromkeys(arms), cfg),
        dest,
        agreement.seed("independent-curriculum-files", n),
        rows=rows,
    )
    for a in FALLBACKS:
        pts[a + "_mixture"] = curriculum.combine(
            pts[a + "_covered"], pts[a + "_uncovered"], 0.5
        )
    result = exact.summarize(pts, EXACT_PAIRS)
    previous = read(source / "result.json")["comparisons"]
    for g in (*curriculum.GROUPS, "mixture"):
        key = "gate_" + g + " minus base"
        if not np.isclose(
            result["comparisons"][key]["E2"]["estimate"],
            previous[key]["E2"]["estimate"],
        ):
            raise ValueError("Exact baseline replay differs")
    write_json(dest / "result.json", result)
    return pts


def broad_report(n, p, practical_data=None):
    dest = OUT / (n + "-" + p)
    if p == "fresh":
        x = fresh.design(n)
        raw, groups, _ = ev.data_for_report(n, folder=fresh.OUT / n, design=x)
        data = {
            a: raw[k]
            for a, k in (
                ("base", "base"),
                ("sheet", "sheet"),
                ("full_source", "raw"),
                ("compact", "descriptions"),
            )
        }
        folder, selected, routing = practical_data
    else:
        ref, x = corpus.design(n, p)
        raw, groups, _ = ev.data_for_report(n, folder=ref, design=x)
        d, dx = passage_content.design(n, p)
        notes, note_groups, _ = ev.data_for_report(n, folder=d, design=dx)
        if groups != note_groups or x[2]["seed"] != dx[2]["seed"]:
            raise ValueError("Broad component alignment differs")
        data = {
            "base": raw["base"],
            "sheet": raw["sheet"],
            "full_source": raw["retrieved"],
            "compact": notes["descriptions"],
        }
        folder = behavior_explanations.OUT / (n + "-" + p)
        routing = read(folder / "routing.json")
        config = read(folder / "config.json")
        bank, _ = behavior_explanations.bank(n)
        ids = config["lesson_keys"]
        pages = {k: bank[j]["text"] if j else None for k, j in ids.items()}
        sub = {k: v for k, v in x[0].items() if routing[k]["show"]}
        selected = (
            sub,
            {
                "study": {k: pages[k] for k in sub},
                "reassigned": {k: pages[config["rotated"][k]] for k in sub},
            },
            config,
        )
    if set(routing) != set(x[0]) or selected[2]["seed"] != x[2]["seed"]:
        raise ValueError("Routing cohort or draw seed differs")
    candidate = (
        ev.data_for_report(n, folder=folder, design=selected)[0] if selected[0] else {}
    )
    positions = {k: i for i, k in enumerate(sorted(selected[0]))}
    for a, fallback in {**FALLBACKS, "reassigned": "compact"}.items():
        study = "reassigned" if a == "reassigned" else "study"
        data[a] = data[fallback].copy()
        for i, k in enumerate(sorted(x[0])):
            r = routing[k]
            if r["show"]:
                data[a][i] = candidate[study][positions[k]]
            data[a][i, :, 2:] += [r["input"] / 6 + r["output"], r["input"], r["output"]]
    if p == "fresh":
        pts, bs = stats.distribution(
            data, groups, agreement.seed("compact-practical-clusters", n)
        )
    else:
        pts, bs = oracle_locations.distribute(data, groups, n, p)
    result = ev.drop_unused(stats.interval_report(pts, bs, BROAD_PAIRS))
    if p != "fresh":
        prior = read(folder / "result.json")["contrasts"]["study minus base"]["E2"][
            "delta"
        ]
        if not np.isclose(prior, result["contrasts"]["gate minus base"]["E2"]["delta"]):
            raise ValueError("Prior explanatory policy replay differs")
    write_json(
        dest / "result.json",
        {
            **result,
            "accepted": sorted(positions),
            "questions": len(x[0]),
            "reassigned_identical": sum(
                selected[1]["study"][k] == selected[1]["reassigned"][k]
                for k in positions
            ),
        },
    )
    return pts, bs


def report(designs, decisions):
    reps = agreement.REPOS
    per = {n: exact_report(n, designs[n]) for n in reps}
    aggregate = exact.summarize(
        {a: np.mean([x[a] for x in per.values()], axis=0) for a in per[reps[0]]},
        EXACT_PAIRS,
    )
    pooled = {}
    by_repo = {}
    for p in ("primary", "secondary", "fresh"):
        cells = {
            n: broad_report(n, p, decisions[n] if p == "fresh" else None) for n in reps
        }
        pts = {
            a: np.mean([v[0][a] for v in cells.values()], axis=0)
            for a in cells[reps[0]][0]
        }
        bs = {
            mode: {
                a: np.mean([v[1][mode][a] for v in cells.values()], axis=0) for a in pts
            }
            for mode in ("task", "definition")
        }
        pooled[p] = ev.drop_unused(stats.interval_report(pts, bs, BROAD_PAIRS))
        by_repo[p] = cells
    exact_c = aggregate["comparisons"]
    c = exact_c["hybrid_mixture minus compact"]["E2"]
    f = pooled["fresh"]["contrasts"]
    k5 = stats.ENDPOINTS.index("k5_passed")
    checks = {
        "plus_three_over_compact_exact": c["estimate"] >= 3 and c["source_95"][0] > 0,
        "both_references_exact": all(
            exact_c["hybrid_mixture minus " + a]["E2"]["estimate"] > 0
            for a in ("base", "sheet")
        ),
        "both_references_fresh": all(
            f["hybrid minus " + a]["E2"]["delta"] > 0 for a in ("base", "sheet")
        ),
        "within_two_of_compact_fresh": f["hybrid minus compact"]["E2"]["delta"] >= -2,
        "retain_k5_each_exact": all(
            x["hybrid_mixture"][0, 3] >= x["base"][0, 3] - 5 for x in per.values()
        ),
        "retain_k5_each_fresh": all(
            x[0]["hybrid"][k5] >= x[0]["base"][k5] - 0.05
            for x in by_repo["fresh"].values()
        ),
    }
    write_json(
        OUT / "analysis/decision.json",
        {
            "exact": aggregate,
            "explanatory": pooled,
            "checks": checks,
            "advance": all(checks.values()),
        },
    )
    print(
        "Hybrid exact minus compact",
        c,
        "fresh minus base",
        f["hybrid minus base"]["E2"],
        checks,
        flush=True,
    )


async def main(only):
    sampler = None
    if not only:
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    reps = agreement.REPOS
    designs = {n: compact_exact(n) for n in reps}
    jobs = [practical(n, sampler, only) for n in reps]
    if not only:
        jobs += [
            rule_transfer.run(
                n, sampler, folder=OUT / (n + "-exact"), experiment=ex, shared_draws={}
            )
            for n, ex in designs.items()
        ]
    results = await run_all(jobs)
    report(designs, dict(zip(reps, results[: len(reps)], strict=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
