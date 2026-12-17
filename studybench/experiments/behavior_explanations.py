"""Transfer the sealed verified-example notebook to broader native explanatory questions."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, guide_applicability, oracle_locations, structural_coverage
from ..train import dependence
from . import (
    corpus_passages as corpus,
)
from . import (
    curriculum_study as independent,
)
from . import explanation_eval as ev
from . import memory_replica_report as stats
from . import predict_correct_study as oldstudy
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/behavior-lessons-explanations-v1"
PAIRS = [("study", b) for b in ("base", "sheet", "retrieved", "reassigned")]


@cache
def bank(n):
    pages = {}
    producers = oldstudy.beh.frame(n)[0]
    inputs = read(independent.curriculum.OUT / n / "items.json")
    seen = {}
    for origin, root in (("old", oldstudy.OUT), ("independent", independent.OUT)):
        rows = sorted(
            map(json.loads, (root / n / "lessons.jsonl").read_text().splitlines()),
            key=lambda r: r["view"],
        )
        for r in rows:
            if r["kind"] != "passive" or r["edition"] != 0 or not r["lesson"]:
                continue
            key = origin + "|" + r["view"]
            text = r["lesson"]
            ds = (
                producers[json.loads(r["view"])[0]]["t"].defs
                if origin == "old"
                else inputs[r["view"]]["defs"]
            )
            target = seen.setdefault(text, key)
            record = pages.setdefault(
                target, {"text": text, "definitions": set(), "sources": []}
            )
            record["sources"].append(key)
            record["definitions"].update((d["path"], d["start"], d["end"]) for d in ds)
    freeze(
        OUT / n / "bank.json",
        {
            k: {
                "text": v["text"],
                "definitions": sorted([list(d) for d in v["definitions"]]),
                "sources": v["sources"],
            }
            for k, v in pages.items()
        },
    )
    return pages, corpus.lexical_index(
        {k: {"path": "", "content": v["text"]} for k, v in pages.items()}
    )


def observed(records, target):
    source = defaultdict(set)
    for r in records:
        for p, a, b in r["definitions"]:
            source[p].update(range(a, b + 1))
    return dict(
        zip(
            structural_coverage.METRICS,
            structural_coverage.coverage(source, target),
            strict=True,
        )
    )


async def route(n, p, s, only, qs, cfg, folder):
    pages, ix = bank(n)
    ids = {
        k: next(iter(corpus.ranked_passages(ix, v["question"])), None)
        for k, v in qs.items()
    }
    raw = {k: pages[j]["text"] if j else None for k, j in ids.items()}
    config = {
        **cfg,
        "lesson_keys": ids,
        "reader_prompt": guide_applicability.PROMPT,
        "reader_threshold": 0.9,
        "bank_sha256": dependence.digest((OUT / n / "bank.json").read_text()),
    }
    freeze(folder / "config.json", config)
    keys = {(k, f) for k in qs if raw[k] for f in (False, True)}
    dest = folder / "readers.jsonl"
    fields = ["task", "flip"]
    prior_dec = ledger(dest, fields, keys)

    async def one(k, f):
        row = await guide_applicability.reader(
            s,
            qs[k]["question"],
            raw[k],
            f,
            agreement.seed("behavior-explanation-gate", n, p, k, f),
        )
        agreement.append(dest, {"task": k, "flip": f, **row})

    if not only:
        await run_all([one(*key) for key in sorted(keys - prior_dec.keys())])
    decisions = ledger(dest, fields, keys)
    if decisions.keys() != keys:
        raise ValueError("Incomplete cross-format decisions")
    rec = {}
    for k, v in qs.items():
        check = [decisions[k, f] for f in (False, True)] if raw[k] else []
        target = structural_coverage.evidence(v)
        rec[k] = {
            "show": bool(check) and all(r["p_accept"] >= 0.9 for r in check),
            "input": sum(r["input"] for r in check),
            "output": sum(r["output"] for r in check),
            "any_studied": observed(pages.values(), target),
            "selected": observed([pages[ids[k]]] if ids[k] else [], target),
        }
    freeze(folder / "routing.json", rec)
    return rec, raw, config


async def run(n, p, s, only):
    prior, old = corpus.design(n, p)
    qs, _, cfg = old
    folder = OUT / f"{n}-{p}"
    rec, raw, config = await route(n, p, s, only, qs, cfg, folder)
    pages, _ = bank(n)
    accepted = {k: v for k, v in qs.items() if rec[k]["show"]}
    baseline, families, _ = ev.data_for_report(n, folder=prior, design=old)
    arrays = {a: baseline[a] for a in ("base", "sheet", "retrieved")}
    arms = ("study", "reassigned")
    for a in arms:
        arrays[a] = arrays["base"].copy()
    inv = {}
    extra = 0
    if accepted:
        books = {
            "study": {k: raw[k] for k in accepted},
            "reassigned": {k: raw[cfg["rotated"][k]] for k in accepted},
        }
        ex = (accepted, books, config)
        if not only:
            await ev.run(
                n,
                s,
                folder=folder,
                design=ex,
                share_draws=True,
                observe=oracle_locations.observe,
            )
        candidate, _, inv = ev.data_for_report(n, folder=folder, design=ex)
        extra = sum(
            "reused" not in json.loads(r)
            for r in (folder / "answers.jsonl").read_text().splitlines()
        )
        ixq = {k: i for i, k in enumerate(sorted(qs))}
        for a in arms:
            for i, k in enumerate(sorted(accepted)):
                arrays[a][ixq[k]] = candidate[a][i]
    counts = Counter(v["definition"] for v in qs.values())
    weights = [
        1 / counts[qs[k]["definition"]] if p == "primary" else 1 for k in sorted(qs)
    ]
    for i, k in enumerate(sorted(qs)):
        r = rec[k]
        for a in arms:
            arrays[a][i, :, 2] += r["input"] / 6 + r["output"]
            arrays[a][i, :, 3] += r["input"]
            arrays[a][i, :, 4] += r["output"]
    pts, bs = oracle_locations.distribute(arrays, families, n, p)
    summary = ev.drop_unused(stats.interval_report(pts, bs, PAIRS))
    write_json(
        folder / "result.json",
        {
            **summary,
            "accepted": sorted(accepted),
            "questions": len(qs),
            "raw_new_answers": extra,
            "accepted_inventory": inv,
            "reader_cost": float(
                np.average(
                    [rec[k]["input"] / 6 + rec[k]["output"] for k in sorted(qs)],
                    weights=weights,
                )
            ),
            "bank_files": len({d[0] for v in pages.values() for d in v["definitions"]}),
            "available_line_fraction_of_questions": float(
                np.average(
                    [rec[k]["any_studied"]["any_line"] for k in sorted(qs)],
                    weights=weights,
                )
            ),
            "selected_line_fraction_of_questions": float(
                np.average(
                    [rec[k]["selected"]["any_line"] for k in sorted(qs)],
                    weights=weights,
                )
            ),
        },
    )
    return pts, bs


async def main(only):
    if not (independent.OUT / "analysis/published.json").is_file():
        raise ValueError("New notebook is not frozen")
    s = None
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    groups = [(n, p) for n in agreement.REPOS for p in ("primary", "secondary")]
    output = await run_all([run(n, p, s, only) for n, p in groups])
    per = dict(zip(groups, output, strict=True))
    summary = {}
    for p in ("primary", "secondary"):
        results = [per[n, p] for n in agreement.REPOS]
        pts = {a: np.mean([r[0][a] for r in results], axis=0) for a in results[0][0]}
        bs = {
            mode: {a: np.mean([r[1][mode][a] for r in results], axis=0) for a in pts}
            for mode in ("task", "definition")
        }
        summary[p] = ev.drop_unused(stats.interval_report(pts, bs, PAIRS))
    pri = summary["primary"]["contrasts"]
    delta = pri["study minus base"]["E2"]
    k5 = stats.ENDPOINTS.index("k5_passed")
    checks = {
        "three_primary_and_lower": delta["delta"] >= 3
        and delta["definition_95"][0] > 0,
        "sheet_and_reassigned": all(
            pri["study minus " + b]["E2"]["delta"] > 0 for b in ("sheet", "reassigned")
        ),
        "positive_each": all(
            per[n, "primary"][0]["study"][0] > per[n, "primary"][0]["base"][0]
            for n in agreement.REPOS
        ),
        "retain_k5_each": all(
            per[n, "primary"][0]["study"][k5] >= per[n, "primary"][0]["base"][k5] - 0.05
            for n in agreement.REPOS
        ),
        "practical": summary["secondary"]["contrasts"]["study minus base"]["E2"][
            "delta"
        ]
        >= 0,
    }
    write_json(
        OUT / "analysis/result.json",
        {"populations": summary, "checks": checks, "advance": all(checks.values())},
    )
    print("Cross-format transfer", delta, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
