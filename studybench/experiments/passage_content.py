"""Measure learned source descriptions as content while keeping every raw retrieval address fixed."""

import argparse
import asyncio
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, api_cues, oracle_locations, passage_study
from ..train import dependence
from . import (
    corpus_passages as corpus,
)
from . import explanation_eval as ev
from . import memory_replica_report as stats
from . import passage_study_screen as screen
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/passage-study-content-v1"
ARMS = ("annotated", "wrong_annotation", "descriptions", "raw_prefix")
PAIRS = [
    ("annotated", a) for a in ("retrieved", "wrong_annotation", "base", "sheet")
] + [("descriptions", a) for a in ("raw_prefix", "retrieved", "base", "sheet")]


def prefix(text, n):
    tok = corpus.render.TOKENIZER
    ids = tok.encode_ordinary(text)[:n]
    candidate = tok.decode_bytes(ids).decode("utf-8", errors="ignore")
    while len(tok.encode_ordinary(candidate)) > n:
        candidate = candidate[:-1]
    return candidate


@cache
def annotations(n):
    bank = corpus.bank(n)
    notes = read(passage_study.OUT / n / "index.json")
    if bank.keys() != notes.keys():
        raise ValueError("Incomplete study index")
    perm = api_cues.rotation(
        n + "-passage-study", {k: v["path"] for k, v in bank.items()}
    )
    return notes, perm


def reference(n, p):
    from . import dspy_workflows

    return (
        (dspy_workflows.OUT, dspy_workflows.design())
        if n == "dspy"
        else corpus.design(n, p)
    )


@cache
def design(n, p):
    folder = OUT / f"{n}-{p}"
    _, (qs, old, cfg) = reference(n, p)
    bank = corpus.bank(n)
    notes, perm = annotations(n)
    texts = {a: {} for a in ARMS}
    detail = {}
    tok = corpus.render.TOKENIZER.encode_ordinary
    for k, picks in cfg["passages"].items():
        original = (
            corpus.INTRO + "\n\n" + "\n\n".join(bank[j]["text"] for j in picks)
            if picks
            else None
        )
        if original != old["retrieved"][k]:
            raise ValueError("Raw context differs from the registered retrieval")
        blocks = {a: [] for a in ARMS}
        lens = []
        for j in picks:
            entry = bank[j]
            header, _, code = entry["text"].partition("\n")
            if code != entry["content"]:
                raise ValueError("Malformed source header")
            note, wrong = notes[j], notes[perm[j]]
            for a, t in (("annotated", note), ("wrong_annotation", wrong)):
                blocks[a].append(
                    header
                    + "\n"
                    + ("Study description: " + t + "\n" if t else "")
                    + code
                )
            short = prefix(code, len(tok(note)))
            blocks["descriptions"].append(header + "\n" + note)
            blocks["raw_prefix"].append(header + "\n" + short)
            lens.append(
                {
                    "description": len(tok(note)),
                    "prefix": len(tok(short)),
                    "wrong_description": len(tok(wrong)),
                }
            )
        detail[k] = lens
        for a in ARMS:
            texts[a][k] = (
                corpus.INTRO + "\n\n" + "\n\n".join(blocks[a]) if picks else None
            )
    new = {
        **cfg,
        "arms": list(ARMS),
        "description_and_prefix_lengths": detail,
        "context_sha256": {
            a: {k: dependence.digest(v) if v else None for k, v in d.items()}
            for a, d in texts.items()
        },
        "method": "Fixed raw addresses with study-time annotations, compressed descriptions and equal-length raw prefixes",
    }
    freeze(folder / "config.json", new)
    return folder, (qs, texts, new)


def report(n, p):
    folder, x = design(n, p)
    ref, old = reference(n, p)
    arrays, groups, inv = ev.data_for_report(n, folder=folder, design=x)
    original, groups2, _ = ev.data_for_report(n, folder=ref, design=old)
    if (
        groups != groups2
        or x[2]["seed"] != old[2]["seed"]
        or x[2]["tasks"] != old[2]["tasks"]
    ):
        raise ValueError("Reference cohorts or seeds differ")
    pts, bs = oracle_locations.distribute(
        {**original, **arrays}, groups, n, "primary" if p == "documented" else p
    )
    result = ev.drop_unused(stats.interval_report(pts, bs, PAIRS))
    write_json(folder / "result.json", {**result, "inventory": inv})
    return pts, bs


async def main(only):
    groups = screen.GROUPS
    ex = {k: design(*k) for k in groups}
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                ev.run(
                    n,
                    s,
                    folder=f,
                    design=x,
                    share_draws=True,
                    observe=oracle_locations.observe,
                )
                for (n, _), (f, x) in ex.items()
            ]
        )
    per = {k: report(*k) for k in groups}
    combined = {}
    for p in ("primary", "secondary", "documented"):
        rows = [v for (_, g), v in per.items() if g == p]
        pts = {a: np.mean([v[0][a] for v in rows], axis=0) for a in rows[0][0]}
        bs = {
            m: {a: np.mean([v[1][m][a] for v in rows], axis=0) for a in pts}
            for m in ("task", "definition")
        }
        combined[p] = ev.drop_unused(stats.interval_report(pts, bs, PAIRS))
    pri = combined["primary"]["contrasts"]
    raw = pri["annotated minus retrieved"]["E2"]
    k5 = stats.ENDPOINTS.index("k5_passed")
    checks = {
        "two_primary_plus_lower_over_raw": raw["delta"] >= 2
        and raw["definition_95"][0] > 0,
        "beats_wrong": pri["annotated minus wrong_annotation"]["E2"]["delta"] > 0,
        "both_references_each": all(
            per[n, "primary"][0]["annotated"][0]
            > max(per[n, "primary"][0][b][0] for b in ("base", "sheet"))
            for n in agreement.REPOS
        ),
        "preserve_k5": all(
            per[n, "primary"][0]["annotated"][k5]
            >= per[n, "primary"][0]["base"][k5] - 0.05
            for n in agreement.REPOS
        ),
        "practical_and_dspy": all(
            combined[p]["contrasts"]["annotated minus " + b]["E2"]["delta"] >= 0
            for p in ("secondary", "documented")
            for b in ("base", "retrieved")
        ),
    }
    write_json(
        OUT / "analysis/decision.json",
        {"populations": combined, "checks": checks, "advance": all(checks.values())},
    )
    print("Fixed addresses, learned descriptions", raw, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
