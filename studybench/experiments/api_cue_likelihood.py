"""Measure likelihood of the first mention of a required repository symbol in a verified target."""

import ast
import asyncio
import math
import re

import numpy as np
import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from ..practice import graph
from ..run import write_json
from . import agreement, api_cues, effort_pool, rehearsal_train
from ..train import render
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = api_cues.OUT / "likelihood"
METRICS = ("first_symbol", "visible", "whole")


def imported_names(n, imports):
    if n == "commerce":
        return sorted(
            {
                a.name
                for stmt in ast.walk(ast.parse(imports))
                if isinstance(stmt, ast.ImportFrom)
                for a in stmt.names
                if a.name != "*"
            }
        )
    tree = graph.ts_parser(".ts").parse(imports.encode())
    return sorted(
        {
            x.child_by_field_name("name").text.decode()
            for x in graph.descendants(tree.root_node)
            if x.type == "import_specifier"
        }
    )


def first_mentions(target, names, prompt):
    """Return native token indices for whole identifiers; offsets are UTF-8 bytes."""
    offsets = []
    pos = 0
    for token in target:
        b = (
            render.TOKENIZER.decode_bytes([token])
            if token < render.SPECIAL_FROM
            else b" "
        )
        offsets.append((pos, pos + len(b), b))
        pos += len(b)
    raw = b"".join(b for _, _, b in offsets)
    split = render.split_point(target)
    answer = b"".join(v for _, _, v in offsets[split:])
    found = {}
    for name in names:
        pattern = rb"(?<!\w)" + re.escape(name.encode()) + rb"(?!\w)"
        if re.search(pattern, prompt.encode()) or not re.search(pattern, answer):
            continue
        match = re.search(pattern, raw)
        found[name] = [
            i
            for i, (lo, hi, _) in enumerate(offsets)
            if lo < match.end()
            and hi > match.start()
            and target[i] < render.SPECIAL_FROM
        ]
    return found


async def evaluate(n, models):
    qs, _, source, _, _ = api_cues.frame(n)
    records, _ = rehearsal_train.dataset(n)
    observed = {}
    targets = {}
    for k, t in qs.items():
        rec = records.get("0|" + k)
        if not rec:
            continue
        target = rec["target"]
        indices = first_mentions(
            target, imported_names(n, source[k]["imports"]), t.question
        )
        if indices:
            observed[k] = {
                "first": indices,
                "split": render.split_point(target),
                "target_sha256": rec["target_sha256"],
            }
            targets[k] = target
    root = OUT / n
    freeze(root / "manifest.json", observed)
    keys = {(k, a) for k in observed for a in api_cues.ARMS}
    dest = root / "scores.jsonl"
    done = ledger(dest, ["task", "arm"], keys)

    async def one(k, a):
        model = models[1 if a.startswith("trained_") else 0]
        cfg, _, prompts, _, _ = api_cues.design(n, a)
        context = prompts[k, 0, 500][0]
        target = targets[k]
        rec = records["0|" + k]
        if (
            a == "full"
            and context != rec["teacher"]
            or a in ("plain", "trained_plain")
            and context != rec["student"]
        ):
            raise ValueError("Native target context differs")
        lp = await model.compute_logprobs(
            types.ModelInput.from_ints(context + target),
            prompt_logprobs_last_n=len(target),
        )
        probs = np.array(lp[-len(target) :], dtype=float)
        if len(probs) != len(target) or not np.isfinite(probs).all():
            raise ValueError("Incomplete native token likelihoods")
        spans = observed[k]["first"]
        first = {s: float(probs[idx].mean()) for s, idx in spans.items()}
        visible = [
            i
            for i, t in enumerate(target)
            if i >= observed[k]["split"] and t < render.SPECIAL_FROM
        ]
        metrics = [
            float(np.mean(list(first.values()))),
            float(probs[visible].mean()),
            float(probs.mean()),
        ]
        agreement.append(
            dest,
            {
                "task": k,
                "arm": a,
                "by_symbol": first,
                **dict(zip(METRICS, metrics, strict=True)),
                "model": cfg["model"],
                "input_tokens": len(context) + len(target),
                "prompt_sha256": effort_pool.token_digest(context),
                "target_sha256": rec["target_sha256"],
            },
        )

    await run_all([one(k, a) for k, a in sorted(keys - done.keys())])
    rows = ledger(dest, ["task", "arm"], keys)
    if rows.keys() != keys or any(
        r["target_sha256"] != observed[k]["target_sha256"]
        or r["prompt_sha256"]
        != api_cues.design(n, a)[0]["tasks"][k]["views"]["0"]["prompt_sha256"]
        or r["model"] != api_cues.design(n, a)[0]["model"]
        or not all(math.isfinite(r[m]) for m in METRICS)
        for (k, a), r in rows.items()
    ):
        raise ValueError("Likelihood records do not match assigned source")
    ids = sorted(observed)
    arrays = {
        a: np.array([[rows[k, a][m] for m in METRICS] for k in ids])
        for a in api_cues.ARMS
    }
    draws = np.random.default_rng(agreement.seed("first-symbol-ci", n)).integers(
        0, len(ids), size=(5000, len(ids))
    )
    pt = {a: x.mean(axis=0) for a, x in arrays.items()}
    bs = {a: x[draws].mean(axis=1) for a, x in arrays.items()}
    res = summarize(pt, bs)
    res.update(
        tasks=len(ids),
        symbols=sum(len(r["first"]) for r in observed.values()),
        first_in_reasoning=sum(
            min(idx) < r["split"]
            for r in observed.values()
            for idx in r["first"].values()
        ),
    )
    write_json(root / "result.json", res)
    return pt, bs


def summarize(pt, bs):
    conditions = {a: dict(zip(METRICS, x.tolist(), strict=True)) for a, x in pt.items()}
    comparisons = [
        ("cue", "plain"),
        ("cue", "rotated"),
        ("full", "plain"),
        ("trained_plain", "plain"),
        ("trained_cue", "cue"),
        ("trained_cue", "trained_plain"),
    ]
    contrasts = {}
    for a, b in comparisons:
        diff = pt[a] - pt[b]
        ci = np.quantile(bs[a] - bs[b], [0.025, 0.975], axis=0).T
        contrasts[a + " minus " + b] = {
            m: {"delta": float(diff[i]), "task_95": ci[i].tolist()}
            for i, m in enumerate(METRICS)
        }
    return {"conditions": conditions, "contrasts": contrasts}


async def main():
    load_dotenv(ROOT / ".env")
    service = tinker.ServiceClient()
    models = await run_all(
        [service.create_sampling_client(base_model=MODEL)]
        + [
            service.create_sampling_client(model_path=api_cues.frame(n)[-1])
            for n in agreement.REPOS
        ]
    )
    values = await run_all(
        [
            evaluate(n, (models[0], s))
            for n, s in zip(agreement.REPOS, models[1:], strict=True)
        ]
    )
    pt = {a: np.mean([p[a] for p, _ in values], axis=0) for a in api_cues.ARMS}
    bs = {a: np.mean([b[a] for _, b in values], axis=0) for a in api_cues.ARMS}
    result = summarize(pt, bs)
    write_json(OUT / "analysis/result.json", result)
    print({c: v["first_symbol"] for c, v in result["contrasts"].items()}, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
