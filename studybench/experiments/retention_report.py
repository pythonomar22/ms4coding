"""Replay saved behavioral outputs and quantify retention of the verified written targets."""

import gzip
import json
from collections import Counter
from statistics import fmean

import numpy as np

from ..expertise import expertise
from . import agreement, effort_pool, worked
from ..train import dependence
from . import worked_retention as run
from .agreement_stats import strict_credit
from .opening_query import freeze, ledger

METRICS = ("passed", "strict", "fully_verified", "cost", "empty", "truncated")


def interval(values, weights):
    v = np.asarray(values, dtype=float)
    return {
        "delta": float(np.mean(v)),
        "task_95": np.quantile(weights @ v, [0.025, 0.975]).tolist(),
    }


def verify(name):
    cfg, tasks, prompts, prefix, witnesses, pairs = run.prepare(name)
    root = run.OUT / name
    keys = {
        (k, b, m, f, i)
        for k in tasks
        for b in (0, 5)
        for m in run.MODELS
        for f in run.FORMATS
        for i in range(run.DRAWS)
    }
    nkeys = {(k, b, m) for k in tasks for b in (0, 5) for m in run.MODELS}
    rows = ledger(
        root / "scores.jsonl", ["task", "budget", "model", "format", "draw"], keys
    )
    losses = ledger(root / "likelihoods.jsonl", ["task", "budget", "model"], nkeys)
    if rows.keys() != keys or losses.keys() != nkeys:
        raise ValueError("Incomplete retention experiment")
    for (k, b, m, f, i), r in rows.items():
        ids, parser = prompts[k, b, 900]
        header = worked.HEADER if f == "prefill" else []
        reused = m == "base" and f == "ordinary"
        path = (
            effort_pool.artifact(effort_pool.OUT / name, k, b, 900, i)
            if reused
            else run.sample_path(root, k, b, m, f, i)
        )
        with gzip.open(path, "rt") as stream:
            saved = json.load(stream)
        tokens = saved["tokens"]
        message = run.decoded_reply(parser, header, tokens, saved["truncated"])
        pi, po = prefix[k, b]
        if (
            len(ids) + len(header) != r["input_tokens"]
            or len(tokens) != r["output_tokens"]
            or (len(ids) + len(header) + pi) / 6 + po + len(tokens) != r["cost"]
            or r["empty"] != bool(not message["content"].strip())
            or r["tool_reply"] != bool(message.get("tool_calls"))
            or effort_pool.token_digest(tokens) != r["tokens_sha256"]
            or dependence.digest(message["content"]) != r["answer_sha256"]
            or r["truncated"] != saved["truncated"]
            or r["normal_end"] != (tokens[-len(worked.END) :] == worked.END)
            or r["seed"] != cfg["tasks"][k]["views"][str(b)]["seeds"][i]
            or reused != r["reused"]
            or not r["calibrated"]
            or witnesses[k]["status"] != "calibrated"
        ):
            raise ValueError("A sampled continuation differs from its grade or cost")
        r["strict"] = strict_credit(r)
        r["fully_verified"] = bool(
            r["strict"] == 1
            and r["normal_end"]
            and not r["empty"]
            and not r["truncated"]
            and not r["tool_reply"]
        )
    for (k, b, m), r in losses.items():
        target = pairs[k].texts["verified"]
        if (
            r["target_sha256"] != effort_pool.token_digest(target)
            or r["tokens"] != len(target)
            or r["input_tokens"]
            != len(pairs[k].contexts[0 if b == 0 else 1]) + len(target)
            or not np.isfinite(r["nll_sum"])
        ):
            raise ValueError("A likelihood replay differs from its training target")
    return cfg, rows, losses


def summarize(name):
    cfg, rows, losses = verify(name)
    cohort = sorted(cfg["tasks"])
    report = {
        "inventory": {
            "questions": len(cohort),
            "rows": len(rows),
            "reused": sum(r["reused"] for r in rows.values()),
            "likelihood_replays": len(losses),
            "likelihood_input": sum(r["input_tokens"] for r in losses.values()),
            "fresh_inputs": sum(
                r["input_tokens"] for r in rows.values() if not r["reused"]
            ),
            "fresh_outputs": sum(
                r["output_tokens"] for r in rows.values() if not r["reused"]
            ),
            "grade_timeouts": sum(r.get("exit") == -9 for r in rows.values()),
            "audit_status": dict(Counter(r["audit"]["status"] for r in rows.values())),
        },
        "slices": {},
    }
    for label, tasks in [
        ("all", cohort),
        (
            "different_targets",
            [k for k in cohort if not cfg["tasks"][k]["identical_targets"]],
        ),
        (
            "identical_targets",
            [k for k in cohort if cfg["tasks"][k]["identical_targets"]],
        ),
    ]:
        if not tasks:
            continue
        n = len(tasks)
        rng = np.random.default_rng(501)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
        sect = {
            "tasks": n,
            "conditions": {},
            "contrasts": {},
            "header_interaction": {},
            "verified_target_nll": {},
            "nll_contrasts": {},
        }
        arrays = {}
        nll = {}
        for b in (0, 5):
            for m in run.MODELS:
                ls = [losses[k, b, m] for k in tasks]
                nll[b, m] = np.array([r["nll_sum"] / r["tokens"] for r in ls])
                sect["verified_target_nll"][f"{b}/{m}"] = {
                    "task_mean": float(nll[b, m].mean()),
                    "token_mean": sum(r["nll_sum"] for r in ls)
                    / sum(r["tokens"] for r in ls),
                }
                for f in run.FORMATS:
                    a = np.array(
                        [
                            [
                                fmean(
                                    rows[k, b, m, f, i][metric]
                                    for i in range(run.DRAWS)
                                )
                                for metric in METRICS
                            ]
                            for k in tasks
                        ]
                    )
                    arrays[b, m, f] = a
                    sect["conditions"][f"{b}/{m}/{f}"] = dict(
                        zip(METRICS, a.mean(axis=0).tolist(), strict=True)
                    )
            for ref, alt in (
                ("base", "verified"),
                ("base", "unfiltered"),
                ("unfiltered", "verified"),
            ):
                contrast = f"{b}/{alt} minus {ref}"
                sect["nll_contrasts"][contrast] = interval(
                    nll[b, alt] - nll[b, ref], weights
                )
                for f in run.FORMATS:
                    diff = arrays[b, alt, f] - arrays[b, ref, f]
                    sect["contrasts"][f"{contrast}/{f}"] = {
                        metric: interval(diff[:, j], weights)
                        for j, metric in enumerate(METRICS)
                    }
                interaction = (
                    arrays[b, alt, "prefill"] - arrays[b, ref, "prefill"]
                ) - (arrays[b, alt, "ordinary"] - arrays[b, ref, "ordinary"])
                sect["header_interaction"][contrast] = {
                    metric: interval(interaction[:, j], weights)
                    for j, metric in enumerate(METRICS[:3])
                }
        sect["expertise"] = {}
        for m in run.MODELS:
            for f in run.FORMATS:
                means = [sect["conditions"][f"{b}/{m}/{f}"] for b in (0, 5)]
                sect["expertise"][f"{m}/{f}"] = {
                    metric: expertise([(r["cost"], 100 * r[metric]) for r in means])
                    for metric in ("passed", "strict")
                }
        report["slices"][label] = sect
    freeze(run.OUT / name / "summary.json", report)
    return report


if __name__ == "__main__":
    for n in agreement.REPOS:
        r = summarize(n)
        print(n, r["inventory"], flush=True)
