"""Test whether saved study checkpoints transfer at the original benchmark's terminal effort."""

import argparse
import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement, closed_transfer, coverage_eval, integration_eval
from . import checkpoint_explanation as ck
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/checkpoint-benchmark-effort-v1"
COHORTS = ("primary", "secondary")
GROUPS = ("controls", "closed", "closed_swap", "agentic", "agentic_swap")
PAIRS = [(a, b) for a in ("closed", "agentic") for b in ("base", "sheet", a + "_swap")]
PAIRS += [("closed_swap", "base"), ("agentic_swap", "base"), ("agentic", "closed")]


def treatment(n, group):
    source = (
        next(v for v in agreement.REPOS if v != n) if group.endswith("_swap") else n
    )
    family = "closed" if group.startswith("closed") else "all"
    return source, family


def design(n, cohort, group):
    folder = OUT / f"{n}-{cohort}" / group
    if cohort == "primary":
        qs, refs, cfg = closed_transfer.design(n, "controls")
        q = {k: v for k, v in qs.items() if cfg["tasks"][k]["cohort"] == "independent"}
    else:
        root = (integration_eval.TARGET if n == "openbot" else integration_eval.OUT) / n
        q, refs, cfg = integration_eval.design(n, folder=root)
    if any(
        e["path"].split("/", 1)[0] not in CORPORA[n].roots
        for v in q.values()
        for e in v["evidence"]
    ):
        raise ValueError("Question has evidence outside the declared target")
    cfg = {
        **cfg,
        "samples": 2,
        "final_effort": 900,
        "judge_model": MODEL,
        "tasks": {k: cfg["tasks"][k] for k in q},
    }
    cfg.pop("effort", None)
    if group == "controls":
        ss = {a: {k: text[k] for k in q} for a, text in refs.items()}
    else:
        source, family = treatment(n, group)
        weights = ck.design(source, family)[2]
        cfg.update(
            sampler_checkpoint=weights["sampler_checkpoint"],
            trained_on=source,
            updates=weights["updates"],
            training_run=weights["training_run"],
        )
        ss = {group: dict.fromkeys(q)}
    freeze(folder / "config.json", cfg)
    return folder, (q, ss, cfg)


def archived(n, cohort, group):
    if (n, cohort, group) == ("commerce", "secondary", "controls"):
        return ROOT / "runs/train/integration-effort-v1" / n
    return None


def validate(n, cohort, group, ex):
    folder, (q, ss, cfg) = ex
    prior = archived(n, cohort, group)
    src = prior or folder
    if prior:
        original = read(prior / "config.json")
        for k in (
            "commit",
            "model",
            "budgets",
            "samples",
            "window",
            "final_effort",
            "tool_effort",
            "temperature",
            "tasks",
            "seed",
            "sheet_sha256",
        ):
            if original[k] != cfg[k]:
                raise ValueError(f"Archived control disagrees on {k}")
    for file, field, expected in (
        ("answers.jsonl", "sampler_checkpoint", cfg.get("sampler_checkpoint")),
        ("grades.jsonl", "judge_model", None if prior else MODEL),
    ):
        rows = coverage_eval.source_rows(src, (q, ss, cfg), file)
        if any(r.get(field) != expected or r.get("reused") for r in rows.values()):
            raise ValueError(f"Unexpected checkpoint or grader in {src}")
    return ev.data_for_report(n, folder=src, design=(q, ss, cfg))


async def evaluate(n, cohort, group, ex, samplers, judge):
    root, exp = ex
    if not archived(n, cohort, group):
        sampler = judge if group == "controls" else samplers[treatment(n, group)]
        await ev.run(n, sampler, folder=root, design=exp, judge_sampler=judge)
    validate(n, cohort, group, ex)
    print("verified", n, cohort, group, flush=True)


def moderate(n, qs):
    coll = {}
    # Extract precisely the first two native draws from each four-draw reference.
    for orig, arms in (
        ("controls", {"base": "base", "sheet": "sheet"}),
        ("own", {"own": "closed"}),
        ("swap", {"swap": "closed_swap"}),
    ):
        root = closed_transfer.OUT / orig / n
        design_before = closed_transfer.design(n, orig)
        ev.data_for_report(n, folder=root, design=design_before)
        grid = read(root / "grid.json")["rows"]
        for old, a in arms.items():
            records = {
                (k, b, i): vals[:4]
                for g, k, b, i, *vals in grid
                if g == old and k in qs and i < 2
            }
            cells = np.array(
                [
                    [
                        np.mean([records[k, b, i] for i in range(2)], axis=0)
                        for b in (0, 5)
                    ]
                    for k in sorted(qs)
                ]
            )
            coll[a + "_moderate"] = cells[:, :, [0, 0, 1, 2, 3]]
    return coll


def report():
    by_repo = {}
    values = {}
    for n in agreement.REPOS:
        for cohort in COHORTS:
            arrays, inventory = {}, {}
            ids = None
            for group in GROUPS:
                ex = design(n, cohort, group)
                part, groups, inv = validate(n, cohort, group, ex)
                if ids is not None and groups != ids:
                    raise ValueError("Mismatched sources")
                ids = groups
                arrays.update(part)
                inventory.update(inv)
            comparisons = list(PAIRS)
            if cohort == "primary":
                arrays.update(moderate(n, ex[1][0]))
                comparisons += [
                    (a, a + "_moderate")
                    for a in ("base", "sheet", "closed", "closed_swap")
                ]
                unique = sorted(set(ids))
                arrays = {
                    a: np.stack(
                        [
                            x[[i for i, d in enumerate(ids) if d == g]].mean(axis=0)
                            for g in unique
                        ]
                    )
                    for a, x in arrays.items()
                }
            else:
                unique = ids
            pt, bs = stats.distribution(
                arrays,
                unique,
                agreement.seed("checkpoint-benchmark-effort-ci", n, cohort),
            )
            values[n, cohort] = pt, bs
            summary = ev.drop_unused(stats.interval_report(pt, bs, comparisons))
            summary.update(
                inventory=inventory, questions=len(ids), clusters=len(set(unique))
            )
            by_repo[n, cohort] = summary
            write_json(OUT / "analysis" / f"{n}-{cohort}.json", summary)
    pooled = {}
    for cohort in COHORTS:
        draws = [values[n, cohort] for n in agreement.REPOS]
        pt = {a: np.mean([v[a] for v, _ in draws], axis=0) for a in draws[0][0]}
        bs = {
            c: {a: np.mean([v[c][a] for _, v in draws], axis=0) for a in pt}
            for c in ("task", "definition")
        }
        comparisons = list(PAIRS)
        if cohort == "primary":
            comparisons += [
                (a, a + "_moderate") for a in ("base", "sheet", "closed", "closed_swap")
            ]
        summary = ev.drop_unused(stats.interval_report(pt, bs, comparisons))
        if cohort == "primary":
            # E2 is the first endpoint. Pair the same bootstrap replicate for this interaction.
            def interaction(xs):
                return (xs["closed"][..., 0] - xs["base"][..., 0]) - (
                    xs["closed_moderate"][..., 0] - xs["base_moderate"][..., 0]
                )

            summary["effort_interaction"] = {
                "delta": float(interaction(pt)),
                "definition_95": np.quantile(
                    interaction(bs["definition"]), [0.025, 0.975]
                ).tolist(),
            }
        pooled[cohort] = summary
    eff = pooled["primary"]["contrasts"]["closed minus base"]["E2"]
    cond = {key: r["conditions"] for key, r in by_repo.items()}
    checks = {
        "three_points_positive_lower": eff["delta"] >= 3
        and eff["definition_95"][0] > 0,
        "beat_each_control": all(
            c["closed"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])
            for (n, p), c in cond.items()
            if p == "primary"
        ),
        "retain_k5": all(
            c["closed"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
            for (n, p), c in cond.items()
            if p == "primary"
        ),
        "secondary_positive": all(
            c["closed"]["E2"] > c["base"]["E2"]
            for (n, p), c in cond.items()
            if p == "secondary"
        ),
    }
    specific = (
        pooled["primary"]["contrasts"]["closed minus closed_swap"]["E2"][
            "definition_95"
        ][0]
        > 0
    )
    write_json(
        OUT / "analysis/decision.json",
        {
            "pooled": pooled,
            "checks": checks,
            "qualifies": all(checks.values()),
            "specific": specific,
        },
    )
    print("Closed-book", eff, checks, "specific", specific, flush=True)


async def main(only):
    if not only:
        experiments = {
            (n, c, g): design(n, c, g)
            for n in agreement.REPOS
            for c in COHORTS
            for g in GROUPS
        }
        load_dotenv(ROOT / ".env")
        service = tinker.ServiceClient()
        keys = [(n, f) for n in agreement.REPOS for f in ("all", "closed")]
        clients = await run_all(
            [
                service.create_sampling_client(
                    model_path=ck.design(n, f)[2]["sampler_checkpoint"]
                )
                for n, f in keys
            ]
            + [service.create_sampling_client(base_model=MODEL)]
        )
        samplers = dict(zip(keys, clients[:-1], strict=True))
        await run_all(
            [
                evaluate(n, c, g, e, samplers, clients[-1])
                for (n, c, g), e in experiments.items()
            ]
        )
    report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    asyncio.run(main(ap.parse_args().report_only))
