"""Re-evaluate OPSD-2 using independent source definitions, fresh base draws and swapped weights."""

import argparse
import asyncio
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement
from ..train import dependence
from . import checkpoint_explanation as ck
from . import explanation_eval as ev
from . import explanation_pool as pool
from . import explanation_sensitivity as sensitivity
from . import memory_replica_report as stats
from . import paired_behavior as pb
from . import paired_note_eval as paired
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/closed-transfer-v1"
GROUPS = ("controls", "own", "swap")
PAIRS = (("own", "base"), ("own", "sheet"), ("own", "swap"), ("swap", "base"))


def design(n, group):
    old = pool.read(pool.OUT / n / "questions.json")
    fresh = pool.read(paired.OUT / n / "questions.json")
    primary = {
        k: v
        for k, v in old.items()
        if k not in sensitivity.FLAGGED[n]
        and not v["definition"].endswith("::cullStagedAttachments")
    }
    discovery = {k: v for k, v in fresh.items() if k.endswith("-unnamed")}
    if len(primary) != {"commerce": 22, "openbot": 10}[n] or {
        v["definition"] for v in primary.values()
    } & {v["definition"] for v in discovery.values()}:
        raise ValueError("Independent population count or source separation changed")
    q = {**primary, **discovery}
    path = ROOT / "runs/direct-k5/cheatsheets"
    sheet = (path / (n + ".md")).read_text()
    if sheet.strip() != pool.read(path / (n + ".json"))["answer"].strip():
        raise ValueError("Sheet mismatch")
    records = {
        k: {
            "definition": v["definition"],
            "question_sha256": dependence.digest(v["question"]),
            "rubric_sha256": dependence.digest(json.dumps(v, sort_keys=True)),
            "cohort": "independent" if k in primary else "discovery",
        }
        for k, v in q.items()
    }
    cfg = {
        "model": MODEL,
        "commit": CODEBASES[n].commit,
        "seed": 24977,
        "samples": 4,
        "budgets": [0, 5],
        "effort": 500,
        "tool_effort": 900,
        "temperature": 1,
        "window": 65536,
        "max_tokens": 65536,
        "tasks": records,
        "sheet_sha256": dependence.digest(sheet),
        "judge_model": MODEL,
    }
    if group == "controls":
        ss = {"base": dict.fromkeys(q), "sheet": dict.fromkeys(q, sheet)}
    else:
        source = (
            n
            if group == "own"
            else next(other for other in agreement.REPOS if other != n)
        )
        trained = ck.design(source, "closed")[2]
        cfg.update(
            sampler_checkpoint=trained["sampler_checkpoint"],
            trained_on=source,
            updates=trained["updates"],
        )
        ss = {group: dict.fromkeys(q)}
    freeze(OUT / group / n / "config.json", cfg)
    return q, ss, cfg


async def one(n, group, service, judge):
    design_cfg = design(n, group)
    config = design_cfg[2]
    model = (
        await service.create_sampling_client(model_path=config["sampler_checkpoint"])
        if group != "controls"
        else judge
    )
    await ev.run(
        n, model, folder=OUT / group / n, design=design_cfg, judge_sampler=judge
    )
    print("complete", n, group, flush=True)


def report():
    pooled = {}
    reps = {}
    for n in agreement.REPOS:
        arrays = {}
        inv = {}
        for group in GROUPS:
            cfg = design(n, group)
            q, ss, manifest = cfg
            root = OUT / group / n
            keys = {
                (a, k, b, i)
                for a in ss
                for k in q
                for b in manifest["budgets"]
                for i in range(manifest["samples"])
            }
            for file, field, target in (
                ("grades.jsonl", "judge_model", MODEL),
                (
                    "answers.jsonl",
                    "sampler_checkpoint",
                    manifest.get("sampler_checkpoint"),
                ),
            ):
                rows = ledger(root / file, ["arm", "task", "budget", "sample"], keys)
                if rows.keys() != keys or any(
                    r.get(field) != target or r.get("reused") for r in rows.values()
                ):
                    raise ValueError("Replication provenance mismatch")
            part, defs, counts = ev.data_for_report(n, folder=root, design=cfg)
            arrays.update(part)
            inv.update(counts)
        repo = {"inventory": inv}
        for cohort in ("independent", "discovery"):
            ids = [
                i
                for i, k in enumerate(sorted(q))
                if manifest["tasks"][k]["cohort"] == cohort
            ]
            family = sorted({defs[i] for i in ids})
            xs = {
                a: np.stack(
                    [x[[i for i in ids if defs[i] == d]].mean(axis=0) for d in family]
                )
                for a, x in arrays.items()
            }
            pt, bs = stats.distribution(
                xs, family, agreement.seed("closed-replicate", n, cohort)
            )
            pooled[n, cohort] = (pt, bs)
            rep = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
            rep.update(definitions=len(family), questions=len(ids))
            repo[cohort] = rep
        reps[n] = repo
        write_json(OUT / "analysis" / (n + ".json"), repo)
        print(
            n,
            {
                g: {a: round(x["E2"], 2) for a, x in repo[g]["conditions"].items()}
                for g in ("independent", "discovery")
            },
            flush=True,
        )
    summary = {}
    for cohort in ("independent", "discovery"):
        pt = {
            a: np.mean([pooled[n, cohort][0][a] for n in agreement.REPOS], axis=0)
            for a in arrays
        }
        bs = {
            b: {
                a: np.mean(
                    [pooled[n, cohort][1][b][a] for n in agreement.REPOS], axis=0
                )
                for a in arrays
            }
            for b in ("task", "definition")
        }
        summary[cohort] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    effect = summary["independent"]["contrasts"]["own minus base"]["E2"]
    adv = (
        effect["delta"] >= 3
        and effect["definition_95"][0] > 0
        and summary["discovery"]["contrasts"]["own minus base"]["E2"]["delta"] > 0
    )
    for n, r in reps.items():
        c = r["independent"]["conditions"]
        adv = (
            adv
            and c["own"]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"])
            and c["own"]["k5_passed"] >= c["base"]["k5_passed"] - 0.05
        )
    specific = (
        summary["independent"]["contrasts"]["own minus swap"]["E2"]["definition_95"][0]
        > 0
    )
    summary.update(advance=bool(adv), specific=bool(specific))
    write_json(OUT / "analysis" / "decision.json", summary)
    print(
        "primary", effect, "advance", adv, "specificity criterion", specific, flush=True
    )


async def main(only):
    if not only:
        load_dotenv(ROOT / ".env")
        service = tinker.ServiceClient()
        judge = await service.create_sampling_client(base_model=MODEL)
        await pb.run_all(
            [one(n, g, service, judge) for n in agreement.REPOS for g in GROUPS]
        )
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
