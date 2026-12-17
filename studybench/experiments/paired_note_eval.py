"""Evaluate selective source memory on newly written paired questions about disjoint definitions."""

import argparse
import asyncio
import json
from collections import Counter

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement
from ..train import dependence
from . import (
    explanation_eval as ev,
)
from . import (
    explanation_pool as pool,
)
from . import (
    memory_replica_report as stats,
)
from . import (
    paired_behavior as pb,
)
from . import (
    selective_notes as method,
)
from .opening_query import freeze

OUT = pb.OUT
SEED = 18761


def design(name):
    root = OUT / name
    if not pool.read(OUT / "analysis" / "calibration.json")["advance"]:
        raise ValueError("Independent question calibration failed")
    semantic = pool.read(method.OUT / "analysis" / "decision.json")["advance"]
    questions = pool.read(root / "questions.json")
    bank, chosen = method.study_data(name)
    threshold = pool.read(method.OUT / name / "cutoff.json")["threshold"]
    sheetroot = ROOT / "runs/direct-k5/cheatsheets"
    full = (sheetroot / (name + ".md")).read_text()
    if full.strip() != pool.read(sheetroot / (name + ".json"))["answer"].strip():
        raise ValueError("Cheatsheet version mismatch")
    sheets = {
        a: {}
        for a in ["base", "sheet", "literal"] + (["selective"] if semantic else [])
    }
    records = {}
    for k, q in sorted(questions.items()):
        records[k] = {
            "definition": q["definition"],
            "question_sha256": dependence.digest(q["question"]),
            "rubric_sha256": dependence.digest(json.dumps(q, sort_keys=True)),
            "selected": {},
        }
        sheets["base"][k] = None
        sheets["sheet"][k] = full
        for arm in sheets.keys() - {"base", "sheet"}:
            doc = method.select(
                bank,
                chosen["index"],
                q["question"],
                threshold if arm == "selective" else None,
            )
            sheets[arm][k] = (
                bank[doc]["locator"] + "\n" + bank[doc]["note"] if doc else None
            )
            records[k]["selected"][arm] = doc
    cfg = {
        "model": MODEL,
        "commit": CODEBASES[name].commit,
        "budgets": [0, 5],
        "samples": 2,
        "seed": SEED,
        "effort": 500,
        "tool_effort": 900,
        "temperature": 1,
        "window": 65536,
        "max_tokens": 65536,
        "sheet_sha256": dependence.digest(full),
        "tasks": records,
        "arms": list(sheets),
        "threshold": threshold,
    }
    freeze(root / "evaluation.json", cfg)
    return questions, sheets, cfg


def standardize(arrays, keys, cov, pop):
    # Within each stratum, each reviewed definition receives equal weight.
    levels = sorted(set(cov))
    if set(levels) != set(pop):
        return {"estimable": False}
    weights = np.array([pop[level] / cov.count(level) for level in cov])
    weights /= weights.sum()
    return {
        "estimable": True,
        "conditions": {
            arm: {
                k: float(v)
                for k, v in zip(
                    stats.ENDPOINTS,
                    stats.endpoints(np.einsum("t,tbm->bm", weights, x)[None])[0],
                    strict=True,
                )
                if "strict" not in k
            }
            for arm, x in arrays.items()
        },
        "definitions": len(keys),
    }


def report():
    points, draws = {}, {}
    all_repos = {}
    for name in agreement.REPOS:
        root = OUT / name
        q, sheets, cfg = design(name)
        arrays, defs, inv = ev.data_for_report(
            name, folder=root, design=(q, sheets, cfg)
        )
        frame = pool.read(root / "config.json")["frame"]
        pop = Counter(r["record_in_bank"] for r in frame.values())
        pairs = [
            (a, b)
            for a in sheets
            if a not in ("base", "sheet")
            for b in ("base", "sheet")
        ]
        if "selective" in sheets:
            pairs.append(("selective", "literal"))
        repo = {
            "frame_coverage": {str(k): v for k, v in pop.items()},
            "inventory": inv,
            "variants": {},
        }
        for label in ("named", "unnamed"):
            ids = [i for i, k in enumerate(sorted(q)) if k.endswith("-" + label)]
            keys = [sorted(q)[i] for i in ids]
            d = [defs[i] for i in ids]
            if len(d) != len(set(d)):
                raise ValueError(
                    "A definition appears twice in a presentation condition"
                )
            cov = [frame[k]["record_in_bank"] for k in d]
            sub = {a: x[ids] for a, x in arrays.items()}
            pt, bs = stats.distribution(sub, d, agreement.seed("paired-notes-ci", name))
            points[name, label] = pt
            draws[name, label] = bs
            s = ev.drop_unused(stats.interval_report(pt, bs, pairs))
            s["frame_weighted"] = standardize(sub, keys, cov, pop)
            s["assignments"] = {
                arm: {
                    "nonempty": sum(
                        cfg["tasks"][k]["selected"][arm] is not None for k in keys
                    ),
                    "exact": sum(
                        cfg["tasks"][k]["selected"][arm] == q[k]["definition"]
                        for k in keys
                    ),
                }
                for arm in sheets.keys() - {"base", "sheet"}
            }
            s["covered"] = sum(cov)
            s["definitions"] = len(keys)
            repo["variants"][label] = s
        all_repos[name] = repo
        write_json(root / "result.json", repo)
    pooled = {}
    for label in ("named", "unnamed"):
        pt = {
            a: np.mean([points[n, label][a] for n in agreement.REPOS], axis=0)
            for a in sheets
        }
        bs = {
            g: {
                a: np.mean([draws[n, label][g][a] for n in agreement.REPOS], axis=0)
                for a in sheets
            }
            for g in ("task", "definition")
        }
        pooled[label] = ev.drop_unused(stats.interval_report(pt, bs, pairs))
    arm = "selective" if "selective" in sheets else "literal"
    ctr = pooled["unnamed"]["contrasts"][arm + " minus base"]["E2"]
    ok = ctr["delta"] >= 3 and ctr["definition_95"][0] > 0
    for n, r in all_repos.items():
        s = r["variants"]["unnamed"]["conditions"]
        ok = (
            ok
            and s[arm]["E2"] > max(s["base"]["E2"], s["sheet"]["E2"])
            and s[arm]["k5_passed"] >= s["base"]["k5_passed"] - 0.05
        )
        print(
            n,
            {
                l: {
                    a: round(v["E2"], 2)
                    for a, v in r["variants"][l]["conditions"].items()
                }
                for l in pooled
            },
            flush=True,
        )
    write_json(
        OUT / "analysis" / "comparison.json",
        {"variants": pooled, "candidate": arm, "advance": bool(ok)},
    )
    print("unnamed vs no study", ctr, "advance", ok, flush=True)


async def main(only):
    if not only:
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await pb.run_all(
            [
                ev.run(n, sampler, folder=OUT / n, design=design(n), share_draws=True)
                for n in agreement.REPOS
            ]
        )
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
