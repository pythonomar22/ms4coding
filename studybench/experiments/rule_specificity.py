"""Apply the unmodified complementary guides to independently assembled explanatory questions."""

import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, closed_transfer, rule_guides
from ..train import dependence
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/rule-guide-specificity-v1"
PAIRS = (
    ("mean_guides", "base"),
    ("mean_guides", "sheet"),
    ("A", "base"),
    ("B", "base"),
)


def design(n):
    q, _, cfg = closed_transfer.design(n, "controls")
    guides = read(rule_guides.OUT / n / "guides.json")
    sources = read(rule_guides.OUT / n / "study.json")["sources"]
    overlap = {}
    ss = {}
    for arm, v in guides.items():
        if dependence.digest(v["text"]) != v["sha256"]:
            raise ValueError("Guide text changed")
        ss[arm] = dict.fromkeys(q, v["text"])
        chosen = [sources[k] for k in v["families"]]
        overlap[arm] = {}
        for k, item in q.items():
            path, symbol = item["definition"].split("::", 1)
            overlap[arm][k] = {
                "file": any(path == r["path"] for r in chosen),
                "symbol": any(
                    path == r["path"]
                    and symbol.split(".")[-1] in r["symbol"].split(" / ")
                    for r in chosen
                ),
            }
    cfg = {
        **cfg,
        "guides": {a: v["sha256"] for a, v in guides.items()},
        "overlap": overlap,
    }
    freeze(OUT / n / "config.json", cfg)
    return q, ss, cfg


def report():
    pooled = {}
    for n in agreement.REPOS:
        design_cfg = design(n)
        ref = closed_transfer.design(n, "controls")
        q, _, cfg = design_cfg
        arrays, defs, inv = ev.data_for_report(n, folder=OUT / n, design=design_cfg)
        others, old_defs, old_inv = ev.data_for_report(
            n, folder=closed_transfer.OUT / "controls" / n, design=ref
        )
        if old_defs != defs or cfg["tasks"] != ref[2]["tasks"]:
            raise ValueError("Control population differs")
        arrays.update(others)
        repo = {
            "inventory": {**inv, **old_inv},
            "overlap": {
                a: {m: sum(r[m] for r in rows.values()) for m in ("file", "symbol")}
                for a, rows in cfg["overlap"].items()
            },
        }
        for cohort in ("all", "independent", "discovery"):
            ids = [
                i
                for i, k in enumerate(sorted(q))
                if cohort == "all" or cfg["tasks"][k]["cohort"] == cohort
            ]
            families = sorted({defs[i] for i in ids})
            xs = {
                a: np.stack(
                    [x[[i for i in ids if defs[i] == f]].mean(axis=0) for f in families]
                )
                for a, x in arrays.items()
            }
            pt, bs = stats.distribution(
                xs, families, agreement.seed("guide-specificity-ci", n, cohort)
            )
            for table in [pt, *bs.values()]:
                table["mean_guides"] = (table["A"] + table["B"]) / 2
            if cohort == "all":
                pooled[n] = pt, bs
            repo[cohort] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
            repo[cohort].update(questions=len(ids), families=len(families))
        write_json(OUT / n / "result.json", repo)
    pt = {a: np.mean([p[a] for p, _ in pooled.values()], axis=0) for a in pooled[n][0]}
    bs = {
        c: {a: np.mean([s[c][a] for _, s in pooled.values()], axis=0) for a in pt}
        for c in ("task", "definition")
    }
    rep = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    rep["advance"] = bool(
        rep["contrasts"]["mean_guides minus base"]["E2"]["definition_95"][0] > 0
        and all(
            (r := read(OUT / n / "result.json")["all"]["conditions"])["mean_guides"][
                "E2"
            ]
            > max(r["base"]["E2"], r["sheet"]["E2"])
            and r["mean_guides"]["k5_passed"] >= r["base"]["k5_passed"] - 0.05
            for n in agreement.REPOS
        )
    )
    write_json(OUT / "analysis/decision.json", rep)
    print(
        "Wide population",
        rep["advance"],
        rep["contrasts"]["mean_guides minus base"]["E2"],
        flush=True,
    )


async def main():
    if not read(rule_guides.OUT / "analysis/decision.json")["advance"]:
        raise ValueError("Execution transfer gate did not qualify")
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all(
        [ev.run(n, s, folder=OUT / n, design=design(n)) for n in agreement.REPOS]
    )
    report()


if __name__ == "__main__":
    asyncio.run(main())
