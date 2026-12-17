"""Compare complete fixed guides with their identical locator lists, without note prose."""

import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, rule_guides, rule_report, rule_transfer
from ..train import dependence
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/executable-rule-locators-v1"


def sheets(study, guides):
    return {
        "locator_" + a: "\n\n".join(
            study["sources"][f]["path"] + " — " + study["sources"][f]["symbol"]
            for f in g["families"]
        )
        for a, g in guides.items()
    }


def config(n):
    qs, _, orig = rule_transfer.design(n)
    d = rule_guides.OUT / n
    texts = sheets(read(d / "study.json"), read(d / "guides.json"))
    cfg = {**orig, "sheets": {k: dependence.digest(v) for k, v in texts.items()}}
    freeze(OUT / n / "config.json", cfg)
    return qs, texts, cfg


def report():
    pooled = {}
    for n in agreement.REPOS:
        root = OUT / n
        qs, texts, _ = config(n)
        fs = sorted({q["family"] for q in qs.values()})
        data = {}
        for d, arms in ((rule_guides.OUT / n, rule_transfer.ARMS), (root, texts)):
            keys = {
                (a, k, b, i) for a in arms for k in qs for b in (0, 5) for i in (0, 1)
            }
            rows = ledger(d / "episodes.jsonl", rule_transfer.FIELDS, keys)
            if rows.keys() != keys:
                raise ValueError("Incomplete locator comparison")
            for a in arms:
                data[a] = np.array(
                    [
                        [
                            [
                                np.mean(vals)
                                for vals in zip(
                                    *[
                                        (100 * r["credit"], r["cost"])
                                        for (arm, task, budget, _), r in rows.items()
                                        if arm == a
                                        and qs[task]["family"] == f
                                        and budget == b
                                    ],
                                    strict=True,
                                )
                            ]
                            for b in (0, 5)
                        ]
                        for f in fs
                    ]
                )

        def aggregate(w, data=data):
            ep = {
                a: rule_report.endpoints(np.einsum("rf,fbm->rbm", w, v))
                for a, v in data.items()
            }
            full = (ep["A"] + ep["B"]) / 2
            locator = (ep["locator_A"] + ep["locator_B"]) / 2
            return {
                "full": full,
                "locator": locator,
                "base": ep["base"],
                "full_minus_locator": full - locator,
                "locator_minus_base": locator - ep["base"],
            }

        point = aggregate(np.full((1, len(fs)), 1 / len(fs)))
        draws = aggregate(
            np.random.default_rng(agreement.seed("rule-locator-ci", n)).multinomial(
                len(fs), np.ones(len(fs)) / len(fs), size=5000
            )
            / len(fs)
        )

        def result(p, bs):
            return {
                k: {
                    m: {
                        "mean": float(v[0, i]),
                        "family_95": np.percentile(bs[k][:, i], [2.5, 97.5]).tolist(),
                    }
                    for i, m in enumerate(rule_report.METRICS)
                }
                for k, v in p.items()
            }

        write_json(root / "result.json", result(point, draws))
        pooled[n] = point, draws
    pt, bs = (
        {k: np.mean([v[i][k] for v in pooled.values()], axis=0) for k in point}
        for i in (0, 1)
    )
    r = result(pt, bs)
    write_json(OUT / "analysis/result.json", r)
    print("Full minus locator", r["full_minus_locator"]["E2"], flush=True)


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all(
        [
            rule_transfer.run(n, s, folder=OUT / n, experiment=config(n))
            for n in agreement.REPOS
        ]
    )
    report()


if __name__ == "__main__":
    asyncio.run(main())
