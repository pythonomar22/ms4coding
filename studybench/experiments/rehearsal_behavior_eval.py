"""Test base and saved rehearsal checkpoints on fresh behavior predictions without writing code."""

import argparse
import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, api_cues, rule_report, rule_transfer
from ..train import dependence
from . import rehearsal_behavior as behavior
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

GROUPS = ("controls", "home", "swapped")
PAIRS = (
    ("home", "base"),
    ("home", "swapped"),
    ("home", "sheet"),
    ("note", "base"),
    ("note", "rotated"),
)
SEED = 492701


def design(n, g):
    root = behavior.OUT / n
    qs = read(root / "questions.json")
    cases, home = behavior.frame(n)
    other = next(x for x in agreement.REPOS if x != n)
    swapped = behavior.frame(other)[1]
    tasks = {q["family"] for q in qs.values()}
    notes = {k: cases[k]["note"] for k in sorted(tasks)}
    rotate = api_cues.rotation(n, notes)
    if g == "controls":
        d = ROOT / "runs/direct-k5/cheatsheets"
        sheet = (d / (n + ".md")).read_text()
        if sheet.strip() != read(d / (n + ".json"))["answer"].strip():
            raise ValueError("Original benchmark sheet changed")
        texts = {
            "base": None,
            "sheet": sheet,
            "note": {k: notes[q["family"]] for k, q in qs.items()},
            "rotated": {k: notes[rotate[q["family"]]] for k, q in qs.items()},
        }
        path = None
    else:
        texts = {g: None}
        path = home if g == "home" else swapped
    cfg = {
        "model": MODEL,
        "sampler_checkpoint": path,
        "seed": SEED,
        "samples": 2,
        "budgets": [0, 5],
        "final_effort": 900,
        "tool_effort": 900,
        "window": 65536,
        "temperature": 1,
        "questions": dependence.digest(behavior.api.wire(qs)),
        "text_digests": {
            a: {k: dependence.digest(t) for k, t in v.items()}
            if isinstance(v, dict)
            else dependence.digest(v)
            if v
            else None
            for a, v in texts.items()
        },
    }
    freeze(root / g / "config.json", cfg)
    return root / g, (qs, texts, cfg)


def summary(pt):
    conditions = {
        a: dict(zip(rule_report.METRICS, map(float, v[0]), strict=True))
        for a, v in pt.items()
    }
    pairs = {}
    for a, b in PAIRS:
        d = pt[a] - pt[b]
        pairs[a + " minus " + b] = {
            m: {
                "delta": float(d[0, i]),
                "file_95": np.quantile(d[1:, i], [0.025, 0.975]).tolist(),
            }
            for i, m in enumerate(rule_report.METRICS)
        }
    return {"conditions": conditions, "comparisons": pairs}


def report(n, experiments):
    arms = {}
    inv = {}
    qs = read(behavior.OUT / n / "questions.json")
    tasks = sorted({q["family"] for q in qs.values()})
    files = {q["family"]: q["file"] for q in qs.values()}
    f = sorted(set(files.values()))
    for root, ex in experiments:
        _, ss, cfg = ex
        keys = {(a, k, b, i) for a in ss for k in qs for b in (0, 5) for i in range(2)}
        rows = ledger(root / "episodes.jsonl", rule_transfer.FIELDS, keys)
        if rows.keys() != keys:
            raise ValueError("Missing behavior predictions")
        for a in ss:
            x = []
            for t in tasks:
                budgets = []
                for b in (0, 5):
                    group = [
                        r
                        for (arm, k, bud, _), r in rows.items()
                        if arm == a and qs[k]["family"] == t and bud == b
                    ]
                    for r in group:
                        score = rule_transfer.score(
                            r["answer"],
                            qs[r["task"]]["expected"],
                            r["failed"] or r["capped"],
                        )
                        if (
                            any(score[k] != r[k] for k in score)
                            or abs(sum(i / 6 + o for i, o in r["calls"]) - r["cost"])
                            > 1e-6
                            or r["seed"]
                            != agreement.seed(
                                "rule-transfer-answer",
                                cfg["seed"],
                                n,
                                r["task"],
                                b,
                                r["sample"],
                            )
                        ):
                            raise ValueError("Changed behavior score or episode")
                    budgets.append(
                        [
                            100 * np.mean([r["credit"] for r in group]),
                            np.mean([r["cost"] for r in group]),
                        ]
                    )
                x.append(budgets)
            arms[a] = np.array(x)
            group = [r for key, r in rows.items() if key[0] == a]
            inv[a] = {
                "episodes": len(group),
                "failed": sum(bool(r["failed"]) for r in group),
                "capped": sum(r["capped"] for r in group),
                "unparsed": sum(not r["parsed"] for r in group),
            }
    w = np.random.default_rng(
        agreement.seed("program-free-retention-files", n)
    ).multinomial(len(f), np.full(len(f), 1 / len(f)), size=5000)
    wt = np.concatenate((np.ones((1, len(f))), w))[
        :, [f.index(files[t]) for t in tasks]
    ]
    wt = wt / wt.sum(axis=1, keepdims=True)
    pts = {
        a: rule_report.endpoints(np.einsum("rn,nbm->rbm", wt, v))
        for a, v in arms.items()
    }
    r = summary(pts)
    direct = {q["family"]: q["had_direct_target"] for q in qs.values()}
    strata = {}
    for status in (True, False):
        ids = [i for i, k in enumerate(tasks) if direct[k] == status]
        if ids:
            strata[str(status)] = {
                "tasks": len(ids),
                "metrics": {
                    a: dict(
                        zip(
                            rule_report.METRICS,
                            map(float, rule_report.endpoints([v[ids].mean(axis=0)])[0]),
                            strict=True,
                        )
                    )
                    for a, v in arms.items()
                },
            }
    r.update(
        tasks=len(tasks), files=len(f), inventory=inv, direct_training_target=strata
    )
    write_json(behavior.OUT / n / "result.json", r)
    return pts, r


async def main(only):
    if not read(behavior.OUT / "analysis/supply.json")["advance"]:
        print(
            "Calibrated study cases did not qualify for a two-repository prediction trial",
            flush=True,
        )
        return
    ex = {(n, g): design(n, g) for n in agreement.REPOS for g in GROUPS}
    if not only:
        load_dotenv(ROOT / ".env")
        svc = tinker.ServiceClient()
        paths = sorted(
            {
                exp[2]["sampler_checkpoint"]
                for _, exp in ex.values()
                if exp[2]["sampler_checkpoint"]
            }
        )
        clients = await run_all(
            [svc.create_sampling_client(base_model=MODEL)]
            + [svc.create_sampling_client(model_path=p) for p in paths]
        )
        bypath = {None: clients[0], **dict(zip(paths, clients[1:], strict=True))}
        await run_all(
            [
                rule_transfer.run(
                    n,
                    bypath[experiment[2]["sampler_checkpoint"]],
                    folder=root,
                    experiment=experiment,
                )
                for (n, g), (root, experiment) in ex.items()
            ]
        )
    results = {n: report(n, [ex[n, g] for g in GROUPS]) for n in agreement.REPOS}
    pts = {
        a: np.mean([r[0][a] for r in results.values()], axis=0)
        for a in results[agreement.REPOS[0]][0]
    }
    r = summary(pts)
    di = [
        r["comparisons"]["home minus " + b]["direct_credit"]
        for b in ("base", "swapped")
    ]
    checks = {
        "direct_five_confirmed": all(
            v["delta"] >= 5 and v["file_95"][0] > 0 for v in di
        ),
        "both_direct_nonnegative": all(
            v[1]["comparisons"]["home minus base"]["direct_credit"]["delta"] >= 0
            for v in results.values()
        ),
        "both_k5_retained": all(
            v[1]["comparisons"]["home minus base"]["k5_credit"]["delta"] >= -5
            for v in results.values()
        ),
    }
    r.update(checks=checks, retention_signal=all(checks.values()))
    write_json(behavior.OUT / "analysis/decision.json", r)
    print(
        "Outcome-prediction retention",
        r["comparisons"]["home minus base"]["direct_credit"],
        checks,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
