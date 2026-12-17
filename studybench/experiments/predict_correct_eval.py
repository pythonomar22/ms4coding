"""Evaluate compact study lessons on new verified inputs at ordinary inference effort."""

import argparse
import asyncio
from collections import Counter, defaultdict

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, api_cues, behavioral_teacher, budget_bounds, rule_report, rule_transfer
from ..train import dependence
from . import predict_correct_study as study
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

SEED = 619073
KINDS = ("active", "passive", "rotated")
PAIRS = [("active", b) for b in ("base", "sheet", "combined", "passive", "rotated")] + [
    ("passive", "base"),
    ("passive", "sheet"),
    ("combined", "base"),
]


async def design(n):
    folder = study.OUT / n
    items = study.materials(n)
    qs = read(folder / "questions.json")
    rows = ledger(
        folder / "lessons.jsonl",
        ["view", "kind", "edition"],
        {(k, a, i) for k in items for a in study.KINDS for i in study.EDITIONS},
    )
    previous, old, _ = await behavioral_teacher.design(n)
    cases = study.beh.frame(n)[0]
    paths = ledger(study.beh.OUT / n / "native.jsonl", ["task"], {(k,) for k in cases})
    full = {}
    for k, v in previous.items():
        j = int(k.rsplit("#", 1)[1])
        tag = study.family_path(
            v["family"], paths[v["family"],]["confirmed_pairs"][j]["path"]
        )
        if tag in full and full[tag] != old["combined"][k]:
            raise ValueError("Inconsistent privileged support")
        full[tag] = old["combined"][k]
    rotation = api_cues.rotation(
        n + "-lesson-placebo", {k: v["family"] for k, v in qs.items()}
    )
    sheet = (ROOT / "runs/direct-k5/cheatsheets" / (n + ".md")).read_text()
    if (
        sheet.strip()
        != read(ROOT / "runs/direct-k5/cheatsheets" / (n + ".json"))["answer"].strip()
    ):
        raise ValueError("Original sheet changed")
    texts = {
        "base": dict.fromkeys(qs),
        "sheet": dict.fromkeys(qs, sheet),
        "combined": {k: full[v["view"]] for k, v in qs.items()},
    }
    for a in KINDS:
        for i in study.EDITIONS:
            texts[f"{a}-{i}"] = {
                k: rows[
                    qs[rotation[k]]["view"] if a == "rotated" else v["view"],
                    "active" if a == "rotated" else a,
                    i,
                ]["lesson"]
                for k, v in qs.items()
            }
    cfg = {
        "model": MODEL,
        "seed": SEED,
        "samples": 2,
        "budgets": [0, 5],
        "window": 65536,
        "temperature": 1,
        "final_effort": 900,
        "tool_effort": 900,
        "questions": dependence.digest(study.beh.api.wire(qs)),
        "rotation": rotation,
        "contexts": {
            a: {k: dependence.digest(t) if t else None for k, t in v.items()}
            for a, v in texts.items()
        },
    }
    freeze(folder / "config.json", cfg)
    return qs, texts, cfg


def summarize(pt, pairs=PAIRS):
    result = {
        "conditions": {
            a: dict(zip(rule_report.METRICS, map(float, x[0]), strict=True))
            for a, x in pt.items()
        },
        "comparisons": {},
    }
    for a, b in pairs:
        result["comparisons"][a + " minus " + b] = {
            m: budget_bounds.interval(pt[a][:, i] - pt[b][:, i])
            for i, m in enumerate(rule_report.METRICS)
        }
    return result


def exact_results(n, ex, folder, cluster_seed, *, rows=None):
    qs, texts, cfg = ex
    keys = {
        (a, k, b, i)
        for a in texts
        for k in qs
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    if rows is None:
        rows = ledger(folder / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete evaluation")
    families = sorted({v["family"] for v in qs.values()})
    files = {v["family"]: v["file"] for v in qs.values()}
    labels = sorted(set(files.values()))
    rng = np.random.default_rng(cluster_seed)
    counts = rng.multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=5000
    )
    w = np.vstack((np.ones(len(labels)), counts))[
        :, [labels.index(files[k]) for k in families]
    ]
    w /= w.sum(axis=1, keepdims=True)
    grouped = defaultdict(list)
    seen = defaultdict(list)
    inv = defaultdict(Counter)
    for (a, k, b, i), r in rows.items():
        v = qs[k]
        rescored = rule_transfer.score(
            r["answer"], v["expected"], r["failed"] or r["capped"]
        )
        if (
            r["seed"] != agreement.seed("rule-transfer-answer", cfg["seed"], n, k, b, i)
            or any(r[m] != x for m, x in rescored.items())
            or abs(r["cost"] - sum(x / 6 + y for x, y in r["calls"])) > 1e-6
        ):
            raise ValueError("Native episode or exact score changed")
        grouped[a, v["family"], b].append([r["cost"], 100 * r["credit"]])
        if b == 0 and "seen_values" in v:
            for membership, hit in zip(v["seen_values"], r["hits"], strict=True):
                seen[a, v["family"], membership].append(100 * hit)
        inv[a].update(
            total=1,
            failed=bool(r["failed"]),
            capped=r["capped"],
            unparsed=not r["parsed"],
        )
    pt = {}
    for a in texts:
        x = np.array(
            [[np.mean(grouped[a, k, b], axis=0) for b in (0, 5)] for k in families]
        )
        m = np.einsum("rq,qbm->rbm", w, x)
        pt[a] = np.column_stack(
            (budget_bounds.frontier(m), m[:, 0, 1], m[:, 0, 0], m[:, 1, 1], m[:, 1, 0])
        )
    return pt, inv, seen


def report(n, ex):
    qs, texts, _ = ex
    pt, inv, seen = exact_results(
        n, ex, study.OUT / n, agreement.seed("prospective-lesson-clusters", n)
    )
    families = sorted({v["family"] for v in qs.values()})
    by_label = {}
    for flag in (True, False):
        d = {}
        for a in texts:
            groups = [seen[a, k, flag] for k in families if seen[a, k, flag]]
            d[a] = float(np.mean([np.mean(g) for g in groups])) if groups else None
        by_label[str(flag)] = {
            "direct_credit": d,
            "operations": sum(bool(seen["base", k, flag]) for k in families),
            "distinct_slots": sum(q["seen_values"].count(flag) for q in qs.values()),
        }
    for a in KINDS:
        pt[a] = np.mean([pt[f"{a}-{i}"] for i in study.EDITIONS], axis=0)
    write_json(
        study.OUT / n / "result.json",
        {**summarize(pt), "direct_by_label_seen_in_study": by_label, "inventory": inv},
    )
    return pt, by_label


async def main(only):
    if not read(study.OUT / "analysis/supply.json")["advance"]:
        print("Supply did not qualify", flush=True)
        return
    ex = dict(
        zip(
            agreement.REPOS,
            await run_all([design(n) for n in agreement.REPOS]),
            strict=True,
        )
    )
    if not only:
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                rule_transfer.run(n, sampler, folder=study.OUT / n, experiment=e)
                for n, e in ex.items()
            ]
        )
    values = {n: report(n, e) for n, e in ex.items()}
    pt = {
        a: np.mean([r[0][a] for r in values.values()], axis=0)
        for a in values[agreement.REPOS[0]][0]
    }
    r = summarize(pt)
    dif = r["comparisons"]["active minus passive"]["direct_credit"]
    checks = {
        "five_and_lower_over_passive": dif["estimate"] >= 5 and dif["source_95"][0] > 0,
        "fifteen_over_deployable_and_rotation": all(
            r["comparisons"]["active minus " + a]["direct_credit"]["estimate"] >= 15
            for a in ("base", "rotated")
        ),
        "both_direct_positive": all(
            v[0]["active"][0, 1] > v[0]["base"][0, 1] for v in values.values()
        ),
        "both_k5_retained": all(
            v[0]["active"][0, 3] >= v[0]["base"][0, 3] - 5 - 1e-9
            for v in values.values()
        ),
    }
    strata = {}
    for flag in ("True", "False"):
        strata[flag] = {}
        for a in KINDS:
            x = [
                v[1][flag]["direct_credit"][f"{a}-{i}"]
                for v in values.values()
                for i in study.EDITIONS
            ]
            strata[flag][a] = float(np.mean(x)) if None not in x else None
    write_json(
        study.OUT / "analysis/decision.json",
        {
            **r,
            "checks": checks,
            "advance_active": all(checks.values()),
            "direct_by_label_seen_in_study": strata,
        },
    )
    print("Active minus passive", dif, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
