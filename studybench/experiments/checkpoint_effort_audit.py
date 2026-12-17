"""Prepare paired, arm-blind reader packets and compare the scored packet to Inkling's grades."""

import argparse
from math import sqrt
from statistics import fmean

import numpy as np

from ..run import write_json
from . import agreement
from ..train import dependence
from . import checkpoint_effort as exp
from .explanation_pool import read
from .opening_query import freeze, ledger

OUT = exp.OUT / "audit"
FIELDS = ["arm", "task", "budget", "sample"]


def selected():
    items = []
    for n in agreement.REPOS:
        for cohort, count in (("primary", 6), ("secondary", 4)):
            _, design = exp.design(n, cohort, "controls")
            q = design[0]
            chosen = sorted(
                q,
                key=lambda k: (
                    agreement.seed("effort-blind-check-v1", n, cohort, k),
                    k,
                ),
            )[:count]
            for pos, k in enumerate(chosen):
                b = (0, 5)[pos % 2]
                sample = agreement.seed("effort-blind-draw", n, cohort, k) % 2
                identifier = dependence.digest(f"effort-audit|{n}|{cohort}|{k}")[:12]
                order = sorted(
                    ("base", "closed"),
                    key=lambda a: agreement.seed("effort-blind-arm", identifier, a),
                )
                items.append((identifier, n, cohort, k, b, sample, order, q[k]))
    return sorted(items)


def rows(n, cohort, arm, file):
    group = "controls" if arm == "base" else arm
    root, design = exp.design(n, cohort, group)
    folder = exp.archived(n, cohort, group) or root
    return ledger(folder / file, FIELDS, exp.coverage_eval.keys(design))


def packets():
    total = 0
    for identifier, n, cohort, k, b, i, order, item in selected():
        ans = []
        for arm in order:
            record = rows(n, cohort, arm, "answers.jsonl").get((arm, k, b, i))
            if record is None:
                break
            ans.append(record["answer"])
        if len(ans) != 2:
            continue
        fields = {k: item[k] for k in ("question", "gold_answer", "evidence", "rubric")}
        freeze(OUT / "packets" / (identifier + ".json"), {**fields, "answers": ans})
        total += 1
    return total


def report():
    masks = read(OUT / "judgments.json")
    items = selected()
    if masks.keys() != {v[0] for v in items}:
        raise ValueError("Incomplete blind review")
    results = []
    for identifier, n, cohort, k, b, i, order, item in items:
        packet = read(OUT / "packets" / (identifier + ".json"))
        each = {}
        for pos, arm in enumerate(order):
            auto = rows(n, cohort, arm, "grades.jsonl")[arm, k, b, i]
            if dependence.digest(packet["answers"][pos]) != auto["answer_sha256"]:
                raise ValueError("Mismatched answer")
            ann = masks[identifier][pos]
            if (
                not ann["reason"]
                or len(ann["scores"]) != len(item["rubric"])
                or any(v not in (0, 0.5, 1) for v in ann["scores"])
            ):
                raise ValueError("Invalid manual judgments")
            by_claim = {v["claim_id"]: v["score"] for v in auto["claims"]}
            numerical = [by_claim.get(c["claim_id"], 0) for c in item["rubric"]]
            weights = [c["weight"] for c in item["rubric"]]
            score = sum(s * w for s, w in zip(ann["scores"], weights, strict=True))
            each[arm] = {
                "automatic": auto["score"],
                "audit": score,
                "claims": list(zip(numerical, ann["scores"], strict=True)),
            }
        results.append(
            {"id": identifier, "repo": n, "cohort": cohort, "budget": b, **each}
        )

    def summary(items):
        pairs = [v for r in items for a in ("base", "closed") for v in r[a]["claims"]]
        d = {
            m: [r["closed"][m] - r["base"][m] for r in items]
            for m in ("automatic", "audit")
        }
        agreement_rate = fmean(x == y for x, y in pairs)
        draws = np.random.default_rng(13721).integers(
            0, len(items), size=(5000, len(items))
        )
        # Pair-level bootstrap, scope is the masked sample only.
        diff = np.array(d["audit"]) - np.array(d["automatic"])
        return {
            "pairs": len(items),
            "claims": len(pairs),
            "claim_agreement": agreement_rate,
            "claim_rmse": sqrt(fmean((x - y) ** 2 for x, y in pairs)),
            "mean_checkpoint_credit_difference": {k: fmean(v) for k, v in d.items()},
            "mean_delta_disagreement": float(diff.mean()),
            "delta_disagreement_95": np.quantile(
                diff[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }

    result = {
        "all": summary(results),
        "by_repo": {
            n: summary([r for r in results if r["repo"] == n]) for n in agreement.REPOS
        },
        "comparisons": results,
    }
    write_json(OUT / "report.json", result)
    print(result["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--unmask", action="store_true")
    if p.parse_args().unmask:
        report()
    else:
        print(packets(), "of 20 paired packets ready")
