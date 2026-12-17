"""Check the quotation correlation on already graded development answers only.

The original measure accepts a line if it occurs anywhere among the quotations for
that file. A stricter sensitivity counts only distinctive lines and requires the
quoted range to contain them. Neither measure checks the full syntax or execution.
"""
from collections import Counter, defaultdict
from functools import cache
import json
from statistics import fmean

import numpy as np

from ..staged.quote_fidelity import blocks
from .claims import dev
from .records import DEV, read, require
from .retrieval import material
from .tables import interval, weights


@cache
def lines(cb):
    chunks, _, _ = material(cb)
    files = defaultdict(list)
    for c in chunks:
        files[c["path"]].extend(line.strip() for line in c["lines"])
    return {p: (text, Counter(text)) for p, text in files.items()}


def inspect(t, grade):
    if t["budget"] != "direct":
        return {}
    require(t["exam"] in ("dev", "dev-b") and t["codebase"] in DEV, "development only")
    files = lines(t["codebase"])
    spoken = defaultdict(lambda: defaultdict(list))
    for p, lo, hi, body in blocks(t["messages"][-1].get("reasoning_content") or ""):
        for line in body:
            if line.strip():
                spoken[p][line.strip()].append((lo, hi))
    old, specific = [], []
    n, total = 0, 0
    q = dev()[t["question_id"]]
    by_span = {}
    for e in q["evidence"]:
        path = e["path"]
        src, count = files[path]
        idx = range(e["start_line"], e["end_line"]+1)
        lines_in_span = [(i, src[i-1]) for i in idx if src[i-1]]
        old.append(bool(lines_in_span) and 2*sum(s in spoken[path] for _, s in lines_in_span) >= len(lines_in_span))
        unique = [(i, s) for i, s in lines_in_span if count[s] == 1 and len(s) >= 8 and any(c.isalpha() for c in s)]
        if unique:
            n += 1
            exact = sum(any(a <= i <= b for a, b in spoken[path].get(s, ())) for i, s in unique)
            specific.append(2*exact >= len(unique))
            by_span[e["span_id"]] = specific[-1]
        total += 1
    require(n == total, "a span has no distinctive line")
    marks = {c["claim_id"]: c["score"] for c in grade["claims"]}
    return {"old": fmean(old), "distinct": fmean(specific), "available": n, "spans": total,
            "coverage": [fmean(by_span[s] for s in c["span_ids"]) for c in q["rubric"]],
            "marks": [marks[c["claim_id"]] if t["answer"].strip() else 0 for c in q["rubric"]]}


def slope(group, metric):
    keys = tuple(sorted(q for q, rows in group.items() if rows[0][metric] is not None))
    x = np.asarray([[r[metric] for r in group[q]] for q in keys])
    y = np.asarray([[r["score"] for r in group[q]] for q in keys])
    result = {"questions": len(keys), "recall_pct": float(100*x.mean()),
              "varying_questions": int(np.sum(np.ptp(x, axis=1) > 0))}
    for name, selected in [("none", x == 0), ("some_below_half", (x > 0) & (x < .5)), ("half_or_more", x >= .5)]:
        result[name] = {"n": int(selected.sum()), "score": float(y[selected].mean()) if selected.any() else None}
    # Estimate a descriptive linear slope per 25 percentage points, removing the question means.
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    w = weights(keys, True)
    numerator = w @ np.sum(x*y, axis=1)
    denominator = w @ np.sum(x*x, axis=1)
    require(np.all(denominator > 1e-10), "insufficient variation for topic bootstrap")
    result["within_question_per_25pp"] = interval(.25*numerator / denominator)
    return result


def specificity(group):
    """Control for each claim's difficulty and the overall performance of each answer.
    Within a question, remove each claim's mean across rollouts, then each answer's weighted
    mean across claims. Distinctive quotations predicting *their own* claims survive both.
    """
    keys = tuple(sorted(group))
    numerator, denominator = [], []
    for q in keys:
        w = np.array([c["weight"] for c in dev()[q[-1]]["rubric"]]) / 100
        require(abs(w.sum() - 1) < 1e-9, "claim weights")

        def residual(field):
            a = np.array([row[field] for row in group[q]], dtype=float)
            a -= a.mean(axis=0)
            return a - (a @ w)[:, None]

        x, y = residual("coverage"), residual("marks")
        numerator.append((x*y @ w).sum())
        denominator.append((x*x @ w).sum())
    bootstrap = weights(keys, True)
    return interval(25 * (bootstrap @ numerator) / (bootstrap @ denominator))


def review():
    out = {}
    for name, arm in read(inspect_dev=inspect, arms=["quote", "long_then_quote", "quote_then_long"]).items():
        out[name] = {}
        for cb in (["both", *DEV] if name == "quote" else DEV[:1]):
            rows = {q: rs for q, rs in arm["direct"].items() if q[1] == cb or cb == "both"}
            out[name][cb] = {"eligible_spans": sum(r[0]["available"] for r in rows.values()),
                             "all_spans": sum(r[0]["spans"] for r in rows.values()),
                             "within_claim_and_answer_per_25pp": specificity(rows),
                             **{k: slope(rows, k) for k in ("old", "distinct")}}
    return out


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
