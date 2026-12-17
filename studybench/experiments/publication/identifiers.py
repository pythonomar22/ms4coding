"""Do the saved answers recover specific names? An offline lexical diagnostic on dev A/B.

For each question, look for identifiers occurring in both the reference answer and a cited
source excerpt, absent as a token from the question. Compare the model's final answer
against its other answers on the same repository and exact topic. This negative control
discounts easy gains from reciting a list of frequent names. It does not test semantics.
"""
from collections import Counter
from functools import cache
import json
import re
from statistics import fmean

import numpy as np

from .claims import dev
from .records import DEV, read, require
from .tables import interval, weights

WORD = re.compile(r"\b[A-Za-z][A-Za-z0-9_]{4,}\b")
CAMEL = re.compile("[a-z][A-Z]")
ARMS = ["base", "sheet", "f2", "recite", "recipe", "long", "quote", "long_then_quote", "quote_then_long",
        "base_code", "base_book", "long_code", "long_book", "quote_book"]


def identifiers(text):
    return frozenset(t for t in WORD.findall(text) if "_" in t or CAMEL.search(t))


@cache
def targets(qid):
    return target_names(dev()[qid])


def target_names(q):
    code = "\n".join(e["excerpt"] for e in q["evidence"])
    prompt = {t.casefold().replace("_", "") for t in WORD.findall(q["question"])}
    return frozenset(t for t in identifiers(q["gold_answer"]) & identifiers(code)
                     if t.casefold().replace("_", "") not in prompt)


def inspect(t, g):
    require(t["exam"] in ("dev", "dev-b"), "development only")
    require(t["messages"][1]["content"] == dev()[t["question_id"]]["question"], "different question")
    return {"named": identifiers(t["answer"])}


def panel(keys, group, restrict=False):
    counts = Counter(t for q in keys for t in targets(q[-1]))
    out = {}
    for q in keys:
        other = [r for r in keys if r[1:3] == q[1:3] and r != q]
        require(other, "singleton topic")
        names = {t for t in targets(q[-1]) if not restrict or counts[t] == 1}
        if not names:
            continue

        def recall(r):
            return 100 * fmean(len(x["named"] & names) / len(names) for x in group[r])

        own, control = recall(q), fmean(map(recall, other))
        out[q] = (own, control, own - control, len(names))
    return out


def summarize(values):
    return {"n": len(values), "targets": sum(r[3] for r in values.values()),
            **{field: fmean(r[i] for r in values.values())
               for i, field in enumerate(["target", "same_topic_other", "difference"])}}


def recalled(cells):
    """Test on a different rollout from the two that establish a question's recall band.
    Hold the question distribution fixed across model and tool comparisons within a band.
    """
    closed = cells["long"]["direct"]
    options = [("base", "direct"), ("sheet", "direct"), ("long", "direct"), ("long", "k5"),
               ("long_code", "k5"), ("long_book", "k5"), ("long_book", "k20")]
    out = {}
    for q, runs in closed.items():
        names = targets(q[-1])
        require(len(runs) == 3, "expected three trials")
        for i, r in enumerate(runs):
            recall = fmean(len(names & s["named"]) / len(names) for j, s in enumerate(runs) if j != i)
            bands = (["few_names"] if len(names) < 3 else [
                "above_80" if recall >= .8 else "below_50" if recall < .5 else "50_to_80"])
            if names <= r["named"]:
                # Separate descriptive slices conditioned on the scored trial itself.
                bands.append("all_on_this_trial")
                if len(names) >= 3:
                    bands.append("all_on_this_trial_at_least_three")
            for band in bands:
                row = out.setdefault(band, {"questions": set(), "rows": []})
                row["questions"].add(q)
                values = {"recall": 100 * len(r["named"] & names) / len(names)}
                for n, b in options:
                    t = cells[n][b][q]
                    values[n + "_" + b] = t[i]["score"] if (n, b) == ("long", "direct") else fmean(
                        s["score"] for s in t)
                row["rows"].append(values)
    return {band: {"questions": len(d["questions"]), "trials": len(d["rows"]),
                   **{f: fmean(r[f] for r in d["rows"]) for f in d["rows"][0]}}
            for band, d in out.items()}


def review():
    cells = read(inspect_dev=inspect, arms=ARMS)
    result = {"recall_groups": recalled(cells)}
    for restrict in (False, True):
        data = {}
        label = "single_question" if restrict else "all"
        out = result[label] = {}
        for name, arm in cells.items():
            out[name] = {}
            for budget, group in arm.items():
                values = panel(tuple(sorted(group)), group, restrict)
                data[name, budget] = values
                by_repo = {cb: summarize({q: v for q, v in values.items() if q[1] == cb}) for cb in DEV
                           if any(q[1] == cb for q in values)}
                out[name][budget] = summarize(values) | {"by_repository": by_repo}
        # Keep each topic together. Its other questions supply the comparison answers.
        pairs = [("long", "base", "direct"), ("long", "sheet", "direct"), ("recipe", "base", "direct"),
                 ("quote", "recite", "direct"), ("long_then_quote", "long", "direct"),
                 ("long_code", "base_code", "k5"), ("long_book", "base_book", "k5"),
                 ("long_book", "long_code", "k5")]
        diff = out["contrasts"] = {}
        for a, b, budget in pairs:
            x, y = data[a, budget], data[b, budget]
            keys = tuple(sorted(x))
            w = weights(keys, True)
            diff[f"{a} - {b} {budget}"] = {
                field: interval(w @ np.array([x[q][i] - y[q][i] for q in keys]))
                for i, field in ((0, "target"), (2, "difference"))}
    return result


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
