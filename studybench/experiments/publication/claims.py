"""Credit accounting on development questions only. No model calls.

Use the actual returned line numbers, including grep, never the requested read range.
Count a span if at least half its lines were displayed, consistent with k20/on_screen.py.
An annotated span can be redundant or insufficient. These are descriptions, not causal
effects of observing a span. The scripted initial pages are fixed within a question.
"""
from collections import defaultdict
from functools import cache
from hashlib import sha256
import json
import re
from statistics import fmean

import numpy as np

from .records import DEV, read, require
from .retrieval import hit, questions
from .tables import contrast, interval, weights

HEADER = re.compile(r"^(.+) \(lines (\d+)-(\d+) of \d+\)$")
LINE = re.compile(r"^ *(\d+)  ")
GREP = re.compile(r"^([^:]+):(\d+):")
ARMS = ["base", "sheet", "recipe", "long", "base_code", "base_book", "long_code", "long_book",
        "recite_book", "quote_book", "recipe_book"]


@cache
def dev():
    return {q["id"]: q for cb in DEV for q in questions(cb)}


def visible(messages):
    """Accumulate the printed lines after each actual call, counting clipped lines like the harness."""
    seen = defaultdict(set)
    tool = {}
    for m in messages:
        if m["role"] == "assistant":
            tool.update({c["id"]: c["function"]["name"] for c in m.get("tool_calls") or []})
        if m["role"] != "tool":
            continue
        name = tool[m["tool_call_id"]]
        content = m.get("content") or ""
        path, start = None, 0
        for line in content.splitlines():
            if name == "grep":
                if match := GREP.match(line):
                    seen[match[1].removeprefix("./")].add(int(match[2]))
            elif name in ("read_file", "search_notebook"):
                if path and (number := LINE.match(line)) and int(number[1]) == start:
                    seen[path].add(start)
                    start += 1
                elif h := HEADER.match(line):
                    path, start = h[1].removeprefix("./"), int(h[2])
                else:
                    path = None
        yield seen, content


def inspect(t, grade):
    require(t["exam"] in ("dev", "dev-b"), "development only")
    if t["budget"] == "direct":
        return {}
    q = dev()[t["question_id"]]
    require(t["messages"][1]["content"] == q["question"], "different development question")
    require(not t["calls"][-1].get("elided_tool_outputs"), "elided observations")
    claims = q["rubric"]
    value = {r["claim_id"]: float(r["score"]) for r in grade["claims"]}
    if not t["answer"].strip():
        value = {c["claim_id"]: 0 for c in claims}
    marks = [value[c["claim_id"]] for c in claims]
    require(sum(c["weight"] for c in claims) == 100 and
            sum(c["weight"]*m for c, m in zip(claims, marks)) == grade["score"], "claim weights or scores")
    first, first_entire, shown, digest = {}, {}, {}, None
    initial_paths, suggested = set(), set()
    for i, (seen, text) in enumerate(visible(t["messages"])):
        if i == 0:
            first = {e["span_id"]: hit(e, seen) for e in q["evidence"]}
            first_entire = {e["span_id"]: all(i in seen.get(e["path"], ())
                                             for i in range(e["start_line"], e["end_line"]+1))
                            for e in q["evidence"]}
            digest = sha256(text.encode()).hexdigest()
            initial_paths = set(seen)
            footer = text.partition("Next for this query (page 2): ")[2]
            suggested = set(re.findall(r"([^\s,]+) \(lines \d+-\d+\)", footer)) - initial_paths
        shown = seen
    last = {e["span_id"]: hit(e, shown) for e in q["evidence"]}
    entire = {e["span_id"]: all(i in shown.get(e["path"], ())
                                for i in range(e["start_line"], e["end_line"]+1)) for e in q["evidence"]}

    def coverage(flags):
        return [sum(flags.get(s, False) for s in c["span_ids"]) for c in claims]

    return {"marks": marks, "first": coverage(first), "final": coverage(last), "entire": coverage(entire), "digest": digest,
            "first_entire": coverage(first_entire),
            "extra_paths": suggested, "initial_paths": initial_paths, "paths": set(shown),
            "full": sum(c["weight"] for c, m in zip(claims, marks) if m == 1),
            "spans": 100*fmean(last.values()), "start": 100*fmean(first.values()) if first else 0}


def credit(cell):
    """Lost points per question. Fully shown = each cited span meets the visibility threshold."""
    counter = defaultdict(float)
    for q, trials in cell.items():
        claims = dev()[q[-1]]["rubric"]
        for t in trials:
            mult = 1 / (len(cell) * len(trials))
            for field in ("spans", "start", "score", "full"):
                counter[field] += mult * t[field]
            for c, value, found, entire in zip(claims, t["marks"], t["final"], t["entire"]):
                w = mult * c["weight"]
                covered = found == len(c["span_ids"])
                if entire == len(c["span_ids"]):
                    counter["every_cited_line_weight"] += w
                    counter["missed_points_every_cited_line"] += w * (1-value)
                    counter["half_credit_loss_every_cited_line"] += w * .5 * (value == .5)
                counter["all_visible_weight"] += w * covered
                counter["missed_points_visible" if covered else "missed_points_partial_or_unseen"] += w * (1-value)
                if covered:
                    counter["half_credit_loss_visible"] += w * .5 * (value == .5)
    return dict(counter)


def paired(first, second):
    """Group claims by visibility in two fixed opening pages. Credit measured after five calls."""
    by_group = defaultdict(lambda: defaultdict(float))
    for q, trials in first.items():
        other = second[q]
        require(len(trials) == len(other) == 3, "expected three trials")
        for group in (trials, other):
            require(len({t["digest"] for t in group}) == 1, "scripted first pages varied")
        for j, c in enumerate(dev()[q[-1]]["rubric"]):
            before, after = trials[0]["first"][j], other[0]["first"][j]
            group = by_group["more" if after > before else "same" if before == after else "fewer"]
            w = c["weight"] / len(first)
            group["weight"] += w
            group["points_gained"] += w * fmean(b["marks"][j] - a["marks"][j] for a, b in zip(trials, other))
    return dict(by_group)


def extra_calls(five, twenty):
    """Partition unsampled credit by the *other two* k5 rollouts, never by the rollout scored.
    Compare held-out k5 credit to the average k20 credit on the same question and claim."""
    groups = defaultdict(lambda: defaultdict(float))
    for q, rows in five.items():
        require(len(rows) == len(twenty[q]) == 3, "expected 3 trials")
        for j, c in enumerate(dev()[q[-1]]["rubric"]):
            w = c["weight"] / (3 * len(five))
            seen = [r["final"][j] == len(c["span_ids"]) for r in rows]
            for i, r in enumerate(rows):
                dest = groups[("neither", "one", "both")[sum(seen)-seen[i]]]
                dest["weight"] += w
                dest["k5_lost"] += w*(1-r["marks"][j])
                dest["gain"] += w*(fmean(m["marks"][j] for m in twenty[q])-r["marks"][j])
    return dict(groups)


def repeatability(cell, comparisons):
    """Describe lost marks and availability of stronger answers. Oracle choices use saved grades."""
    counts = defaultdict(float)
    for q, rows in cell.items():
        scale = 1/len(cell)
        counts["score"] += scale*fmean(r["score"] for r in rows)
        counts["best_whole_answer"] += scale*max(r["score"] for r in rows)
        for j, c in enumerate(dev()[q[-1]]["rubric"]):
            w = scale*c["weight"]
            marks = [r["marks"][j] for r in rows]
            counts["best_per_claim"] += w*max(marks)
            loss = w*(1-fmean(marks))
            if max(marks) == 1:
                group = "full_at_least_once"
            elif min(marks) == .5:
                group = "always_half"
            elif max(marks) == .5:
                group = "zero_or_half"
            else:
                group = "always_zero"
            counts["loss_" + group] += loss
            if all(r["marks"][j] < 1 for arm in [cell, *comparisons] for r in arm[q]):
                counts["loss_never_full_across_arms"] += loss
                counts["weight_never_full_across_arms"] += w
    return dict(counts)


def flagged(cell):
    """Two illustrative rubric issues, selected after inspecting rationales. Upper bound, not rescoring."""
    flags = {"commerce_dev_69916ffc5a44": "c1", "openbot_dev_811dd79a3b0d": "c5"}
    losses = {}
    for q, trials in cell.items():
        if q[-1] in flags:
            j, c = next((i, c) for i, c in enumerate(dev()[q[-1]]["rubric"]) if c["claim_id"] == flags[q[-1]])
            losses[q[-1]] = c["weight"] * (1 - fmean(t["marks"][j] for t in trials))/len(cell)
    require(len(losses) == len(flags), "missing example")
    return losses


def paths(cell):
    """Where a cited file was absent from the first body, was it suggested and later shown?
    Each observation is a distinct cited file for that trial. This does not imply a causal effect.
    """
    counts = defaultdict(int)
    for q, rows in cell.items():
        cited = {s["path"] for s in dev()[q[-1]]["evidence"]}
        for row in rows:
            if row["extra_paths"]:
                counts["trials_with_extra_suggestions"] += 1
                counts["saw_any_extra_suggestion_later"] += bool(row["extra_paths"] & row["paths"])
            for path in cited - row["initial_paths"]:
                name = "suggested" if path in row["extra_paths"] else "other"
                counts[name] += 1
                counts[name + "_later_shown"] += path in row["paths"]
    return dict(counts)


def common_opening(data):
    """Partition on the identical, predetermined first result, before any model-generated search.
    Show cross-system differences in later scores per 100 available points in each partition.
    """
    names = ("base_book", "long_book")
    panels = [data[n][b] for b in ("k5", "k20") for n in names]
    keys = tuple(sorted(panels[0]))
    scores = np.zeros((2, len(keys), 5))
    for i, q in enumerate(keys):
        arms = [a[q] for a in panels]
        require(len({r["digest"] for rows in arms for r in rows}) == 1, "opening changed across budgets")
        for j, c in enumerate(dev()[q[-1]]["rubric"]):
            present = arms[0][0]["first_entire"][j] == len(c["span_ids"])
            scores[int(present), i] += c["weight"] * np.array([1] + [
                fmean(r["marks"][j] for r in rows) for rows in arms])

    def report(indices, topic=False):
        draws = weights(tuple(keys[j] for j in indices), topic)
        out, effects = {}, []
        for label, m in zip(("incomplete", "all_lines"), scores):
            sample = draws @ m[indices]
            require((sample[:, 0] > 0).all(), "empty group")
            b5, a5, b20, a20 = (100*sample[:, 1:]/sample[:, :1]).T
            effects.append((a5-b5, a20-b20))
            out[label] = {"weight": float(sample[0, 0]), "base5": float(b5[0]), "long5": float(a5[0]),
                          "base20": float(b20[0]), "long20": float(a20[0]),
                          "adapter_at_5": interval(a5-b5), "adapter_at_20": interval(a20-b20),
                          "extra_calls_long": interval(a20-a5)}
        out["interaction5"] = interval(effects[1][0] - effects[0][0])
        out["interaction20"] = interval(effects[1][1] - effects[0][1])
        return out
    both = list(range(len(keys)))
    return {"both": report(both), "topic": report(both, True),
            **{cb: report([i for i, k in enumerate(keys) if k[1] == cb]) for cb in DEV}}


def review():
    data = read(inspect_dev=inspect, arms=ARMS)
    out = {n: {b: credit(x) for b, x in a.items() if b != "direct"} for n, a in data.items()}
    out["identical_initial_page"] = common_opening(data)
    for n in ("base", "long"):
        a, b = data[n+"_code"]["k5"], data[n+"_book"]["k5"]
        out[n+"_book"]["page_change_from_code"] = paired(a, b)
        out[n+"_book"]["additional_calls"] = extra_calls(b, data[n+"_book"]["k20"])
        out[n+"_book"]["k5"]["suggestions"] = paths(b)
        out[n+"_code"]["k5"]["suggestions"] = paths(a)
    for b in ["k5", "k20"]:
        others = [data[n][b] for n in ["base", "sheet", "long", "base_book"]]
        out["long_book"][b]["oracle"] = repeatability(data["long_book"][b], others)
        out["long_book"][b]["flagged_upper_bound"] = flagged(data["long_book"][b])
    out["full_credit_sensitivity"] = {
        f"{a} - {b} {k}": contrast(data, k, [a], [b], field="full")
        for a, b, k in [("long_book", "long_code", "k5"), ("base_book", "base_code", "k5"),
                        ("long_book", "sheet", "k5"), ("long_book", "base", "k20")]}
    for name in ("base_code", "long_code", "base_book", "long_book", "recite_book", "quote_book", "recipe_book"):
        ref = data["base_code" if name.endswith("code") else "base_book"]["k5"]
        for q, trials in data[name]["k5"].items():
            require(all(t["digest"] == ref[q][0]["digest"] for t in trials), "different initial results")
    return out


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
