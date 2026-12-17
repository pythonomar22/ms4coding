"""Reproduce the main scores and budget comparison from the trial CSV with plain Python."""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
EXAMS = {
    "released": {"dspy": 30, "openclaw": 20},
    "four": {"commerce": 50, "openbot": 50, "dspy": 50, "openclaw": 50},
}
AGENTS = {"base": "Base", "sheet": "Cheatsheet", "adapter": "Adapter"}
POLICIES = ("direct", "k5", "k20")


def measurements():
    """Keep the three standard policies. Each question contributes three answers."""
    groups = defaultdict(dict)
    with gzip.open(HERE / "measurements.csv.gz", "rt", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            panel, repo, agent, policy = (
                row[k] for k in ("set", "repo", "model", "policy")
            )
            if (
                panel not in EXAMS
                or agent not in AGENTS
                or policy not in POLICIES
                or row["search"] != "ordinary"
            ):
                continue
            group = groups[panel, repo, agent, policy]
            key = row["item"], row["trial"]
            if key in group:
                raise ValueError(
                    f"Duplicate trial {key} in {panel}/{repo}/{agent}/{policy}"
                )
            cost = int(row["output"]) + Fraction(int(row["input"]), 6)
            group[key] = cost, Fraction(row["score"])
    return groups


def compare(policies):
    """Integrate the score over budget percentiles for one repository (Figure 5)."""
    # A policy with mean cost c becomes affordable at percentile max(0, 1 - 3000/c).
    steps = {
        key: (max(0, 1 - Fraction(3000, c)), s) for key, (c, s) in policies.items()
    }
    edges = sorted({0, 1} | {p for p, _ in steps.values()})
    areas = Counter()
    for lo, hi in pairwise(edges):
        # The same policies fit throughout this interval. Choose the best for each agent.
        affordable = {key: s for key, (p, s) in steps.items() if p <= lo}
        best = {}
        for agent in AGENTS:
            best[agent] = max(
                (s for (a, _), s in affordable.items() if a == agent), default=0
            )
            areas[agent] += (hi - lo) * best[agent]
        agents = {a for a, _ in affordable}
        part = "shared_gap" if {"base", "adapter"} <= agents else "exclusive_gap"
        areas[part] += (hi - lo) * (best["adapter"] - best["base"])
    areas["total_gap"] = areas["adapter"] - areas["base"]
    return areas


def verify(observed, saved):
    if not math.isclose(observed, saved, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Recomputed {observed}, expected {saved}")


def report(panel, groups, saved):
    pooled = defaultdict(list)
    pooled_costs = defaultdict(list)
    areas = []
    splits = []
    for repo, n in EXAMS[panel].items():
        policies = {}
        ref = groups[panel, repo, "base", "direct"]
        items = {q for q, _ in ref}
        if len(items) != n or set(ref) != {
            (q, t) for q in items for t in ("0", "1", "2")
        }:
            raise ValueError(f"Expected three trials per question on {panel}/{repo}")
        for agent in AGENTS:
            for policy in POLICIES:
                trials = groups[panel, repo, agent, policy]
                if trials.keys() != ref.keys():
                    raise ValueError(
                        f"Unmatched trials on {panel}/{repo}/{agent}/{policy}"
                    )
                costs, scores = zip(*trials.values())
                policies[agent, policy] = mean(costs), mean(scores)
                pooled[agent, policy].extend(scores)
                pooled_costs[agent, policy].extend(costs)
        areas.append(compare(policies))
        if panel == "released":
            # Section 6.1. On these exams only the adapter's closed-book
            # policy qualifies below the least expensive base policy.
            h = min(policies["base", p][0] for p in POLICIES)
            cost, score = policies["adapter", "direct"]
            if not (
                cost < 3000 < h < min(policies["adapter", p][0] for p in ("k5", "k20"))
            ):
                raise ValueError(f"Unexpected policy order on {repo}")
            low = score * (1 - Fraction(3000, h))
            if low != areas[-1]["exclusive_gap"]:
                raise ValueError(f"Budget integral mismatch on {repo}")
            splits.append((repo, h, low, areas[-1]["total_gap"] - low))

    # Scores weight questions equally. Expertise weights repositories equally.
    title = "StudyBench" if panel == "released" else "Project exams"
    print(f"\n{title} ({sum(EXAMS[panel].values())} questions)")
    print("Agent         No tools   5 calls  20 calls  Expertise")
    for agent, name in AGENTS.items():
        scores = [mean(pooled[agent, p]) for p in POLICIES]
        expertise = mean(a[agent] for a in areas)
        print(
            f"{name:<12}"
            + "".join(f"{float(s):10.1f}" for s in scores)
            + f"{float(expertise):11.1f}"
        )
        for policy, score in zip(POLICIES, scores, strict=True):
            cell = saved["cells"][f"{agent}/ordinary/{policy}"]
            verify(score, cell["score"])
            verify(mean(pooled_costs[agent, policy]), cell["cost"])
        verify(expertise, saved["menus"]["default"][agent][0])

    print("Mean cost in thousands of weighted tokens")
    for agent, name in AGENTS.items():
        costs = [mean(pooled_costs[agent, p]) / 1000 for p in POLICIES]
        print(f"{name:<12}" + "".join(f"{float(c):10.1f}" for c in costs))
    if splits:
        print("Base cost threshold h and contributions to the gap (Section 6.1)")
        print("Exam              h     Below h   At or above h")
        for repo, h, low, high in splits:
            print(
                f"{repo:<11} {float(h):7.1f} {float(low):+11.2f} {float(high):+15.2f}"
            )

    print("Adapter minus base, in expertise points (rounded independently)")
    for key, label in (
        ("exclusive_gap", "Only one agent fits"),
        ("shared_gap", "Both fit"),
        ("total_gap", "All budgets"),
    ):
        value = mean(a[key] for a in areas)
        print(f"  {label:<19} {float(value):+6.1f}")
        verify(value, saved["budget_partition"]["pooled"][key][0])


if __name__ == "__main__":
    data = measurements()
    reference = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    for name in EXAMS:
        report(name, data, reference[name])
    print("\nAll point estimates above agree with results.json.")
