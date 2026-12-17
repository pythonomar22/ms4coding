"""Analyze four paired seeds per opening search from the frozen training diagnostic."""

import argparse
import json
from collections import Counter, defaultdict
from math import isclose
from statistics import fmean

import numpy as np

from ..run import write_json
from .agreement import REPOS, seed
from .agreement_stats import cmp, strict_credit
from .opening_query import BATCH_OUT, DRAWS, OUT, REPLICATION, SEEDS, batch_pair, pair

METRICS = ("delta", "raw_delta", "cost_delta")
REPEATS = 10000


def choice_record(task, grid, target):
    """Select on seeds 0 and 1. Both held-back seeds contribute equally to confirmation."""
    outcome = strict_credit if target == "strict" else lambda r: r["passed"]
    if outcome(grid[0, 0]) is None:
        return None
    discovery = [fmean(outcome(grid[s, a]) for s in (0, 1)) for a in (0, 1)]
    # Each value averages two fractions with the same small hidden-case denominator.
    choice = 0 if isclose(*discovery, abs_tol=1e-12, rel_tol=0) else cmp(*discovery)
    confirmed = [fmean(outcome(grid[s, a]) for s in (2, 3)) for a in (0, 1)]
    raw = [fmean(grid[s, a]["passed"] for s in (2, 3)) for a in (0, 1)]
    cost = [fmean(grid[s, a]["cost"] for s in (2, 3)) for a in (0, 1)]
    direction = 0.5 * (1 + choice)
    selected_cost = direction * cost[0] + (1 - direction) * cost[1]
    alternative_cost = (1 - direction) * cost[0] + direction * cost[1]
    return {
        "task": task,
        "multi": grid[0, 0]["multi"],
        "discovery": discovery,
        "confirmation": confirmed,
        "choice": choice,
        "delta": 0.0
        if isclose(*confirmed, abs_tol=1e-12, rel_tol=0)
        else choice * (confirmed[0] - confirmed[1]),
        "raw_delta": choice * (raw[0] - raw[1]),
        "cost_delta": selected_cost - alternative_cost,
        "selected_cost": selected_cost,
        "alternative_cost": alternative_cost,
    }


def bootstrap(rows, name):
    draws = np.zeros((REPEATS, len(METRICS)))
    rng = np.random.default_rng(seed("oq-bootstrap", name))
    for multi in (False, True):
        sub = np.asarray([[r[k] for k in METRICS] for r in rows if r["multi"] == multi])
        if len(sub):
            draws += sub[rng.integers(len(sub), size=(REPEATS, len(sub)))].sum(axis=1)
    return draws / len(rows)


def intervals(draws):
    return {key: np.quantile(draws[:, i], [0.025, 0.975]).tolist() for i, key in enumerate(METRICS)}


def arm_summary(rows, name):
    if not rows:
        return {"tasks": 0}, None
    draws = bootstrap(rows, name)
    picked = [r for r in rows if r["choice"]]
    result = {
        "tasks": len(rows),
        "discovery_differences": len(picked),
        "repeat": sum(r["delta"] > 0 for r in picked),
        "reverse": sum(r["delta"] < 0 for r in picked),
        "confirmation_tie": sum(r["delta"] == 0 for r in picked),
        **{k: fmean(r[k] for r in rows) for k in (*METRICS, "selected_cost", "alternative_cost")},
        "intervals_95": intervals(draws),
        "by_task": rows,
    }
    return result, draws


def read_rows(path):
    return list(map(json.loads, path.read_text().splitlines())) if path.exists() else []


def analyze(name, base):
    root = base / name
    cfg = json.loads((root / "config.json").read_text())
    pairs = json.loads((root / "pairs.json").read_text())
    proposals = read_rows(root / "proposals.jsonl")
    scores = read_rows(root / "scores.jsonl")
    if set(pairs) != set(cfg["tasks"]) or len(proposals) != len(pairs) * DRAWS:
        raise ValueError(f"Incomplete proposal grid for {name}")
    if {(r["task"], r["draw"]) for r in proposals} != {(k, i) for k in pairs for i in range(DRAWS)}:
        raise ValueError("Duplicate or missing proposal")
    for k, frozen in pairs.items():
        options = [r for r in proposals if r["task"] == k]
        if frozen != (batch_pair(options, name, k) if "proposal_mode" in cfg else pair(options)):
            raise ValueError("The frozen intervention differs from the proposals")
    selected = {k for k, p in pairs.items() if len(p) == 2}
    expected = {(k, i, a) for k in selected for i in range(SEEDS) for a in range(2)}
    if len(scores) != len(expected) or {(r["task"], r["seed_index"], r["arm"]) for r in scores} != expected:
        raise ValueError(f"Incomplete continuation grid for {name}")
    table = defaultdict(dict)
    for r in scores:
        i, k = r["seed_index"], r["task"]
        if r["seed"] != cfg["tasks"][k]["continuation_seeds"][i] or not 1 <= r["tool_calls"] <= cfg["budget"]:
            raise ValueError("Seed or budget mismatch")
        table[k][i, r["arm"]] = r
    verified_witness = {r["task"]: r["status"] == "calibrated" for r in read_rows(root / "witnesses.jsonl")}
    if table.keys() != verified_witness.keys():
        raise ValueError("Missing calibration")
    same = 0
    for k, v in table.items():
        if any(r["calibrated"] != verified_witness[k] for r in v.values()):
            raise ValueError("Witness changed")
        for arm in (0, 1):
            if len({v[i, arm]["observation_sha256"] for i in range(SEEDS)}) != 1:
                raise ValueError("Replicates did not receive the same opening observation")
        same += v[0, 0]["observation_sha256"] == v[0, 1]["observation_sha256"]
    proposal_in = sum(r["input_tokens"] for r in proposals)
    proposal_out = sum(r["output_tokens"] for r in proposals)
    cost = proposal_in / 6 + proposal_out
    result = {
        "considered": len(pairs),
        "pairs": len(selected),
        "identical_observations": same,
        "proposal_calls": len(proposals),
        "usable_proposals": sum(any(r.get("actions", [r["query"]])) for r in proposals),
        "proposal_input": proposal_in,
        "proposal_output": proposal_out,
        "proposal_cost": cost,
        "continuations": len(scores),
        "continuation_input": sum(r["input_tokens"] for r in scores),
        "continuation_output": sum(r["output_tokens"] for r in scores),
        "study_cost": cost + sum(r["cost"] for r in scores),
        "empty": sum(r["empty"] for r in scores),
        "truncated": sum(r["truncated"] for r in scores),
        "audit_status": dict(Counter(r["audit"]["status"] for r in scores)),
        "ever_seen": sum(r["ever_seen"] for r in scores),
        "first_seen": sum(r["first_seen"] for r in scores),
    }
    draws = {}
    # Exploratory contrast conditional on exactly one query immediately exposing annotated lines.
    # Use all four seeds because the query group is defined entirely by its first observation.
    discordant = []
    for k in sorted(table):
        v = table[k]
        hits = [v[0, a]["first_seen"] for a in (0, 1)]
        if hits[0] == hits[1]:
            continue
        hit, miss = hits.index(True), hits.index(False)
        item = {"task": k}
        for label, fn in (
            ("eventual_evidence", lambda r: r["ever_seen"]),
            ("raw", lambda r: r["passed"]),
            ("strict", strict_credit),
            ("cost", lambda r: r["cost"]),
        ):
            if fn(v[0, hit]) is not None:
                item[label] = fmean(fn(v[s, hit]) - fn(v[s, miss]) for s in range(SEEDS))
        discordant.append(item)
    result["first_evidence_contrast"] = {"questions": len(discordant), "by_task": discordant}
    for target in ("strict", "raw"):
        rows = [row for k in sorted(table) if (row := choice_record(k, table[k], target)) is not None]
        result[target], draws[target] = arm_summary(rows, name)
    write_json(root / "summary.json", result)
    return result, draws


def main(batch=False, replication=False):
    summaries, strict_draws = {}, []
    base = REPLICATION if replication else BATCH_OUT if batch else OUT
    for name in REPOS:
        summary, draws = analyze(name, base)
        summaries[name] = summary
        if draws["strict"] is not None:
            strict_draws.append(draws["strict"])
    local = {}
    for name, summary in summaries.items():
        s = summary["strict"]
        local[name] = bool(
            s["tasks"] >= 12
            and s["discovery_differences"] >= 6
            and s["delta"] > 0
            and s["selected_cost"] <= 1.1 * s["alternative_cost"]
        )
    pooled = {}
    if len(strict_draws) == len(REPOS):
        pooled = {k: fmean(s["strict"][k] for s in summaries.values()) for k in METRICS}
        pooled["intervals_95"] = intervals(np.mean(strict_draws, axis=0))
    decision = {
        "repository_criteria": local,
        "equal_repository_strict_selection": pooled,
        "advance": bool(all(local.values()) and pooled and pooled["intervals_95"]["delta"][0] > 0),
    }
    write_json(base / "analysis" / "summary.json", decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", action="store_true", help="Analyze queries taken from multi-call first turns")
    p.add_argument("--replication", action="store_true", help="Analyze the independent question cohort alone")
    args = p.parse_args()
    main(args.batch, args.replication)
