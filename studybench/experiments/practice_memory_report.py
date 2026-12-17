"""Report the paired effort controls or screen a bank of retrieved practice records."""

import argparse
import json
from statistics import fmean

from ..run import write_json
from . import effort_pool, practice_memory, worked_report
from ..train import compare
from .agreement import REPOS
from ..train.validate import BASE

CONTROL = [
    "server-group-base",
    "server-group-sheet",
    "terminal-e500-base",
    "terminal-e500-sheet",
]
ARMS = ["base", "sheet", "program", "card"]
MEASURES = [*worked_report.ENDPOINTS, "k0_verified_unflagged", "k5_verified_unflagged"]
SCREEN = "practice-memory-screen-"
CHALLENGE = "practice-memory-challenge-"


def summarize(name, experiment):
    assignments = {}
    memory_conditions = {}
    if experiment == "control":
        labels = CONTROL
        ids = json.loads((effort_pool.OUT / name / "evaluation-tasks.json").read_text())
        slices = {}
        # Effect of effort within each baseline, plus sheet versus base at the same effort.
        contrasts = [
            (labels[0], labels[2]),
            (labels[1], labels[3]),
            (labels[2], labels[3]),
            (labels[0], labels[1]),
        ]
    elif experiment == "screen":
        labels = [SCREEN + c for c in ARMS]
        memory_conditions = {SCREEN + c: c for c in ("program", "card")}
        tasks = json.loads((practice_memory.OUT / name / "config.json").read_text())[
            "questions"
        ]
        ids = list(tasks)
        slices = {
            "shared_file": [k for k, r in tasks.items() if r["near"]],
            "different_file": [k for k, r in tasks.items() if not r["near"]],
        }
        contrasts = [
            (labels[i], labels[j])
            for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        ]
    elif experiment == "challenge":
        assignments = json.loads(
            (practice_memory.OUT / name / "application-assignments.json").read_text()
        )
        ids = json.loads((effort_pool.OUT / name / "evaluation-tasks.json").read_text())
        if set(assignments) != set(ids):
            raise ValueError("Reference population differs from the card assignment")
        card, shuffled = CHALLENGE + "card", CHALLENGE + "shuffled-card"
        labels = [*CONTROL, card, shuffled]
        memory_conditions = {card: "card", shuffled: "shuffled-card"}
        slices = {
            "shared_file": [k for k in ids if assignments[k]["near"]],
            "different_file": [k for k in ids if not assignments[k]["near"]],
        }
        contrasts = [(tag, card) for tag in [*CONTROL, shuffled]] + [
            (tag, shuffled) for tag in CONTROL[2:]
        ]
    else:
        raise ValueError(f"Unknown experiment {experiment}")
    report = {"tasks": len(ids), "episodes": {}, "slices": {}}
    for tag in labels:
        cfg, rows = compare.load_grid(tag, name)
        if (
            cfg["model"]
            or cfg.get("first_read") != "ordinary"
            or cfg.get("render_order") != "server"
            or cfg["seed"] != 2791
            or cfg["samples"] != 2
            or cfg["budgets"] != [0, 5]
            or cfg["max_tokens"] != 65536
            or cfg["window"] != 65536
        ):
            raise ValueError("Different weights, tool access, or draw protocol")
        expected_effort = 900 if tag.startswith("server-group-") else 500
        if (
            cfg.get("final_effort", 900) != expected_effort
            or cfg["cheatsheet"] != tag.endswith("-sheet")
            or cfg.get("practice_memory") != memory_conditions.get(tag)
        ):
            raise ValueError("Wrong note or effort condition")
        if (
            assignments
            and tag in memory_conditions
            and cfg["retrieved"]
            != {k: v[memory_conditions[tag]] for k, v in assignments.items()}
        ):
            raise ValueError(
                "Actual card text or assignment differs from the frozen control"
            )
        retained = [r for r in rows if r["task"] in ids]
        if len(retained) != len(ids) * 4 or any(
            r["cost"] != r["input_tokens"] / 6 + r["output_tokens"] for r in retained
        ):
            raise ValueError("Incomplete grid or inconsistent episode cost")
        report["episodes"][tag] = {
            "n": len(retained),
            "failed": sum(bool(r["failed"]) for r in retained),
            "empty": sum(not r["answer"].strip() for r in retained),
            "capped": sum(r["truncated"] for r in retained),
        }
    for ref, alt in contrasts:
        compared = compare.comparison(
            name, [ref, alt], [0, 5], 2, True, extra_slices=slices, task_subset=ids
        )
        for sl, it in compared["slices"].items():
            section = report["slices"].setdefault(
                sl, {"tasks": it["tasks"], "conditions": {}, "differences": {}}
            )
            for tag, values in it["expertise"].items():
                section["conditions"][tag] = {
                    "E2": values["passed"],
                    "strict_E2": values["verified_unflagged"],
                    "by_budget": it["means"][tag],
                }
            key = f"{alt} minus {ref}"
            section["differences"][key] = {
                k: it["paired_differences"][key][k] for k in MEASURES
            }
    folder = BASE / "comparisons" / name
    stem = (
        "terminal-effort-control"
        if experiment == "control"
        else "practice-memory-" + experiment
    )
    write_json(folder / f"{stem}-result.json", report)
    worked_report.snapshot(name, labels, folder / f"{stem}-grid.json", set(ids))
    return report


def screen_decision(reports, challenge=False):
    if set(reports) != set(REPOS):
        raise ValueError("The advancement rule requires both repositories")
    checks, winners = {}, []
    for arm in ("card",) if challenge else ("program", "card"):
        results, raw, strict = {}, [], []
        for n, report in reports.items():
            conditions = report["slices"]["all"]["conditions"]
            keys = (
                (*CONTROL[2:], CHALLENGE + arm)
                if challenge
                else (SCREEN + "base", SCREEN + "sheet", SCREEN + arm)
            )
            base, sheet, candidate = (conditions[k] for k in keys)
            raw.append(candidate["E2"] - base["E2"])
            strict.append(candidate["strict_E2"] - base["strict_E2"])
            k5 = (
                candidate["by_budget"]["5"]["passed"] - base["by_budget"]["5"]["passed"]
            )
            results[n] = {
                "beats_both": candidate["E2"] > max(base["E2"], sheet["E2"]),
                "k5_delta": k5,
            }
        qualifies = (
            all(v["beats_both"] and v["k5_delta"] >= -0.05 for v in results.values())
            and fmean(strict) >= 0
        )
        checks[arm] = {
            "repositories": results,
            "mean_raw_delta": fmean(raw),
            "mean_strict_delta": fmean(strict),
            "qualifies": qualifies,
        }
        if qualifies:
            winners.append(arm)
    winner = max(winners, key=lambda a: checks[a]["mean_raw_delta"], default=None)
    return {"arms": checks, "advance": winner}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=("control", "screen", "challenge"))
    p.add_argument("--repo", choices=REPOS, help="Inventory one completed repository")
    a = p.parse_args()
    names = [a.repo] if a.repo else REPOS
    results = {n: summarize(n, a.experiment) for n in names}
    for n, r in results.items():
        print(
            n,
            {
                k: [round(v["E2"], 3), round(v["strict_E2"], 3)]
                for k, v in r["slices"]["all"]["conditions"].items()
            },
            flush=True,
        )
    if a.experiment in ("screen", "challenge") and not a.repo:
        decision = screen_decision(results, a.experiment == "challenge")
        file = (
            "decision.json" if a.experiment == "screen" else "challenge-decision.json"
        )
        write_json(practice_memory.OUT / "analysis" / file, decision)
        print(json.dumps(decision), flush=True)
