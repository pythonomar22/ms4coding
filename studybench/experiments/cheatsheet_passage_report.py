"""Compare the short original-sheet passages with matched full-sheet, no-study and practice-note controls."""

import argparse
import json
from statistics import fmean

from ..run import write_json
from . import agreement, cheatsheet_passages, effort_pool, practice_memory, worked_report
from ..train import compare, data, validate
from .opening_query import freeze
from .practice_memory_report import MEASURES

OUT = practice_memory.OUT.parent / "cheatsheet-passages-v1"


def read(p):
    return json.loads(p.read_text())


def report(name, stage):
    screen = stage == "screen"
    seed = 2791 if screen else 8387
    split = "memory-transfer" if screen else "challenge"
    tasks = validate.population(name, data.tasks(name), split)
    if not screen:
        tasks = validate.select_tasks(
            tasks, read(effort_pool.OUT / name / "evaluation-tasks.json")
        )
    ids = [t.id for t in tasks]
    controls = (
        ["practice-memory-screen-" + x for x in ("base", "sheet", "card")]
        if screen
        else [
            "practice-memory-repeat-" + x
            for x in ("base", "sheet", "original", "replica", "placebo")
        ]
    )
    prefix = "sheet-passages-" + stage + "-"
    alts = [prefix + "topical"] if screen else [prefix + "topical", prefix + "shuffled"]
    result = {
        "tasks": len(tasks),
        "seed": seed,
        "conditions": {},
        "paired": {},
        "episodes": {},
    }
    for label in [*controls, *alts]:
        cfg, rows = compare.load_grid(label, name)
        if (
            cfg["model"]
            or cfg["split"] != split
            or cfg["render_order"] != "server"
            or cfg["first_read"] != "ordinary"
            or cfg["budgets"] != [0, 5]
            or cfg["seed"] != seed
            or cfg["samples"] != 2
            or cfg["final_effort"] != 500
            or cfg["window"] != 65536
            or cfg["max_tokens"] != 65536
            or cfg["tasks"] != ids
        ):
            raise ValueError("Different population or inference settings")
        if label in alts:
            kind = label.removeprefix(prefix)
            manifest = stage if screen else stage + "-" + kind
            frozen = read(OUT / name / (manifest + ".json"))
            _, assignments, _, source = cheatsheet_passages.sheets(
                name, tasks, kind == "shuffled"
            )
            if (
                cfg["sheet_passages"] != kind
                or cfg["retrieved"] != frozen["assignments"]
                or frozen["assignments"] != assignments
                or cfg["source_sheet_sha256"] != source
                or source != frozen["source_sha256"]
                or cfg["cheatsheet"]
                or cfg["study_index"]
                or cfg.get("practice_memory")
            ):
                raise ValueError("Rendered passages differ from the frozen assignments")
        if any(r["cost"] != r["input_tokens"] / 6 + r["output_tokens"] for r in rows):
            raise ValueError("Episode accounting discrepancy")
        result["episodes"][label] = {
            "n": len(rows),
            "failed": sum(bool(r["failed"]) for r in rows),
            "empty": sum(not r["answer"].strip() for r in rows),
            "capped": sum(r["truncated"] for r in rows),
        }
    for base in [*controls, *alts[1:]]:
        s = compare.comparison(name, [base, alts[0]], [0, 5], 2, True, task_subset=ids)[
            "slices"
        ]["all"]
        for label in (base, alts[0]):
            score = s["expertise"][label]
            result["conditions"][label] = {
                "E2": score["passed"],
                "strict_E2": score["verified_unflagged"],
                "by_budget": s["means"][label],
            }
        dif = alts[0] + " minus " + base
        result["paired"][dif] = {m: s["paired_differences"][dif][m] for m in MEASURES}
    cand, base, sheet = [result["conditions"][a] for a in (alts[0], *controls[:2])]
    result["checks"] = {
        "beats_both": cand["E2"] > max(base["E2"], sheet["E2"]),
        "k5_delta": cand["by_budget"]["5"]["passed"] - base["by_budget"]["5"]["passed"],
        "strict_delta": cand["strict_E2"] - base["strict_E2"],
    }
    folder = validate.BASE / "comparisons" / name
    write_json(folder / f"sheet-passages-{stage}-result.json", result)
    worked_report.snapshot(
        name, [*controls, *alts], folder / f"sheet-passages-{stage}-grid.json", set(ids)
    )
    print(
        name,
        {a: round(result["conditions"][a]["E2"], 3) for a in result["conditions"]},
        result["checks"],
        flush=True,
    )
    return result["checks"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("screen", "challenge"))
    stage = p.parse_args().stage
    checks = {n: report(n, stage) for n in agreement.REPOS}
    advance = (
        all(c["beats_both"] and c["k5_delta"] >= -0.05 for c in checks.values())
        and fmean(c["strict_delta"] for c in checks.values()) >= 0
    )
    freeze(
        OUT / "analysis" / (stage + ".json"),
        {"repositories": checks, "advance": advance},
    )
    print("advance", advance, flush=True)
