"""Audit the five-arm fresh-seed note replication and estimate equal-repository expertise differences."""

import json
from collections import Counter, defaultdict

import numpy as np

from ..config import CODEBASES, MODEL, ROOT
from ..expertise import expertise
from ..run import write_json
from . import agreement, effort_pool, practice_memory
from ..train import compare, data, dependence, validate

ARMS = ("base", "sheet", "original", "replica", "placebo")
CONTRASTS = (
    ("original", "base"),
    ("original", "sheet"),
    ("replica", "base"),
    ("replica", "sheet"),
    ("replica", "original"),
    ("replica", "placebo"),
    ("placebo", "base"),
    ("placebo", "sheet"),
)
METRICS = ("passed", "strict", "cost", "input_tokens", "output_tokens")
ENDPOINTS = ("E2", "strict_E2", *[f"k{b}_{m}" for b in (0, 5) for m in METRICS])
FOLDER = validate.BASE / "comparisons"


def read(path):
    return json.loads(path.read_text())


def study_costs(name):
    sheet = read(ROOT / "runs/direct-k5/cheatsheets" / (name + ".json"))
    costs = {}
    for arm, root, candidates in (
        ("original", practice_memory.OUT, effort_pool.OUT),
        ("replica", practice_memory.REPEAT, practice_memory.REPEAT),
    ):
        cfg = read(root / name / "config.json")
        writer = read(root / name / "author-inventory.json")
        spend = cfg["practice_spend"]
        rows = list(
            map(
                json.loads,
                (candidates / name / "scores.jsonl").read_text().splitlines(),
            )
        )
        if (
            sum(r["input_tokens"] for r in rows) != spend["fresh_input"]
            or sum(r["output_tokens"] for r in rows) != spend["fresh_output"]
        ):
            raise ValueError(
                "The reported study costs do not match the candidate ledger"
            )
        prefix = spend["prefix_input_once"] / 6 + spend["prefix_output_once"]
        author = writer["writer_input"] / 6 + writer["writer_output"]
        by_budget = {
            str(b): sum(
                r["input_tokens"] / 6 + r["output_tokens"]
                for r in rows
                if r["budget"] == b
            )
            for b in (0, 5)
        }
        costs[arm] = {
            "application_study_cost": prefix + by_budget["5"] + author,
            "prefix": prefix,
            "candidate_finals": by_budget,
            "writer": author,
            "full_historical_cost": prefix + sum(by_budget.values()) + author,
        }
    costs["sheet"] = {
        "application_study_cost": sheet["input_tokens"] / 6 + sheet["output_tokens"]
    }
    costs["base"] = {"application_study_cost": 0}
    costs["placebo"] = costs["replica"]
    return costs


def collect(name):
    ids = read(effort_pool.OUT / name / "evaluation-tasks.json")
    tasks = validate.select_tasks(data.grouped_split(data.tasks(name))[1], ids)
    frozen = read(effort_pool.OUT / name / "config.json")
    sheet = (ROOT / "runs/direct-k5/cheatsheets" / (name + ".md")).read_text()
    cols = [
        "task",
        "budget",
        "sample",
        *METRICS,
        "failed",
        "empty",
        "truncated",
        "status",
    ]
    grid, arrays, inventory = {}, {}, {}
    for arm in ARMS:
        label = "practice-memory-repeat-" + arm
        cfg, rows = compare.load_grid(label, name)
        kind = {"original": "card", "replica": "card", "placebo": "shuffled-card"}.get(
            arm
        )
        bank = "replica" if arm in ("replica", "placebo") else "original"
        if (
            cfg["base_model"] != MODEL
            or cfg["model"]
            or cfg["budgets"] != [0, 5]
            or cfg["samples"] != 2
            or cfg["codebase"] != name
            or cfg["render_order"] != "server"
            or cfg["first_read"] != "ordinary"
            or cfg["seed"] != 8387
            or cfg["window"] != 65536
            or cfg["max_tokens"] != 65536
            or cfg["final_effort"] != 500
            or cfg["split"] != "challenge"
            or cfg["study_index"]
            or cfg["supplied_reads"]
            or cfg["tasks"] != ids
            or cfg["pool_sha256"] != frozen["pool_sha256"]
            or cfg["commit"] != CODEBASES[name].commit
            or cfg["task_subset_sha256"] != validate.population_digest(ids)
            or cfg["sheet_sha256"]
            != (dependence.digest(sheet) if arm == "sheet" else None)
            or cfg["cheatsheet"] != (arm == "sheet")
            or cfg.get("practice_memory") != kind
            or cfg.get("memory_bank", "original") != bank
        ):
            raise ValueError(
                f"Different population, study or inference protocol in {label}/{name}"
            )
        if kind:
            bank_root = (
                practice_memory.REPEAT if bank == "replica" else practice_memory.OUT
            )
            chosen = read(bank_root / name / "application-assignments.json")
            expected = {k: v[kind] for k, v in chosen.items()}
            _, actual, _ = practice_memory.sheets(
                name, tasks, kind, False, bank_root=bank_root
            )
            if actual != expected or cfg["retrieved"] != expected:
                raise ValueError(
                    "Evaluated note texts differ from the preassigned ones"
                )
        path = validate.BASE / label / name / f"dependence-v{dependence.VERSION}.jsonl"
        audit_rows = list(map(json.loads, path.read_text().splitlines()))
        audits = {validate.key(r): r for r in audit_rows}
        if audits.keys() != {validate.key(r) for r in rows} or len(audits) != len(
            audit_rows
        ):
            raise ValueError(f"Incomplete or duplicate audit for {label}/{name}")
        compact = []
        for r in sorted(rows, key=validate.key):
            a = audits[validate.key(r)]
            if (
                r["cost"] != r["input_tokens"] / 6 + r["output_tokens"]
                or a["answer_sha256"] != dependence.digest(r["answer"])
                or a["pool_sha256"] != cfg["pool_sha256"]
                or a["raw"] != r["passed"]
            ):
                raise ValueError("Stale score or inconsistent inference cost")
            r["strict"] = 0 if a["flags"] else a["verified_credit"] or 0
            r["empty"] = not r["answer"].strip()
            compact.append(
                [
                    *validate.key(r),
                    *(r[m] for m in METRICS),
                    r["failed"],
                    r["empty"],
                    r["truncated"],
                    a["status"],
                ]
            )
        grid[arm] = compact
        arrays[arm] = compare.task_array(rows, ids, [0, 5], METRICS)
        inventory[arm] = {
            "episodes": len(rows),
            "empty": sum(r["empty"] for r in rows),
            "capped": sum(r["truncated"] for r in rows),
            "failed": sum(bool(r["failed"]) for r in rows),
            "audit": dict(Counter(a["status"] for a in audit_rows)),
            "flagged": sum(bool(a["flags"]) for a in audit_rows),
        }
    pooled_grid = {"columns": cols, "rows": grid}
    write_json(FOLDER / name / "practice-memory-repeat-grid.json", pooled_grid)
    groups = {t.id: t.defs[0]["id"] for t in tasks}
    return arrays, [groups[k] for k in ids], inventory


def endpoints(means):
    # means: bootstrap draws x budgets x metrics
    e = []
    for i in (0, 1):
        e.append(
            [expertise([(row[2], row[i] * 100) for row in draw]) for draw in means]
        )
    return np.column_stack([*e, means.reshape(len(means), -1)])


def interval_report(estimates, bootstrap, contrasts_to_estimate=CONTRASTS):
    conditions = {
        k: dict(zip(ENDPOINTS, v.tolist(), strict=True)) for k, v in estimates.items()
    }
    contrasts = {}
    for a, b in contrasts_to_estimate:
        point = estimates[a] - estimates[b]
        intervals = {
            label: np.quantile(grid[a] - grid[b], [0.025, 0.975], axis=0).T.tolist()
            for label, grid in bootstrap.items()
        }
        contrasts[f"{a} minus {b}"] = {
            m: {
                "delta": float(point[i]),
                **{mode + "_95": bounds[i] for mode, bounds in intervals.items()},
            }
            for i, m in enumerate(ENDPOINTS)
        }
    return {"conditions": conditions, "contrasts": contrasts}


def distribution(arrays, definitions, repo_seed):
    n = len(definitions)
    estimates = {a: endpoints(x.mean(axis=0)[None])[0] for a, x in arrays.items()}
    by_definition = defaultdict(list)
    for i, d in enumerate(definitions):
        by_definition[d].append(i)
    bootstrap = {}
    for label, blocks in (
        ("task", [[i] for i in range(n)]),
        ("definition", list(by_definition.values())),
    ):
        draws = np.random.default_rng(repo_seed).multinomial(
            len(blocks), [1 / len(blocks)] * len(blocks), size=5000
        )
        weights = np.zeros((len(draws), n))
        for i, block in enumerate(blocks):
            weights[:, block] = draws[:, i : i + 1]
        weights /= weights.sum(axis=1, keepdims=True)
        bootstrap[label] = {
            a: endpoints(np.einsum("rt,tbm->rbm", weights, arr))
            for a, arr in arrays.items()
        }
    return estimates, bootstrap


def run():
    repositories, point, draws = {}, {}, {}
    for name in agreement.REPOS:
        arrays, definitions, inv = collect(name)
        point[name], draws[name] = distribution(
            arrays, definitions, agreement.seed("replica-report", name)
        )
        rep = repositories[name] = interval_report(point[name], draws[name])
        rep.update(
            episodes=inv, tasks=len(definitions), definitions=len(set(definitions))
        )
        rep["study_costs"] = study_costs(name)
        write_json(FOLDER / name / "practice-memory-repeat-result.json", rep)
    avg = {a: np.mean([v[a] for v in point.values()], axis=0) for a in ARMS}
    paired = {
        group: {a: np.mean([v[group][a] for v in draws.values()], axis=0) for a in ARMS}
        for group in ("task", "definition")
    }
    summary = interval_report(avg, paired)
    gate = {}
    for arm in ("original", "replica"):
        checks = {}
        for name, rep in repositories.items():
            cond = rep["conditions"]
            checks[name] = {
                "beats_both": cond[arm]["E2"]
                > max(cond["base"]["E2"], cond["sheet"]["E2"]),
                "k5_raw_delta": cond[arm]["k5_passed"] - cond["base"]["k5_passed"],
            }
        strict = summary["contrasts"][arm + " minus base"]["strict_E2"]["delta"]
        gate[arm] = {
            "repositories": checks,
            "equal_repo_strict_delta": strict,
            "advance": strict >= 0
            and all(
                v["beats_both"] and v["k5_raw_delta"] >= -0.05 for v in checks.values()
            ),
        }
    summary.update(
        seed=8387,
        resamples=5000,
        rule=gate,
        both_banks_qualify=all(v["advance"] for v in gate.values()),
    )
    write_json(practice_memory.REPEAT / "analysis" / "replication.json", summary)
    for name, rep in repositories.items():
        print(
            name,
            {
                a: [round(rep["conditions"][a][m], 2) for m in ("E2", "strict_E2")]
                for a in ARMS
            },
        )
    print(json.dumps(gate), flush=True)


if __name__ == "__main__":
    run()
