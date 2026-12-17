"""Compare frozen study banks on app-behavior questions using a separately calibrated, blind claim grader."""

import argparse
import asyncio
import fcntl
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import tinker
from dotenv import load_dotenv

from .. import grade
from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement, practice_memory
from ..train import compare, dependence, episode
from . import (
    explanation_pool as pool,
)
from . import (
    memory_replica_report as stats,
)
from .opening_query import freeze, ledger
from .worked_retention import gather_logged

OUT = pool.OUT
ARMS = stats.ARMS
SEED = 9323


def spec(name):
    q = pool.read(OUT / name / "questions.json")
    if not pool.read(OUT / "analysis" / "calibration.json")["advance"]:
        raise ValueError("The two-repository blinded grader calibration did not pass")
    if not pool.read(practice_memory.REPEAT / "analysis" / "replication.json")[
        "both_banks_qualify"
    ]:
        raise ValueError("The independent note replication did not qualify")
    tasks = [
        SimpleNamespace(id=k, question=r["question"]) for k, r in sorted(q.items())
    ]
    original = (ROOT / "runs/direct-k5/cheatsheets" / (name + ".md")).read_text()
    if (
        original.strip()
        != pool.read(ROOT / "runs/direct-k5/cheatsheets" / (name + ".json"))[
            "answer"
        ].strip()
    ):
        raise ValueError("The original sheet changed")
    sheets = {
        "base": {t.id: None for t in tasks},
        "sheet": {t.id: original for t in tasks},
    }
    assignments = {}
    for arm in ("original", "replica", "placebo"):
        bank = practice_memory.OUT if arm == "original" else practice_memory.REPEAT
        (
            ss,
            selected,
            _,
        ) = practice_memory.sheets(
            name,
            tasks,
            "shuffled-card" if arm == "placebo" else "card",
            False,
            bank_root=bank,
        )
        sheets[arm] = ss
        assignments[arm] = selected
    if Counter(sheets["replica"].values()) != Counter(sheets["placebo"].values()):
        raise ValueError("The shuffled notes differ in their contents")
    records = {
        k: {
            "question_sha256": dependence.digest(r["question"]),
            "rubric_sha256": dependence.digest(json.dumps(r, sort_keys=True)),
            "definition": r["definition"],
        }
        for k, r in q.items()
    }
    config = {
        "model": MODEL,
        "commit": CODEBASES[name].commit,
        "budgets": [0, 5],
        "seed": SEED,
        "samples": 2,
        "effort": 500,
        "tool_effort": 900,
        "temperature": 1,
        "window": 65536,
        "max_tokens": 65536,
        "tasks": records,
        "retrieved": assignments,
        "sheet_sha256": dependence.digest(original),
    }
    freeze(OUT / name / "evaluation.json", config)
    return q, sheets, config


async def run(
    name,
    sampler,
    *,
    folder=None,
    design=None,
    baseline=None,
    share_draws=False,
    judge_sampler=None,
    observe=None,
):
    folder = folder or OUT / name
    q, sheets, cfg = design or spec(name)
    final_effort = cfg.get("final_effort", cfg.get("effort", 500))
    if cfg.get("sampler_checkpoint") and (
        judge_sampler is None or judge_sampler is sampler
    ):
        raise ValueError("Checkpoint answers require a separate base-model judge")
    fields = ["arm", "task", "budget", "sample"]
    keys = {
        (a, k, b, i)
        for a in sheets
        for k in q
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    with (folder / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trials = folder / "answers.jsonl"
        grades = folder / "grades.jsonl"
        rows = ledger(trials, fields, keys)
        scored = ledger(grades, fields, keys)
        if not scored.keys() <= rows.keys():
            raise ValueError("Answer missing for a stored grade")

        if baseline is not None:
            reference_rows, reference_grades = baseline
            for arm, task, budget, sample in sorted(keys):
                if sheets[arm][task] is not None:
                    continue
                new_key = arm, task, budget, sample
                old_key = "base", task, budget, sample
                row = {**reference_rows[old_key], "arm": arm, "reused": "base"}
                result = {**reference_grades[old_key], "arm": arm, "reused": "base"}
                if (
                    row.get("final_effort", 500) != final_effort
                    or row["sheet_sha256"] is not None
                    or row["prompt_sha256"] != cfg["tasks"][task]["question_sha256"]
                    or result["answer_sha256"] != dependence.digest(row["answer"])
                    or result["rubric_sha256"] != cfg["tasks"][task]["rubric_sha256"]
                    or row["seed"]
                    != agreement.seed(
                        "explanatory-answer", cfg["seed"], name, task, budget, sample
                    )
                ):
                    raise ValueError(
                        "An archived no-note draw differs from its assigned prompt or grade"
                    )
                for dest, target, value in (
                    (trials, rows, row),
                    (grades, scored, result),
                ):
                    if new_key not in target:
                        agreement.append(dest, value)
                        target[new_key] = value
                    elif target[new_key] != value:
                        raise ValueError("A reused episode changed on resume")

        async def one(a, k, b, i):
            key = (a, k, b, i)
            draw = agreement.seed("explanatory-answer", cfg["seed"], name, k, b, i)
            if key not in rows:
                ep = await episode.play(
                    sampler,
                    name,
                    q[k]["question"],
                    b,
                    65536,
                    65536,
                    temperature=1,
                    cheatsheet=sheets[a][k],
                    seed=draw,
                    render_order="server",
                    final_effort=final_effort,
                )
                row = {
                    **(
                        {"sampler_checkpoint": cfg["sampler_checkpoint"]}
                        if "sampler_checkpoint" in cfg
                        else {}
                    ),
                    **({"final_effort": final_effort} if final_effort != 500 else {}),
                    "arm": a,
                    "task": k,
                    "budget": b,
                    "sample": i,
                    "seed": draw,
                    "answer": ep.answer,
                    "failed": ep.failed,
                    "truncated": ep.truncated,
                    "tool_calls": ep.tool_calls,
                    "seconds": ep.seconds,
                    "cost": ep.cost,
                    "input_tokens": ep.input_tokens,
                    "output_tokens": ep.output_tokens,
                    "calls": [
                        [len(c.prompt), len(c.tokens), c.tools, c.truncated, c.elided]
                        for c in ep.calls
                    ],
                    "prompt_sha256": cfg["tasks"][k]["question_sha256"],
                    "sheet_sha256": dependence.digest(sheets[a][k])
                    if sheets[a][k]
                    else None,
                }
                if observe is not None:
                    row["observation_metrics"] = observe(ep, q[k])
                agreement.append(trials, row)
                rows[key] = row
                if len(rows) % 40 == 0 or len(rows) == len(keys):
                    print(name, "answered", len(rows), "/", len(keys), flush=True)
            row = rows[key]
            if key not in scored:
                g = await grade.grade(
                    pool.Judge(sampler if judge_sampler is None else judge_sampler),
                    CODEBASES[name],
                    q[k],
                    row["answer"],
                )
                rec = {
                    **(
                        {"judge_model": cfg["judge_model"]}
                        if "judge_model" in cfg
                        else {}
                    ),
                    **dict(zip(fields, key, strict=True)),
                    "answer_sha256": dependence.digest(row["answer"]),
                    "rubric_sha256": cfg["tasks"][k]["rubric_sha256"],
                    **g,
                }
                agreement.append(grades, rec)
                scored[key] = rec
                if len(scored) % 40 == 0 or len(scored) == len(keys):
                    print(name, "graded", len(scored), "/", len(keys), flush=True)

        primary = set(keys)
        aliases = {}
        if share_draws:
            if baseline is not None:
                raise ValueError("Select either within-run or archived paired draws")
            primary.clear()
            owners = {}
            for key in sorted(keys, key=lambda k: (k[0] != "base", k)):
                a, k, b, i = key
                signature = (k, b, i, sheets[a][k])
                owner = owners.setdefault(signature, key)
                if owner == key:
                    primary.add(key)
                else:
                    aliases[key] = owner
        todo = sorted(
            primary - scored.keys(),
            key=lambda k: agreement.seed("explanation-order", name, *k),
        )
        print(name, "submitting", len(todo), "ready episodes or grades", flush=True)
        await gather_logged([(k, one(*k)) for k in todo])
        for key, owner in aliases.items():
            for dest, target in ((trials, rows), (grades, scored)):
                value = {**target[owner], "arm": key[0], "reused": owner[0]}
                if key in target and target[key] != value:
                    raise ValueError("An aliased answer or grade changed on resume")
                if key not in target:
                    agreement.append(dest, value)
                    target[key] = value
        if rows.keys() != keys or scored.keys() != keys:
            raise ValueError("Incomplete explanatory comparison")


def data_for_report(name, *, folder=None, design=None):
    folder = folder or OUT / name
    q, sheets, cfg = design or spec(name)
    ids = sorted(q)
    fields = ["arm", "task", "budget", "sample"]
    keys = {
        (arm, k, b, i)
        for arm in sheets
        for k in ids
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    ans = ledger(folder / "answers.jsonl", fields, keys)
    gr = ledger(folder / "grades.jsonl", fields, keys)
    if ans.keys() != keys or gr.keys() != keys:
        raise ValueError("Incomplete explanatory grid")
    records = {a: [] for a in sheets}
    compact = []
    inv = {}
    for key in sorted(keys):
        arm, k, b, i = key
        r = ans[key]
        g = gr[key]
        sha = dependence.digest(r["answer"])
        expected_sheet = dependence.digest(sheets[arm][k]) if sheets[arm][k] else None
        if (
            r.get("final_effort", 500)
            != cfg.get("final_effort", cfg.get("effort", 500))
            or g["answer_sha256"] != sha
            or g["rubric_sha256"] != cfg["tasks"][k]["rubric_sha256"]
            or r["seed"]
            != agreement.seed("explanatory-answer", cfg["seed"], name, k, b, i)
            or r["sheet_sha256"] != expected_sheet
            or r["prompt_sha256"] != cfg["tasks"][k]["question_sha256"]
            or r["input_tokens"] != sum(x[0] for x in r["calls"])
            or r["output_tokens"] != sum(x[1] for x in r["calls"])
            or r["cost"] != r["input_tokens"] / 6 + r["output_tokens"]
        ):
            raise ValueError("Prompt assignment, answer or accounting differs")
        claims = (
            grade.parse(json.dumps({"claims": g["claims"]}), q[k]["rubric"])
            if r["answer"].strip()
            else []
        )
        if claims is None:
            raise ValueError("Incomplete rubric")
        weights = {c["claim_id"]: c["weight"] for c in q[k]["rubric"]}
        score = sum(float(x["score"]) * weights[x["claim_id"]] for x in claims)
        if score != g["score"]:
            raise ValueError("Grade differs from its per-claim scores")
        row = {**r, "passed": score / 100, "empty": not r["answer"].strip()}
        # The aggregate endpoint uses open-response claim credit. There is no mutation-credit counterpart.
        records[arm].append(row)
        compact.append(
            [*key, row["passed"], r["cost"], r["input_tokens"], r["output_tokens"], sha]
        )
    arrays = {}
    for arm, rows in records.items():
        inv[arm] = {
            "episodes": len(rows),
            "empty": sum(r["empty"] for r in rows),
            "capped": sum(r["truncated"] for r in rows),
            "failed": sum(bool(r["failed"]) for r in rows),
        }
        raw = compare.task_array(
            rows,
            ids,
            cfg["budgets"],
            ["passed", "cost", "input_tokens", "output_tokens"],
        )
        # The shared endpoint function takes two accuracy columns. Discard its unused duplicate in the report.
        arrays[arm] = raw[:, :, [0, 0, 1, 2, 3]]
    write_json(
        folder / "grid.json",
        {
            "columns": [*fields, "credit", "cost", "input", "output", "answer_sha256"],
            "rows": compact,
        },
    )
    return arrays, [q[k]["definition"] for k in ids], inv


def drop_unused(s):
    for key in ("conditions", "contrasts"):
        for row in s[key].values():
            for col in list(row):
                if "strict" in col:
                    del row[col]
    return s


def report():
    pt, bs, repos = {}, {}, {}
    for n in agreement.REPOS:
        arrays, defs, inv = data_for_report(n)
        pt[n], bs[n] = stats.distribution(
            arrays, defs, agreement.seed("explanatory-interval", n)
        )
        rep = drop_unused(stats.interval_report(pt[n], bs[n]))
        rep.update(tasks=len(defs), definitions=len(set(defs)), inventory=inv)
        write_json(OUT / n / "result.json", rep)
        repos[n] = rep
    pp = {a: np.mean([v[a] for v in pt.values()], axis=0) for a in ARMS}
    bb = {
        g: {a: np.mean([v[g][a] for v in bs.values()], axis=0) for a in ARMS}
        for g in ("task", "definition")
    }
    pooled = drop_unused(stats.interval_report(pp, bb))
    checks = {}
    for n, r in repos.items():
        c = r["conditions"]
        checks[n] = {
            a: {
                "beats_both": c[a]["E2"] > max(c["base"]["E2"], c["sheet"]["E2"]),
                "k5_delta": c[a]["k5_passed"] - c["base"]["k5_passed"],
            }
            for a in ("original", "replica")
        }
    lower = pooled["contrasts"]["replica minus base"]["E2"]["task_95"][0]
    ok = (
        all(
            v["beats_both"] and v["k5_delta"] >= -0.05
            for r in checks.values()
            for v in r.values()
        )
        and lower > 0
    )
    pooled.update(repositories=checks, advance=ok)
    write_json(OUT / "analysis" / "explanatory.json", pooled)
    print(
        "explanatory transfer",
        checks,
        "pooled replica lower bound",
        lower,
        "advance",
        ok,
        flush=True,
    )


async def main():
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    results = await asyncio.gather(
        *(run(n, sampler) for n in agreement.REPOS), return_exceptions=True
    )
    for r in results:
        if isinstance(r, BaseException):
            raise r
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if a.report_only:
        report()
    else:
        asyncio.run(main())
