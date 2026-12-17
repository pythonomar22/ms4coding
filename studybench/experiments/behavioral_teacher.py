"""Test which privileged study materials support outcome predictions on new inputs."""

import argparse
import asyncio

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, api_cues, rule_transfer
from ..train import data, dependence
from . import (
    rehearsal_behavior as beh,
)
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/behavioral-teacher-ceiling-v1"
ARMS = ("base", "program", "source", "examples", "combined", "rotated")
METRICS = ("credit", "strict", "cost")
SEED = 314077


def observed(cases, expected, original, study, path, blocked):
    if any(len(v) != len(cases) for v in (expected, original, study)):
        raise ValueError("Incomplete verification of previous inputs")
    candidates = {}
    path = tuple(path)
    for inp, old, r, s in zip(cases, expected, original, study, strict=True):
        key = beh.api.canon(inp)
        if key in blocked:
            raise ValueError("Found an evaluation input among old demonstrations")
        values = [beh.schema_study.leaves(v) for v in (old, r, s)]
        if (
            all(path in v for v in values)
            and len({beh.api.canon(v[path]) for v in values}) == 1
        ):
            candidates.setdefault(key, {"input": inp, "value": values[0][path]})
    seen, distinct, repeats = set(), [], []
    for k in sorted(
        candidates, key=lambda k: (agreement.seed("behavior-teacher-examples", k), k)
    ):
        v = candidates[k]
        content = beh.api.canon(v["value"])
        (repeats if content in seen else distinct).append(v)
        seen.add(content)
    return (distinct + repeats)[:6]


async def design(name):
    qs = read(beh.OUT / name / "questions.json")
    bank = beh.frame(name)[0]
    source_records = ledger(
        beh.OUT / name / "native.jsonl", ["task"], {(k,) for k in bank}
    )
    families = sorted({v["family"] for v in qs.values()})
    paths = {
        k: [r["path"] for r in source_records[k,]["confirmed_pairs"]] for k in families
    }
    blocked = {
        beh.api.canon(inp)
        for (k,), v in source_records.items()
        for r in v["confirmed_pairs"]
        for inp in r["args"]
    }
    shared = {}
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    native = folder / "demonstrations.jsonl"
    prior = ledger(native, ["task"], {(k,) for k in families})

    async def one(k):
        v = bank[k]
        rec = v["record"]
        programs = [rec["reference"], v["study_program"]]
        labels = await run_all(
            [beh.original_outputs(name, p, rec["cases"]) for p in programs]
        )
        if any(not isinstance(o, list) for o in labels):
            raise RuntimeError(f"Cannot verify old demonstration outputs for {k}")
        demos = [
            observed(rec["cases"], rec["outputs"], *labels, path, blocked)
            for path in paths[k]
        ]
        agreement.append(
            native,
            {
                "task": k,
                "by_question": demos,
                "paths": paths[k],
                "inputs": dependence.digest(beh.api.wire(rec["cases"])),
                "programs": [dependence.digest(p) for p in programs],
            },
        )

    await run_all([one(k) for k in families if (k,) not in prior])
    verified = ledger(native, ["task"], {(k,) for k in families})
    for k in families:
        v = bank[k]
        rec = v["record"]
        saved = verified[k,]
        if (
            saved["paths"] != paths[k]
            or saved["inputs"] != dependence.digest(beh.api.wire(rec["cases"]))
            or saved["programs"]
            != [
                dependence.digest(rec["reference"]),
                dependence.digest(v["study_program"]),
            ]
        ):
            raise ValueError("Old-case materials changed")
        prog = "Verified program for this practiced operation:\n" + v["study_program"]
        source = (
            prog
            + "\n\nProduction definitions used in study:\n"
            + data.source_block(name, v["t"].defs)
        )
        for i, (path, demos) in enumerate(
            zip(paths[k], saved["by_question"], strict=True)
        ):
            examples = (
                "Observed input and return value at output path "
                + beh.api.wire(path)
                + ":\n"
                + "\n".join(beh.api.wire(d) for d in demos)
            )
            shared[k + "#" + str(i)] = {
                "program": prog,
                "source": source,
                "examples": examples,
                "combined": source + "\n\n" + examples,
            }
    if qs.keys() != shared.keys():
        raise ValueError("Lost a registered behavioral question")
    rot = api_cues.rotation(name, {k: bank[k]["note"] for k in families})
    sheets = {a: {} for a in ARMS}
    for q, packs in shared.items():
        k = qs[q]["family"]
        other = rot[k]
        if other == k:
            raise ValueError(
                "Rotated material must come from a different practice task"
            )
        j = int(q.rsplit("#", 1)[1]) % len(paths[other])
        for a in ARMS:
            sheets[a][q] = (
                None
                if a == "base"
                else shared[other + "#" + str(j)]["combined"]
                if a == "rotated"
                else packs[a]
            )
    cfg = {
        "model": MODEL,
        "seed": SEED,
        "samples": 2,
        "budgets": [0],
        "window": 65536,
        "temperature": 1,
        "final_effort": 900,
        "tool_effort": 900,
        "questions": dependence.digest(beh.api.wire(qs)),
        "rotated": rot,
        "sheets": {
            a: {k: dependence.digest(t) if t else None for k, t in by.items()}
            for a, by in sheets.items()
        },
    }
    freeze(folder / "config.json", cfg)
    return qs, sheets, cfg


def summarize(points):
    comparisons = {}
    for a, b in [
        ("combined", "base"),
        ("combined", "rotated"),
        ("combined", "source"),
        ("combined", "examples"),
        ("source", "program"),
        ("examples", "base"),
        ("program", "base"),
    ]:
        d = points[a] - points[b]
        comparisons[a + " minus " + b] = {
            m: {
                "delta": float(d[0, i]),
                "file_95": np.quantile(d[1:, i], [0.025, 0.975]).tolist(),
            }
            for i, m in enumerate(METRICS)
        }
    return {
        "conditions": {
            a: dict(zip(METRICS, v[0].tolist(), strict=True)) for a, v in points.items()
        },
        "comparisons": comparisons,
    }


def report(name, ex):
    qs, _, cfg = ex
    keys = {(a, q, 0, i) for a in ARMS for q in qs for i in range(2)}
    rows = ledger(OUT / name / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete teacher observations")
    families = sorted({v["family"] for v in qs.values()})
    files = {v["family"]: v["file"] for v in qs.values()}
    unique = sorted(set(files.values()))
    rng = np.random.default_rng(agreement.seed("behavior-teacher-file-bootstrap", name))
    counts = rng.multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=5000
    )
    weights = np.vstack((np.ones(len(unique)), counts))[
        :, [unique.index(files[k]) for k in families]
    ]
    weights /= weights.sum(axis=1, keepdims=True)
    points, inv = {}, {}
    for a in ARMS:
        grid = []
        for k in families:
            group = []
            for q in sorted(qs):
                if qs[q]["family"] != k:
                    continue
                for i in range(cfg["samples"]):
                    r = rows[a, q, 0, i]
                    val = rule_transfer.score(
                        r["answer"], qs[q]["expected"], r["failed"] or r["capped"]
                    )
                    if (
                        any(val[m] != r[m] for m in val)
                        or abs(r["cost"] - sum(x / 6 + y for x, y in r["calls"])) > 1e-6
                        or r["seed"]
                        != agreement.seed("rule-transfer-answer", SEED, name, q, 0, i)
                    ):
                        raise ValueError("Invalid native score, seed or cost")
                    group.append(
                        [100 * val["credit"], 100 * all(val["hits"]), r["cost"]]
                    )
            grid.append(np.mean(group, axis=0))
        points[a] = weights @ np.array(grid)
        trials = [v for (arm, *_), v in rows.items() if arm == a]
        inv[a] = {
            "total": len(trials),
            "unparsed": sum(not r["parsed"] for r in trials),
            "failed_or_capped": sum(bool(r["failed"] or r["capped"]) for r in trials),
        }
    write_json(OUT / name / "result.json", {**summarize(points), "episodes": inv})
    return points


async def main(only):
    ex = dict(
        zip(
            agreement.REPOS,
            await run_all([design(n) for n in agreement.REPOS]),
            strict=True,
        )
    )
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                rule_transfer.run(n, s, folder=OUT / n, experiment=e)
                for n, e in ex.items()
            ]
        )
    repos = {n: report(n, e) for n, e in ex.items()}
    points = {a: np.mean([r[a] for r in repos.values()], axis=0) for a in ARMS}
    result = summarize(points)
    diffs = [
        result["comparisons"]["combined minus " + b]["credit"]
        for b in ("base", "rotated")
    ]
    checks = {
        "fifteen_points_and_positive_lower": all(
            v["delta"] >= 15 and v["file_95"][0] > 0 for v in diffs
        ),
        "both_positive": all(
            r["combined"][0, 0] > r["base"][0, 0] for r in repos.values()
        ),
    }
    write_json(
        OUT / "analysis/decision.json",
        {**result, "checks": checks, "advance": all(checks.values())},
    )
    print("privileged behavioral teacher", diffs, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
