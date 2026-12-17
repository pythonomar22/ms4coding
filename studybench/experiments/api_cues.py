"""Test what verified public imports teach Inkling on its own practice questions."""

import argparse
import ast
import asyncio
import gzip
import json
from collections import Counter
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import graph, mutation
from ..run import write_json
from . import agreement, effort_pool, note_rehearsal, practice_memory, rehearsal_train
from ..train import dependence, episode, render
from .agreement_stats import strict_credit
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/api-cue-rehearsal-v1"
ARMS = ("plain", "cue", "rotated", "full", "trained_plain", "trained_cue")
PREFIX = "Repository imports from a previously verified study program:\n"
FEATURES = {
    "commerce": (
        "examples/retail/",
        "examples/travel/",
        "examples/entertainment/",
        "examples/demo_common/merchant_fixtures.py",
        "merchant-agent/core/merchant_agent/enrichment.py",
        "shopping-agent/core/shopping_agent/enrichment.py",
        "shopping-agent/core/shopping_agent/serialization.py",
    ),
    "openbot": (
        "server/src/routines/",
        "server/src/channels/summary.ts",
        "server/src/people/store.ts",
    ),
}
PY_PACKAGES = {
    "commerce_common",
    "merchant_agent",
    "shopping_agent",
    "demo_common",
    "retail",
    "travel",
    "entertainment",
    "telecom",
}


def repository_imports(n, program):
    lines = []
    if n == "commerce":
        for node in ast.walk(ast.parse(program)):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.split(".")[0] in PY_PACKAGES
            ):
                lines.append((node.lineno, ast.unparse(node)))
            elif isinstance(node, ast.Import):
                names = [a for a in node.names if a.name.split(".")[0] in PY_PACKAGES]
                if names:
                    lines.append((node.lineno, ast.unparse(ast.Import(names=names))))
    else:
        tree = graph.ts_parser(".ts").parse(program.encode())
        for stmt in tree.root_node.named_children:
            if stmt.type != "import_statement":
                continue
            path = stmt.child_by_field_name("source")
            if path is None or not path.text.decode().strip("'\x22").startswith(
                ("./server/", "./shared/")
            ):
                continue
            # Include only syntax from the import; a comment can contain behavioral instructions.
            raw = bytearray(stmt.text)
            for node in graph.descendants(stmt):
                if node.type == "comment":
                    a, b = (
                        node.start_byte - stmt.start_byte,
                        node.end_byte - stmt.start_byte,
                    )
                    raw[a:b] = b" " * (b - a)
            lines.append((stmt.start_byte, " ".join(raw.decode().split())))
    return "\n".join(dict.fromkeys(text for _, text in sorted(lines)))


def rotation(n, cues):
    ordered = sorted(
        cues,
        key=lambda k: (
            agreement.seed("api-cue-import-group", n, cues[k]),
            cues[k],
            agreement.seed("api-cue-rotation", n, k),
            k,
        ),
    )
    shift = max(Counter(cues.values()).values())
    rotated = {k: ordered[(i + shift) % len(ordered)] for i, k in enumerate(ordered)}
    if any(cues[k] == cues[d] for k, d in rotated.items()) or set(
        rotated.values()
    ) != set(cues):
        raise ValueError("Unable to assign distinct, multiset-matched controls")
    return rotated


@cache
def frame(n):
    bank = read(practice_memory.OUT / n / "sources.json")
    cards = ledger(
        practice_memory.OUT / n / "cards.jsonl", ["task"], {(k,) for k in bank}
    )
    ref, tasks, _, _, witnesses = note_rehearsal.setup(n, "correct")
    bundle, manifest = rehearsal_train.dataset(n)
    trained = read(rehearsal_train.root(n, "without") / "epoch-1.json")
    if trained["bundle_sha256"] != manifest["bundle_sha256"] or not trained["sampler"]:
        raise ValueError("The rehearsal checkpoint differs")
    cues = {}
    excluded = {}
    for k, record in bank.items():
        primary = k.split(":", 1)[1]
        if not primary.startswith(FEATURES[n]):
            excluded[k] = "outside registered feature scope"
            continue
        if dependence.digest(record["program"]) != record["program_sha256"]:
            raise ValueError("Reference program differs")
        cue = repository_imports(n, record["program"])
        if not cue:
            excluded[k] = "no static repository import"
            continue
        cues[k] = cue
    rotated = rotation(n, cues)
    details = {
        k: {
            "imports": c,
            "rotated_task": rotated[k],
            "rotated_imports": cues[rotated[k]],
            "program_sha256": bank[k]["program_sha256"],
            "note_sha256": ref["tasks"][k]["note_sha256"],
            "had_direct_target": f"0|{k}" in bundle,
            "files": bank[k]["files"],
        }
        for k, c in cues.items()
    }
    freeze(
        OUT / n / "frame.json",
        {
            "tasks": details,
            "excluded": excluded,
            "sampler": trained["sampler"],
            "bundle_sha256": manifest["bundle_sha256"],
        },
    )
    return (
        {k: tasks[k] for k in cues},
        witnesses,
        details,
        {k: cards[(k,)]["card"] for k in cues},
        trained["sampler"],
    )


@cache
def design(n, arm):
    tasks, witnesses, details, full, trained = frame(n)
    prompts = {}
    records = {}
    for k, t in tasks.items():
        v = details[k]
        cue = None
        if arm in ("cue", "trained_cue"):
            cue = PREFIX + v["imports"]
        elif arm == "rotated":
            cue = PREFIX + v["rotated_imports"]
        elif arm == "full":
            cue = full[k]
            if dependence.digest(cue) != v["note_sha256"]:
                raise ValueError("Incorrect full note")
        ids, parser = render.conversation(
            episode.opening(n, t.question, 0, cheatsheet=cue), None, 500
        )
        prompts[k, 0, 500] = (ids, parser)
        records[k] = {
            "multi": len({d["path"] for d in t.defs}) > 1,
            "views": {
                "0": {
                    "seeds": [
                        agreement.seed("minimal-api-cue-v1", n, k, i)
                        for i in range(effort_pool.DRAWS)
                    ],
                    "prompt_sha256": effort_pool.token_digest(ids),
                }
            },
        }
    cfg = {
        "arm": arm,
        "model": trained if arm.startswith("trained_") else MODEL,
        "efforts": [500],
        "budgets": [0],
        "draws": effort_pool.DRAWS,
        "cap": agreement.CAP,
        "window": agreement.WINDOW,
        "temperature": 1,
        "tasks": records,
    }
    freeze(OUT / arm / n / "config.json", cfg)
    return (
        cfg,
        tasks,
        prompts,
        dict.fromkeys(((k, 0) for k in tasks), (0, 0)),
        witnesses,
    )


def arrays(n, arm):
    cfg, tasks, prompts, _, witnesses = design(n, arm)
    root = OUT / arm / n
    keys = {(k, 0, 500, i) for k in tasks for i in range(effort_pool.DRAWS)}
    rows = ledger(root / "scores.jsonl", ["task", "budget", "effort", "draw"], keys)
    if keys != rows.keys():
        raise ValueError("Incomplete intervention")
    arr = []
    for k in sorted(tasks):
        ids, parser = prompts[k, 0, 500]
        sample = []
        for i in range(effort_pool.DRAWS):
            r = rows[k, 0, 500, i]
            with gzip.open(effort_pool.artifact(root, k, 0, 500, i), "rt") as f:
                obj = json.load(f)
            ans = render.reply(parser, obj["tokens"])["content"]
            if (
                r["input_tokens"] != len(ids)
                or r["output_tokens"] != len(obj["tokens"])
                or r["tokens_sha256"] != effort_pool.token_digest(obj["tokens"])
                or r["calibrated"] != (witnesses[k]["status"] == "calibrated")
                or r["truncated"] != obj["truncated"]
                or r["cost"] != len(ids) / 6 + len(obj["tokens"])
                or r["answer_sha256"] != dependence.digest(ans)
                or r["seed"] != cfg["tasks"][k]["views"]["0"]["seeds"][i]
            ):
                raise ValueError("Native replay or assignment differs")
            s = strict_credit({**r, "calibrated": (witnesses[k]["status"] == "calibrated")})
            if s is None:
                raise ValueError("Uncalibrated strict credit")
            sample.append([s, r["passed"], r["cost"], r["empty"], r["truncated"]])
        arr.append(np.mean(sample, axis=0))
    return np.array(arr)


def report():
    columns = ("strict", "raw", "cost", "empty_rate", "cut_rate")
    pairs = [
        ("cue", "rotated"),
        ("cue", "plain"),
        ("full", "plain"),
        ("full", "cue"),
        ("trained_cue", "cue"),
        ("trained_plain", "plain"),
        ("trained_cue", "trained_plain"),
    ]

    def describe(pt, bs):
        conditions = {
            a: dict(zip(columns, x.tolist(), strict=True)) for a, x in pt.items()
        }
        contrasts = {}
        for a, b in pairs:
            ci = np.quantile(bs[a] - bs[b], [0.025, 0.975], axis=0).T
            contrasts[a + " minus " + b] = {
                m: {"delta": float((pt[a] - pt[b])[i]), "task_95": ci[i].tolist()}
                for i, m in enumerate(columns)
            }
        den = pt["full"][0] - pt["plain"][0]
        return {
            "conditions": conditions,
            "contrasts": contrasts,
            "fraction_of_full_note_strict_gain": float(
                (pt["cue"][0] - pt["plain"][0]) / den
            )
            if den > 0
            else None,
        }

    values = {}
    per = {}
    for n in agreement.REPOS:
        xs = {a: arrays(n, a) for a in ARMS}
        tasks, _, records, _, _ = frame(n)
        ids = sorted(tasks)
        draws = np.random.default_rng(agreement.seed("minimal-api-ci", n)).integers(
            0, len(ids), size=(5000, len(ids))
        )
        pt = {a: x.mean(axis=0) for a, x in xs.items()}
        bs = {a: x[draws].mean(axis=1) for a, x in xs.items()}
        res = describe(pt, bs)
        res.update(
            tasks=len(ids),
            had_direct_target=sum(v["had_direct_target"] for v in records.values()),
            by_task={
                k: {
                    a: dict(zip(columns, v[i].tolist(), strict=True))
                    for a, v in xs.items()
                }
                for i, k in enumerate(ids)
            },
        )
        write_json(OUT / n / "result.json", res)
        values[n] = pt, bs
        per[n] = res
    pt = {a: np.mean([p[a] for p, b in values.values()], axis=0) for a in ARMS}
    bs = {a: np.mean([b[a] for p, b in values.values()], axis=0) for a in ARMS}
    res = describe(pt, bs)
    res["qualifies_import_focused_study"] = bool(
        all(
            r["contrasts"]["cue minus rotated"]["strict"]["delta"] >= 0.15
            for r in per.values()
        )
        and res["contrasts"]["cue minus rotated"]["strict"]["task_95"][0] > 0
    )
    write_json(OUT / "analysis/decision.json", res)
    print(
        "Import effect",
        res["contrasts"]["cue minus rotated"]["strict"],
        res["qualifies_import_focused_study"],
        flush=True,
    )


async def main(prepare, only):
    for n in agreement.REPOS:
        for a in ARMS:
            design(n, a)
        print(n, len(frame(n)[0]), "eligible", flush=True)
    if prepare:
        return
    if not only:
        load_dotenv(ROOT / ".env")
        service = tinker.ServiceClient()
        samplers = await run_all(
            [service.create_sampling_client(base_model=MODEL)]
            + [
                service.create_sampling_client(model_path=frame(n)[-1])
                for n in agreement.REPOS
            ]
        )
        trained = dict(zip(agreement.REPOS, samplers[1:], strict=True))
        # Share local worker slots across arms independently of remote sampler concurrency.
        local = {n: asyncio.Semaphore(3) for n in agreement.REPOS}
        try:
            await run_all(
                [
                    effort_pool.collect(
                        n,
                        trained[n] if a.startswith("trained_") else samplers[0],
                        directory=OUT / a,
                        build=lambda name, arm=a: design(name, arm),
                        budgets=(0,),
                        grade_slots=local[n],
                    )
                    for n in agreement.REPOS
                    for a in ARMS
                ]
            )
        finally:
            mutation.Copies.remove_all()
    report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    asyncio.run(main(args.prepare, args.report_only))
