"""Evaluate fixed source guides with exact, execution-derived answers at direct and k5."""

import asyncio
import fcntl
import json
import re
from collections import defaultdict

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement
from ..train import dependence, episode
from . import explanation_pool as pool
from .opening_query import freeze, ledger
from .paired_behavior import run_all
from .rule_guides import OUT

ARMS = ("base", "sheet", "A", "B")
FIELDS = ["arm", "task", "budget", "sample"]


def match(value, expected):
    if type(value) is bool or type(expected) is bool:
        return type(value) is type(expected) and value == expected
    if isinstance(value, dict) and isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            match(value[k], expected[k]) for k in value
        )
    if isinstance(value, list) and isinstance(expected, list):
        return len(value) == len(expected) and all(
            match(x, y) for x, y in zip(value, expected, strict=True)
        )
    return value == expected


def score(answer, expected, failed=False):
    text = answer.strip()
    fenced = re.fullmatch(
        r"```(?:json)?\s*\n(.*?)\n\s*```", text, re.DOTALL | re.IGNORECASE
    )
    if fenced:
        text = fenced[1]
    try:
        got = json.loads(text)
    except ValueError:
        got = None
    parsed = isinstance(got, list) and len(got) == len(expected)
    hits = (
        [int(match(x, y)) for x, y in zip(got, expected, strict=True)]
        if parsed and not failed
        else [0] * len(expected)
    )
    return {"parsed": parsed, "hits": hits, "credit": sum(hits) / len(hits)}


def design(n):
    d = OUT / n
    qs = pool.read(d / "questions.json")
    guides = pool.read(d / "guides.json")
    study = pool.read(d / "study.json")
    sheetroot = ROOT / "runs/direct-k5/cheatsheets"
    full = (sheetroot / (n + ".md")).read_text()
    if full.strip() != pool.read(sheetroot / (n + ".json"))["answer"].strip():
        raise ValueError("Original 50-call sheet differs from its native study record")
    sheets = {
        "base": None,
        "sheet": full,
        **{arm: guides[arm]["text"] for arm in ("A", "B")},
    }
    cfg = {
        "model": MODEL,
        "commit": study["commit"],
        "seed": 73189,
        "samples": 2,
        "budgets": [0, 5],
        "window": 65536,
        "temperature": 1,
        "final_effort": 500,
        "tool_effort": 900,
        "sheets": {a: dependence.digest(s) if s else None for a, s in sheets.items()},
        "assignment": study["assignment"],
        "present": {a: v["families"] for a, v in guides.items()},
        "questions_sha256": dependence.digest(json.dumps(qs, sort_keys=True)),
    }
    freeze(d / "config.json", cfg)
    return qs, sheets, cfg


async def run(n, s, *, folder=None, experiment=None, base_rows=None, shared_draws=None):
    root = folder or OUT / n
    questions, sheets, cfg = experiment or design(n)
    with (root / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        keys = {
            (a, k, b, i)
            for a in sheets
            for k in questions
            for b in cfg["budgets"]
            for i in range(cfg["samples"])
        }
        dest = root / "episodes.jsonl"
        rows = ledger(dest, FIELDS, keys)

        def sheet_for(arm, task):
            return sheets[arm][task] if isinstance(sheets[arm], dict) else sheets[arm]

        def save_copy(key, source, label):
            arm, task, budget, sample = key
            if (source["task"], source["budget"], source["sample"], source["seed"]) != (
                task,
                budget,
                sample,
                agreement.seed(
                    "rule-transfer-answer", cfg["seed"], n, task, budget, sample
                ),
            ):
                raise ValueError("Archived draw has a different assignment")
            value = {**source, "arm": arm, "reused": label}
            if key in rows and rows[key] != value:
                raise ValueError("Archived episode changed on resume")
            if key not in rows:
                agreement.append(dest, value)
                rows[key] = value

        primary = set(keys)
        copies = defaultdict(list)
        if shared_draws is not None:
            if base_rows is not None:
                raise ValueError("Select one sharing rule")
            primary.clear()
            owners = {}
            for key in sorted(keys):
                arm, task, budget, sample = key
                signature = task, budget, sample, sheet_for(arm, task)
                if signature in shared_draws:
                    old = shared_draws[signature]
                    save_copy(key, old, "archive:" + old["arm"])
                elif signature in owners:
                    copies[owners[signature]].append(key)
                else:
                    owners[signature] = key
                    primary.add(key)
        elif base_rows is not None:
            for key in sorted(keys):
                arm, task, budget, sample = key
                if sheet_for(arm, task) is not None:
                    continue
                old = base_rows["base", task, budget, sample]
                save_copy(key, old, "base")

        def publish_copies(owner):
            for key in copies.get(owner, ()):
                save_copy(key, rows[owner], "within:" + owner[0])

        for owner in copies.keys() & rows.keys():
            publish_copies(owner)

        async def one(key):
            a, k, b, i = key
            q = questions[k]
            seed = agreement.seed("rule-transfer-answer", cfg["seed"], n, k, b, i)
            ep = await episode.play(
                s,
                n,
                q["question"],
                b,
                65536,
                65536,
                temperature=1,
                cheatsheet=sheet_for(a, k),
                seed=seed,
                final_effort=cfg["final_effort"],
                record_api_errors=True,
            )
            row = {
                "answer": ep.answer,
                "failed": ep.failed,
                "capped": ep.truncated,
                "tool_calls": ep.tool_calls,
                "calls": [[len(c.prompt), len(c.tokens)] for c in ep.calls],
                "input": ep.input_tokens,
                "output": ep.output_tokens,
                "cost": ep.cost,
            }
            rec = {
                **dict(zip(FIELDS, key, strict=True)),
                **row,
                "seed": seed,
                **score(row["answer"], q["expected"], row["failed"] or row["capped"]),
            }
            if cfg.get("sampler_checkpoint"):
                rec["sampler_checkpoint"] = cfg["sampler_checkpoint"]
            agreement.append(dest, rec)
            rows[key] = rec
            publish_copies(key)
            if len(rows) % 80 == 0 or len(rows) == len(keys):
                print(n, len(rows), "/", len(keys), flush=True)

        await run_all([one(key) for key in sorted(primary - rows.keys())])
        saved = ledger(dest, FIELDS, keys)
        if saved.keys() != keys:
            raise ValueError("Incomplete guide evaluation")
        for (a, k, b, i), r in saved.items():
            out = score(
                r["answer"], questions[k]["expected"], r["failed"] or r["capped"]
            )
            if any(r[t] != v for t, v in out.items()) or r["seed"] != agreement.seed(
                "rule-transfer-answer", cfg["seed"], n, k, b, i
            ):
                raise ValueError("Stored answer grade or assignment changed")


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all([run(n, s) for n in agreement.REPOS])


if __name__ == "__main__":
    asyncio.run(main())
