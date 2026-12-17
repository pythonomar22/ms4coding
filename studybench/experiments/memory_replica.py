"""Independently resample the study programs, rewrite the notes and freeze the second retrieval bank."""

import argparse
import asyncio
import gzip
import json
from collections import Counter

import tinker
from dotenv import load_dotenv

from ..agent import _view
from ..config import MODEL, ROOT
from ..practice import mutation
from . import agreement, effort_pool, practice_memory, worked_pool
from ..train import data, dependence, render
from .opening_query import freeze, ledger
from ..train.validate import multi_file, select_tasks

OUT = practice_memory.REPEAT
SEED_KEY = "memory-repeat-candidates-v2"


def setup(name):
    _, prior, pool = effort_pool.sources(name)
    first = json.loads((effort_pool.OUT / name / "config.json").read_text())
    if set(first["tasks"]) != set(pool) or first["pool_sha256"] != prior["pool_sha256"]:
        raise ValueError(
            "Independent study cohort differs from the original 32 questions"
        )
    tasks, views, prompts, records, skipped = {}, {}, {}, {}, {}
    for k, t in pool.items():
        origin = worked_pool.source_dir(name, prior["tasks"][k])
        ep = agreement.load_trace(agreement.trace_path(origin, t, 1))
        if ep.failed or not ep.calls:
            raise ValueError("Archived independent study search failed")
        last = ep.calls[-1]
        if last.tools or ep.tool_calls != 5:
            skipped[k] = {
                "tool_calls": ep.tool_calls,
                "input": ep.input_tokens,
                "output": ep.output_tokens,
            }
            continue
        history = _view(ep.messages[:-1], last.elided)
        for e in effort_pool.EFFORTS:
            prompts[k, 5, e] = render.conversation(history, None, effort=e)
        if prompts[k, 5, 900][0] != last.prompt:
            raise ValueError("Independent source state failed exact rendering")
        digests = {
            str(e): effort_pool.token_digest(prompts[k, 5, e][0])
            for e in effort_pool.EFFORTS
        }
        previous = first["tasks"][k]["views"]["5"]
        seeds = [agreement.seed(SEED_KEY, name, k, i) for i in range(effort_pool.DRAWS)]
        if digests["900"] == previous["prompt_sha256"]["900"] or set(seeds) & set(
            previous["seeds"]
        ):
            raise ValueError("A study context or seed was reused")
        pi, po = ep.input_tokens - len(last.prompt), ep.output_tokens - len(last.tokens)
        views[k, 5] = pi, po
        tasks[k] = t
        records[k] = {
            "multi": multi_file(t.defs),
            "views": {
                "5": {
                    "prefix_input": pi,
                    "prefix_output": po,
                    "seeds": seeds,
                    "prompt_sha256": digests,
                }
            },
        }
    cfg = {
        "model": MODEL,
        "pool_sha256": first["pool_sha256"],
        "history_draw": 1,
        "skipped": skipped,
        "tasks": records,
        "temperature": 1,
        "cap": agreement.CAP,
        "window": agreement.WINDOW,
        "efforts": list(effort_pool.EFFORTS),
        "draws": effort_pool.DRAWS,
    }
    witnesses = effort_pool.source_witnesses(
        name, {k: prior["tasks"][k] for k in tasks}
    )
    return cfg, tasks, prompts, views, witnesses


def finish(name):
    root = OUT / name
    cfg, tasks, prompts, views, witnesses = setup(name)
    if cfg != json.loads((root / "candidate-config.json").read_text()):
        raise ValueError("Second study candidate manifest changed")
    keys = {
        (k, 5, e, i)
        for k in tasks
        for e in effort_pool.EFFORTS
        for i in range(effort_pool.DRAWS)
    }
    rows = ledger(root / "scores.jsonl", ["task", "budget", "effort", "draw"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete independent study candidates")
    for (k, b, e, i), r in rows.items():
        with gzip.open(effort_pool.artifact(root, k, b, e, i), "rt") as f:
            obj = json.load(f)
        tokens = obj["tokens"]
        ids, parser = prompts[k, b, e]
        message = render.reply(parser, tokens)
        pi, po = views[k, b]
        if (
            r["tokens_sha256"] != effort_pool.token_digest(tokens)
            or r["answer_sha256"] != dependence.digest(message["content"])
            or r["empty"] != bool(not message["content"].strip())
            or r["tool_reply"] != bool(message.get("tool_calls"))
            or r["input_tokens"] != len(ids)
            or r["output_tokens"] != len(tokens)
            or r["cost"] != (len(ids) + pi) / 6 + po + len(tokens)
            or r["truncated"] != obj["truncated"]
            or r["seed"] != cfg["tasks"][k]["views"]["5"]["seeds"][i]
            or r["calibrated"] != (witnesses[k]["status"] == "calibrated")
        ):
            raise ValueError(
                "Independent native completion differs from its grade or assignment"
            )
    bank = practice_memory.select_bank(root, tasks, prompts, rows)
    freeze(root / "sources.json", bank)
    orig = json.loads((practice_memory.OUT / name / "sources.json").read_text())
    both = sorted(bank.keys() & orig.keys())
    spend = {
        "fresh_input": sum(r["input_tokens"] for r in rows.values()),
        "fresh_output": sum(r["output_tokens"] for r in rows.values()),
        "prefix_input_once": sum(pi for pi, po in views.values())
        + sum(x["input"] for x in cfg["skipped"].values()),
        "prefix_output_once": sum(po for pi, po in views.values())
        + sum(x["output"] for x in cfg["skipped"].values()),
    }
    manifest = {
        "model": MODEL,
        "writer": practice_memory.INSTRUCTION,
        "writer_effort": 500,
        "writer_cap": 12000,
        "visible_limit": 240,
        "author_seed_key": "memory-repeat-author-v2",
        "pool_sha256": cfg["pool_sha256"],
        "records": sorted(bank),
        "source_bank_sha256": dependence.digest(json.dumps(bank, sort_keys=True)),
        "practice_spend": spend,
        "overlap_with_first_bank": both,
        "identical_programs": sorted(
            k for k in both if bank[k]["program_sha256"] == orig[k]["program_sha256"]
        ),
    }
    freeze(root / "config.json", manifest)
    print(
        name,
        "second study",
        len(rows),
        "draws",
        len(bank),
        "eligible",
        len(both),
        "shared questions",
        len(manifest["identical_programs"]),
        "identical programs",
        flush=True,
    )


def freeze_assignments(name):
    ids = json.loads((effort_pool.OUT / name / "evaluation-tasks.json").read_text())
    tasks = select_tasks(data.grouped_split(data.tasks(name))[1], ids)
    source = json.loads((OUT / name / "sources.json").read_text())
    files = {x for v in source.values() for x in v["files"]}
    top, a, _ = practice_memory.sheets(name, tasks, "card", False, bank_root=OUT)
    placebo, b, _ = practice_memory.sheets(
        name, tasks, "shuffled-card", False, bank_root=OUT
    )
    if Counter(top.values()) != Counter(placebo.values()):
        raise ValueError("Study-note permutation changed the text multiset")
    freeze(
        OUT / name / "application-assignments.json",
        {
            t.id: {
                "card": a[t.id],
                "shuffled-card": b[t.id],
                "near": any(d["path"] in files for d in t.defs),
            }
            for t in tasks
        },
    )


async def main(manifest_only):
    decision = json.loads(
        (practice_memory.OUT / "analysis" / "challenge-decision.json").read_text()
    )
    if decision["advance"] != "card":
        raise ValueError("Initial independent-study trigger did not pass")
    for n in agreement.REPOS:
        cfg, *_ = setup(n)
        freeze(OUT / n / "candidate-config.json", cfg)
        print(
            n,
            len(cfg["tasks"]),
            "eligible second histories",
            len(cfg["skipped"]),
            "early stops",
            flush=True,
        )
    if manifest_only:
        return
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)

    async def one(n):
        await effort_pool.collect(
            n,
            sampler,
            directory=OUT,
            build=setup,
            budgets=(5,),
            manifest="candidate-config.json",
        )
        finish(n)
        await practice_memory.author(n, sampler, bank_root=OUT)

    try:
        done = await asyncio.gather(
            *(one(n) for n in agreement.REPOS), return_exceptions=True
        )
        for result in done:
            if isinstance(result, BaseException):
                raise result
    finally:
        mutation.Copies.remove_all()
    ready = all(
        json.loads((OUT / n / "author-inventory.json").read_text())["advance"]
        for n in agreement.REPOS
    )
    if ready:
        for n in agreement.REPOS:
            freeze_assignments(n)
    freeze(OUT / "analysis" / "supply.json", {"advance": ready})
    print("Replicated notes ready", ready, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(p.parse_args().manifest_only))
