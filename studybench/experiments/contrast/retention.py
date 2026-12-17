"""Ask the parent and both continuations about reserved inputs with no demonstrations."""
import argparse
import asyncio
import csv
import json
from collections import defaultdict
from statistics import fmean

import numpy as np

from ...config import MODEL
from ...llm import LLM, Throttle
from ...practice.contracts import canon
from ..confirm.evaluate import text_start
from ..publication.tables import interval
from .adapt import checkpoint
from .exercise import get, same
from .freeze import freeze
from .lessons import ARMS
from .material import match
from .measure import verified
from .predict import REPEATS, messages, prompt_key, question, read_answer
from .source import ADAPTERS, DOC, OUT, append, order, rows
from .statistics import file_weights
from .validate import checked, identity

MODELS = ("parent", *ARMS)
FIELDS = ("both", "relation", "format_error", "empty", "capped")


def ending(t):
    return dict(empty=int(not t["answer"].strip()), capped=int(t["finish_reason"] == "length"))


def cases(name, arm, visible=False):
    ids = {s["selected"][0].row["id"] for s in match(name)}
    if arm != "parent" or visible:
        ids.update(r["id"] for r in verified(name, "main", "pretest")
                   if r["split"] == "diagnostic" and r["mistake"])
    for row in checked(name, "main"):
        if row["id"] in ids:
            for i in range(2):
                prompt = question(name, row, "none", i)
                for j in range(REPEATS):
                    yield (row["id"], i, j), row, prompt


def verified_cases(name, arm, complete, visible=False, *, include_saved=False):
    model = MODEL + ";" + checkpoint(name, arm)["sampler"]
    path = OUT / name / (f"visible-{arm}.jsonl" if visible else f"retention-{arm}.jsonl")
    data = list(rows(path))
    left = {(r["id"], r["pair"], r["repeat"]): r for r in data}
    if len(data) != len(left):
        raise ValueError("Duplicate retention sample")
    for key, row, prompt in cases(name, arm, visible):
        trial = left.pop(key, None)
        meta = dict(id=key[0], pair=key[1], repeat=key[2], model=model, decision=identity(row),
                    prompt=prompt_key("main", prompt))
        if visible:
            meta["visible"] = True
        if trial is None and not complete:
            yield path, meta, prompt
        elif not trial or any(trial[k] != v for k, v in meta.items()):
            raise ValueError("Missing or inconsistent retention sample")
        elif visible and (trial["prompt_tokens"] + 6 * trial["completion_tokens"] > 18000
                          or trial["limit"] != 3000 - (trial["prompt_tokens"] + 5) // 6):
            raise ValueError("Visible answer outside cost ceiling")
        elif complete:
            y = get(row, row["reserved"][key[1]])
            guess = read_answer(trial["answer"], False)
            yield dict(repo=name, file=row["path"], id=key[0], split=row["partition"], arm=arm, pair=key[1],
                       repeat=key[2], changed=int(not same(y)), both=int(canon(y) == canon(guess)),
                       relation=int(guess is not None and same(guess) == same(y)), format_error=int(guess is None),
                       prompt=trial["prompt_tokens"], output=trial["completion_tokens"], **ending(trial))
        elif include_saved:
            # Retain the slot for a completed pilot when dividing up a fixed order.
            yield None, meta, prompt
    if left:
        raise ValueError("Unexpected predictions")


async def sample(args):
    freeze()
    throttle = Throttle(args.concurrency, floor=1)
    clients, jobs = {}, []

    async def run(file, meta, prompt):
        async with throttle:
            client, history = clients[meta["model"]], messages("main", prompt)
            if args.visible:
                msg, usage, limit = await text_start(client, history)
                usage["limit"] = limit
            else:
                msg, usage = await client.chat(history)
        append(file, dict(**meta, **usage, answer=msg["content"] or ""))

    for arm in MODELS:
        jobs.extend(verified_cases(args.name, arm, False, args.visible, include_saved=bool(args.skip)))
    jobs.sort(key=lambda j: order(canon(j[1])))
    jobs = [job for job in jobs[args.skip:args.take] if job[0]]
    for model in {job[1]["model"] for job in jobs}:
        clients[model] = LLM(model, throttle)
    print(len(jobs), "new free predictions", flush=True)
    try:
        for i, done in enumerate(asyncio.as_completed([run(*j) for j in jobs]), 1):
            await done
            if i % 100 == 0 or i == len(jobs):
                print(i, "/", len(jobs), flush=True)
    finally:
        for llm in clients.values():
            await llm.client.close()


def summary(data, split):
    cells = defaultdict(lambda: defaultdict(dict))
    for r in data:
        if r["split"] != split:
            continue
        cell = cells[split, r["repo"], r["file"], r["id"]][r["arm"]]
        key = int(r["pair"]), int(r["repeat"])
        if key in cell:
            raise ValueError("Duplicate prediction")
        cell[key] = r
    grid = {(i, j) for i in (0, 1) for j in range(REPEATS)}
    if any(set(d) != set(MODELS) or any(set(c) != grid for c in d.values()) for d in cells.values()):
        raise ValueError("Incomplete paired predictions")
    keys = tuple(sorted(cells))
    if {k[1] for k in keys} != set(ADAPTERS):
        raise ValueError("Missing repository")
    w = file_weights(keys)
    results = dict(decisions=len(keys), files=len({k[1:3] for k in keys}))
    for field in FIELDS:
        draws = {a: w @ np.array([fmean(100 * int(t[field]) for t in cells[k][a].values())
                                 for k in keys]) for a in MODELS}
        for a, b in (("selected", "parent"), ("ordinary", "parent"), ("selected", "ordinary")):
            draws[f"{a} vs {b}"] = draws[a] - draws[b]
        results[field] = {k: interval(v) for k, v in draws.items()}
    return results


def parent_diagnostics():
    for name in ADAPTERS:
        ends = {(t["id"], t["pair"], t["repeat"]): ending(t) for t in rows(OUT / name / "main-transfer.jsonl")
                if t["arm"] == "none"}
        for r in verified(name, "main", "transfer"):
            if r["arm"] == "none":
                yield {**r, "arm": "parent", **ends.pop((r["id"], r["pair"], r["repeat"]))}
        if ends:
            raise ValueError("Extra parent predictions")


def measure(stem, visible):
    data = [r for n in ADAPTERS for a in MODELS for r in verified_cases(n, a, True, visible)]
    if not visible:
        data.extend(parent_diagnostics())
    if len(data) != 171 * 2 * REPEATS * len(MODELS):
        raise ValueError("Missing retention trials")
    with (DOC / f"{stem}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("sample", "measure", "report"))
    p.add_argument("--name", choices=ADAPTERS)
    p.add_argument("--take", type=int)
    p.add_argument("--skip", type=int, default=0, help="Reserve a leading block for a running pilot")
    p.add_argument("--visible", action="store_true", help="Supplementary comparison with an immediate visible answer")
    p.add_argument("--concurrency", type=int, default=48, choices=range(1, 97))
    args = p.parse_args()
    if args.skip and (args.task != "sample" or args.take or args.skip < 0):
        p.error("Use --skip only when sampling the remainder of a batch")
    stem = "visible" if args.visible else "retention"
    if args.task == "sample":
        if not args.name:
            p.error("Specify repository")
        asyncio.run(sample(args))
    elif args.task == "measure":
        measure(stem, args.visible)
    else:
        with (DOC / f"{stem}.csv").open() as f:
            data = list(csv.DictReader(f))
        out = {s: summary(data, s) for s in ("study", "diagnostic")}
        (DOC / f"{stem}.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        print({s: r["both"]["selected vs parent"] for s, r in out.items()})
