"""Cross frozen readers with the same saved five-call histories after stripping assistant prose."""
import argparse
import asyncio
import csv
import json
from collections import Counter, defaultdict
from statistics import fmean

import numpy as np

from ...llm import LLM, Throttle
from ...run import write_json
from ...train.render import conversation
from ..publication.tables import interval, weights
from . import audit, panel
from .evaluate import model_for
from .freeze import DOC, WORK, digest, freeze, protect, sha

MODELS = ("base", "long")
ARMS = tuple((a, b) for a in MODELS for b in MODELS)


def strip(messages):
    """Only requests and the associated tool responses may reveal what the search agent did."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            if not m.get("tool_calls"):
                raise ValueError("Unexpected non-tool assistant turn")
            out.append(dict(role="assistant", content="", tool_calls=m["tool_calls"]))
        else:
            out.append(m)
    return out


def histories(limit):
    for search in MODELS:
        for path, t, q in audit.trials("confirm", search, "k5", limit=limit, repeats=1 if limit < 50 else 3):
            if t["calls"][-1].get("elided_tool_outputs"):
                raise ValueError("Elided history")
            name = t["codebase"]
            prior = t["messages"][:-1]
            if len(conversation(prior)[0]) != t["calls"][-1]["prompt_tokens"]:
                raise ValueError("Prior prompt accounting")
            history = strip(prior)
            n = len(conversation(history)[0])
            meta = dict(history=digest(json.dumps(history)), origin=sha(path), exam="confirm", prompt=n,
                        previous=sum(c["prompt_tokens"] + 6*c["completion_tokens"] for c in t["calls"][:-1]))
            for reader in MODELS:
                dest = WORK / "reading" / f"{search}-{reader}" / "trials" / name / "nostudy" / "k5" / path.name
                yield dest, search, reader, t, q, history, dict(**meta, model=model_for(name, reader, "k5"))


def verify(r, meta):
    if any(r[k] != v for k, v in meta.items()) or r["call"]["prompt_tokens"] != meta["prompt"]:
        raise ValueError("Unexpected model or input to reader")


async def complete(client, dest, history, meta):
    async with client.throttle:
        msg, call = await client.chat(history)
    r = {**meta, "answer": msg["content"] or "", "call": call}
    verify(r, meta)
    write_json(dest, r, exclusive=True)


async def run(args):
    freeze()
    panel.verify()
    throttle = Throttle(args.concurrency, floor=1)
    clients, jobs, pending, measured, ids = {}, [], [], [], {}
    for dest, search, reader, t, q, history, meta in histories(args.limit):
        ids[str(dest.relative_to(WORK))] = meta
        if args.task == "lock":
            continue
        if args.task == "sample" and not dest.exists():
            model = meta["model"]
            if model not in clients:
                clients[model] = LLM(model, throttle)
            jobs.append(complete(clients[model], dest, history, meta))
            continue
        if args.task == "grade" and args.available and not dest.is_file():
            continue
        r = json.loads(dest.read_text())
        verify(r, meta)
        if args.task in ("sample", "audit"):
            continue
        if args.task == "grade" and not audit.grade_path(dest).is_file():
            pending.append((dest, t["codebase"], r["answer"], q))
            continue
        g = audit.result(dest, r, q)
        c = r["call"]
        measured.append(dict(repo=t["codebase"], topic=q["topic"], question=q["id"], trial=t["rollout"],
                             search=search, reader=reader, history=meta["history"], score=g["score"],
                             cost=(r["previous"]+r["prompt"])/6 + c["completion_tokens"], prompt=r["prompt"],
                             output=c["completion_tokens"], empty=int(not r["answer"].strip()),
                             capped=int(c["finish_reason"] == "length")))
    if args.limit == 50:
        protect(DOC / "reading-inputs.json", dict(plan=sha(DOC / "reading-plan.md"), count=len(ids),
                                                  sha256=digest(json.dumps(ids, sort_keys=True))))
    print(len(ids), "checked histories and readers", flush=True)
    if args.task == "sample":
        print(len(jobs), "new free final turns", flush=True)
        try:
            for i, job in enumerate(asyncio.as_completed(jobs), 1):
                await job
                if i % 100 == 0 or i == len(jobs):
                    print(i, "completed", flush=True)
        finally:
            for llm in clients.values():
                await llm.client.close()
    if args.task == "grade":
        await audit.mark(pending, args.concurrency)
    if args.task == "measure":
        if len(measured) != 1200:
            raise ValueError("Incomplete readings")
        with (DOC / "reading.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(measured[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(measured)


def contrasts(d):
    # First index denotes the recorded search, second the reader.
    bb, bl, lb, ll = (d[a] for a in ARMS)
    s, r = (lb - bb + ll - bl) / 2, (bl - bb + ll - lb) / 2
    return {"search": s, "reader": r, "search minus reader": s-r, "diagonal": ll-bb,
            "search with base reader": lb-bb, "search with trained reader": ll-bl,
            "reader with base search": bl-bb, "reader with trained search": ll-lb,
            "interaction": ll-lb-bl+bb}


def report():
    data = defaultdict(lambda: defaultdict(dict))
    with (DOC / "reading.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["repo"], row["question"], int(row["trial"])
            arm = row["search"], row["reader"]
            if arm in data[key]:
                raise ValueError("Duplicate reader")
            data[key][arm] = row
    if len(data) != 300 or any(set(d) != set(ARMS) for d in data.values()):
        raise ValueError("Unbalanced history grid")
    for trial in data.values():
        for search in MODELS:
            if len({(trial[search, a]["history"], trial[search, a]["prompt"]) for a in MODELS}) != 1:
                raise ValueError("Different histories")
    original = defaultdict(dict)
    with (DOC / "measurements.csv").open() as f:
        for row in csv.DictReader(f):
            if row["budget"] == "k5" and row["arm"] in MODELS:
                original[row["repo"], row["question"]].setdefault(row["arm"], []).append(float(row["score"]))
    keys = tuple(sorted(("confirm", n, data[n, i, 0]["base", "base"]["topic"], i) for n, i in original))
    if Counter(q[1] for q in keys) != {"commerce": 50, "openbot": 50}:
        raise ValueError("Incomplete questions")
    results = {}
    for label in ("pooled", "topics", *sorted({q[1] for q in keys})):
        group = tuple(q for q in keys if label in ("pooled", "topics", q[1]))
        w = weights(group, label == "topics")
        def array(arm, field):
            return w @ np.array([fmean(float(data[n, i, j][arm][field]) for j in range(3)) for _, n, _, i in group])
        score = {arm: array(arm, "score") for arm in ARMS}
        stats = {k: interval(v) for k, v in contrasts(score).items()}
        for a in MODELS:
            previous = w @ np.array([fmean(original[n, i][a]) for _, n, _, i in group])
            stats[f"{a} vs original"] = interval(score[a, a] - previous)
        stats["cells"] = {"/".join(arm): {f: interval(array(arm, f)) for f in ("score","cost","empty","capped")}
                          for arm in ARMS}
        results[label] = stats
    (DOC / "reading.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    print(results["pooled"]["search"], results["pooled"]["reader"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("lock", "sample", "audit", "grade", "measure", "report"))
    p.add_argument("--limit", type=int, choices=(1, 4, 50), default=50)
    p.add_argument("--concurrency", type=int, choices=range(1, 129), default=32)
    p.add_argument("--available", action="store_true")
    args = p.parse_args()
    if args.task == "report":
        report()
    else:
        asyncio.run(run(args))
