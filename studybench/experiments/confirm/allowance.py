"""Post hoc 20k comparison. Reuse all five-call histories in the matched arms and resample the final turn."""
import argparse
import asyncio
import csv
import json
from collections import defaultdict
from statistics import fmean

from ...config import MODEL
from ...llm import LLM, Throttle
from ...run import write_json
from ...train import render
from .audit import grade_path, mark, result, trials
from .evaluate import text_start
from .freeze import DOC, WORK, digest, freeze
from .panel import verify
from .statistics import MATCHED, PAIRS, compare

LIMIT = 20000
ARMS = tuple(a for pair in MATCHED for a in pair)
NOTICE = ("No further tools are available. You have {n} generation tokens left for this final response, "
          "including reasoning. Be concise and leave enough room to finish the requested answer.")


def prepare(t, visible=False):
    if t["calls"][-1].get("elided_tool_outputs") or t["model"].split(";")[0] != MODEL:
        raise ValueError("Require the unelided, free five-call trial")
    history = t["messages"][:-1]
    previous = sum(c["prompt_tokens"] + 6 * c["completion_tokens"] for c in t["calls"][:-1])
    if not history or history[-1]["role"] not in ("tool", "user"):
        raise ValueError("Invalid prefix")
    prefix = history[-1]["content"] + "\n\n" if history[-1]["role"] == "user" else ""
    head = history[:-1] if prefix else history
    cap = LIMIT
    for _ in range(4):
        messages = [*head, {"role": "user", "content": prefix + NOTICE.format(n=cap)}]
        n = len(render.conversation(messages)[0]) + (2 if visible else 0)
        room = (6 * LIMIT - previous - n) // 6
        if room <= 0:
            break
        if cap == room:
            return messages, dict(prefix=digest(json.dumps(history)), previous=previous, model=t["model"],
                                  prompt=n, cap=cap, allowance=LIMIT, exam=t["exam"])
        cap = room
    raise ValueError("Cannot establish an exact remaining budget")


def validate(row, spec):
    c = row["call"]
    if (any(row[k] != v for k, v in spec.items()) or c["prompt_tokens"] != spec["prompt"]
            or not 0 <= c["completion_tokens"] <= spec["cap"]):
        raise ValueError("Mismatched budget or prefix")


def records(pilot, label):
    split = "pilot" if pilot else "confirm"
    for arm in ARMS:
        for path, t, q in trials(split, arm, "k5", limit=1 if pilot else 50, repeats=1 if pilot else 3):
            dest = WORK / label / split / arm / "trials" / path.relative_to(path.parents[3])
            yield dest, arm, t, q


async def sample(clients, dest, messages, spec, visible):
    llm = clients[spec["model"]]
    async with llm.throttle:
        if visible:
            msg, call, _ = await text_start(llm, messages, spec["cap"])
        else:
            msg, call = await llm.chat(messages, max_tokens=spec["cap"])
    row = {**spec, "answer": msg["content"] or "", "call": call}
    validate(row, spec)
    write_json(dest, row, exclusive=True)


def export(measured, label):
    cells = defaultdict(lambda: defaultdict(dict))
    for r in measured:
        key = "confirm", r["repo"], r["topic"], r["question"]
        cells[r["arm"]][key][r["trial"]] = r
    keys = tuple(sorted(cells["book"]))
    if len(keys) != 100 or set(cells) != set(ARMS) or any(
            set(c) != set(keys) or any(set(rs) != {0, 1, 2} for rs in c.values()) for c in cells.values()):
        raise ValueError("Unpaired data")
    summary = {"limit": LIMIT, "instruction": NOTICE,
               "contrasts": {f"{a} vs {b}": compare(cells[a], cells[b], keys)
                             for a, b in PAIRS if a in cells and b in cells}}
    for a, c in cells.items():
        summary[a] = {k: fmean(r[k] for r in measured if r["arm"] == a)
                      for k in ("score", "cost", "empty", "capped", "prior", "cap")}
    (DOC / f"{label}.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (DOC / f"{label}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(measured[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(measured)
    print(summary)


async def main(args):
    freeze()
    verify()
    throttle = Throttle(args.concurrency, floor=1)
    clients, jobs, pending, measured = {}, [], [], []
    label = "allowance-visible" if args.visible else "allowance"
    for dest, arm, t, q in records(args.pilot, label):
        if args.available and args.task == "grade" and not dest.is_file():
            continue
        messages, spec = prepare(t, args.visible)
        if args.task == "sample" and not dest.is_file():
            name = spec["model"]
            if name not in clients:
                clients[name] = LLM(name, throttle)
            jobs.append(sample(clients, dest, messages, spec, args.visible))
            continue
        row = json.loads(dest.read_text())
        validate(row, spec)
        if args.task == "sample":
            continue
        if args.task == "grade" and not grade_path(dest).exists():
            pending.append((dest, t["codebase"], row["answer"], q))
            continue
        grade = result(dest, row, q)
        call = row["call"]
        prior = (row["previous"] + call["prompt_tokens"]) / 6
        measured.append(dict(repo=t["codebase"], question=q["id"], topic=q["topic"], arm=arm,
                             trial=t["rollout"], prior=prior, cost=prior + call["completion_tokens"],
                             cap=row["cap"], score=grade["score"], empty=int(not row["answer"].strip()),
                             capped=int(call["finish_reason"] == "length")))
    if args.task == "sample":
        print(len(jobs), "new free final turns", flush=True)
        try:
            for i, done in enumerate(asyncio.as_completed(jobs), 1):
                await done
                if i % 50 == 0 or i == len(jobs):
                    print(i, "/", len(jobs), "sampled", flush=True)
        finally:
            for llm in clients.values():
                await llm.client.close()
    elif args.task == "grade":
        await mark(pending, args.concurrency)
    elif not args.pilot:
        export(measured, label)
    else:
        print("Calibrated", [(r["arm"], round(r["cost"]), r["capped"], r["empty"]) for r in measured])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("sample", "grade", "report"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--visible", action="store_true", help="Start the final turn in the visible answer channel")
    p.add_argument("--available", action="store_true", help="Grade completed trials during sampling")
    p.add_argument("--concurrency", type=int, default=24)
    asyncio.run(main(p.parse_args()))
