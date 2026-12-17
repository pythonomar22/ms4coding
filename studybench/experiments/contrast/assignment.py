"""Score both assignments of two distinct observed returns, reversing the inputs to remove order preference."""
import argparse
import asyncio
import csv
import json
import math
from itertools import product

import numpy as np

from ...config import MODEL, ROOT
from ...practice.contracts import canon
from ...train import render
from ..publication.tables import interval
from .adapt import checkpoint
from .exercise import get, same
from .freeze import freeze
from .predict import messages, question
from .retention import MODELS, cases
from .source import ADAPTERS, DOC, OUT, append, order, rows
from .statistics import file_weights

GRID = tuple(product((0, 1), repeat=2))
FIELDS = ("id", "repo", "file", "split", "arm", "reverse", "exchange", "input", "length", "logp")


def permutations(name, row, pair):
    sides = row["reserved"][pair]
    values = get(row, sides)
    if same(values):
        raise ValueError("Equal returns cannot be assigned")
    for reverse, exchange in GRID:
        indices = list(reversed(sides)) if reverse else sides
        trial = {**row, "reserved": [indices]}
        text = question(name, trial, "none", 0)
        tokens, _ = render.conversation(messages("main", text))
        tokens.extend((render.TOKENIZER.encode_special("message_model"), render.ANSWER))
        output = values[::-1] if reverse != exchange else values
        target = render.TOKENIZER.encode_ordinary(canon(output))
        yield reverse, exchange, tokens, target


def design(name):
    for (key, pair, repeat), row, _ in cases(name, "parent", visible=True):
        if repeat or same(get(row, row["reserved"][pair])):
            continue
        for i, j, prefix, target in permutations(name, row, pair):
            for a in MODELS:
                meta = dict(id=key, repo=name, file=row["path"], split=row["partition"], arm=a,
                            reverse=i, exchange=j, prefix=order(canon(prefix)), target=order(canon(target)),
                            input=len(prefix), length=len(target), model=checkpoint(name, a)["sampler"])
                yield (key, a, i, j), meta, prefix, target


def journal(name):
    return OUT / name / "assignment.jsonl"


def checked(name):
    saved = list(rows(journal(name)))
    by_key = {(r["id"], r["arm"], r["reverse"], r["exchange"]): r for r in saved}
    if len(by_key) != len(saved):
        raise ValueError("Duplicated model request")
    for key, meta, prefix, target in design(name):
        record = by_key.pop(key, None)
        if record and (any(record[k] != v for k, v in meta.items()) or not math.isfinite(record["logp"])):
            raise ValueError("Mismatched assignment record")
        yield meta, prefix, target, record
    if by_key:
        raise ValueError("Unmatched assignment scores")


async def score(args):
    import tinker
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    missing = [(m, p, t) for m, p, t, r in checked(args.name) if not r][:args.take]
    print(len(missing), "free likelihoods", flush=True)
    if not missing:
        return
    service = tinker.ServiceClient()
    samplers = {m: await service.create_sampling_client(base_model=MODEL, model_path=m)
                for m in sorted({entry[0]["model"] for entry in missing})}
    gate = asyncio.Semaphore(args.concurrency)

    async def one(meta, prefix, target):
        async with gate:
            lp = await samplers[meta["model"]].compute_logprobs(
                tinker.types.ModelInput.from_ints(prefix + target), prompt_logprobs_last_n=len(target))
        values = lp[-len(target):]
        if len(values) != len(target) or not all(x is not None and math.isfinite(x) and x <= 0 for x in values):
            raise ValueError("Missing or invalid target log probabilities")
        append(journal(args.name), dict(**meta, logp=math.fsum(values)))

    await asyncio.gather(*(one(*job) for job in missing))


def measure():
    data = []
    for n in ADAPTERS:
        for meta, _, _, r in checked(n):
            if not r:
                raise ValueError("Missing scores")
            data.append({k: r[k] for k in FIELDS})
    with (DOC / "assignment.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def margin(d):
    return math.fsum(d[i, 0] - d[i, 1] for i in (0, 1)) / 2


def analyze(records, split):
    cells = {}
    for r in records:
        if r["split"] != split:
            continue
        q = split, r["repo"], r["file"], r["id"]
        d = cells.setdefault((q, r["arm"]), {})
        key = int(r["reverse"]), int(r["exchange"])
        if key in d:
            raise ValueError("Duplicate score")
        d[key] = float(r["logp"])
    keys = tuple(sorted({k[0] for k in cells}))
    if set(cells) != set(product(keys, MODELS)) or any(set(d) != set(GRID) for d in cells.values()):
        raise ValueError("Incomplete assignment")
    if len(keys) != {"study": 109, "diagnostic": 62}[split]:
        raise ValueError("Incorrect decision count")
    w = file_weights(keys)
    result = {}
    for field in ("accuracy", "margin"):
        estimates = {}
        for a in MODELS:
            v = np.array([margin(cells[q, a]) for q in keys])
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite margin")
            estimates[a] = w @ (50 * (1 + np.sign(v)) if field == "accuracy" else v)
        for a, b in (("selected", "parent"), ("ordinary", "parent"), ("selected", "ordinary")):
            estimates[f"{a} vs {b}"] = estimates[a] - estimates[b]
        result[field] = {a: interval(v) for a, v in estimates.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("score", "measure", "report"))
    p.add_argument("--name", choices=ADAPTERS)
    p.add_argument("--take", type=int)
    p.add_argument("--concurrency", type=int, default=16, choices=range(1, 65))
    a = p.parse_args()
    if a.action == "report":
        with (DOC / "assignment.csv").open() as f:
            data = list(csv.DictReader(f))
        out = {s: analyze(data, s) for s in ("study", "diagnostic")}
        (DOC / "assignment.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        print({k: v["accuracy"]["selected vs parent"] for k, v in out.items()})
    elif a.action == "measure":
        freeze()
        measure()
    else:
        if not a.name:
            p.error("Specify a repository")
        freeze()
        asyncio.run(score(a))
