"""Training-only diagnostic of the source-aware teacher on the base policy's own k5 trajectories."""

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json
import math
import random
from dataclasses import asdict

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from ..practice import mutation
from ..practice.corpus import CORPORA
from ..run import write_json
from ..train import data, dependence, episode, evidence, grade, render
from ..train.opsd import PRIVILEGED
from ..train.validate import BASE, multi_file, resume_rows

OUT = BASE / "teacher-agreement-v1"
REPOS = ("commerce", "openbot")
WINDOW, CAP, BUDGET = 65536, 40000, 5
# Everyday application features. Choose by path, before running or inspecting outcomes.
FEATURES = {
    "commerce": ("examples/", "/enrichment.py", "/presentation.py", "/serialization.py", "/memory.py"),
    "openbot": (
        "attachments",
        "attachment-",
        "/routines/",
        "/builtin-routines.ts",
        "/dictation/",
        "/message-text.ts",
        "/catalogue.ts",
        "/channels/summary.ts",
        "/routing/classify.ts",
        "/components/",
        "/people/",
        "/voice/",
        "/model-providers.ts",
        "/channels/text.ts",
    ),
}


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "big") % (2**30)


def manifest(name, pool):
    folder = ROOT / "runs/train/turn-all-s0" / name
    old = {
        r["task"]
        for r in map(json.loads, (folder / "rollouts.jsonl").read_text().splitlines())
        if r["label"] == "train"
    }
    selected = {}
    for multi in (False, True):
        candidates = sorted(
            (
                t
                for t in pool
                if t.id not in old
                and multi_file(t.defs) == multi
                and any(tag in t.defs[0]["path"] for tag in FEATURES[name])
            ),
            key=lambda t: seed("agreement-v1", name, t.id),
        )
        # One task per primary definition within each stratum.
        unique = {}
        for t in candidates:
            unique.setdefault(t.defs[0]["id"], t)
        if len(unique) < 6:
            raise ValueError(f"Too few tasks in {name}, multi={multi}")
        for i, task in enumerate(list(unique.values())[:6]):
            selected[task.id] = {"samples": 8 if i < 2 else 4, "multi": multi}
    source = CORPORA[name].out("contracts", "prompts.jsonl")
    return {
        "model": MODEL,
        "window": WINDOW,
        "cap": CAP,
        "budget": BUDGET,
        "render": "server",
        "pool_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "tasks": selected,
    }


def trace_path(out, task, sample):
    return out / "traces" / f"{hashlib.sha256(task.id.encode()).hexdigest()}-{sample}.json.gz"


def save_trace(path, ep):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", compresslevel=1) as f:
        json.dump(asdict(ep), f, separators=(",", ":"))
    temp.replace(path)


def load_trace(path):
    with gzip.open(path, "rt") as f:
        obj = json.load(f)
    obj["calls"] = [episode.Call(**c) for c in obj["calls"]]
    return episode.Episode(**obj)


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def segment(ref, priv):
    diffs = [b - a for a, b in zip(ref, priv, strict=True)]
    return {"n": len(ref), "d": math.fsum(diffs)}


async def score_teacher(sampler, task, ep, replay, gate):
    extra = PRIVILEGED + task.context
    kept = []
    prompts = episode.teacher_prompts(ep, task.codebase, task.question, BUDGET, extra, WINDOW, kept)

    async def score(prompt, tokens):
        if not tokens:
            return []
        async with gate:
            res = await sampler.compute_logprobs(
                types.ModelInput.from_ints(prompt + tokens), prompt_logprobs_last_n=len(tokens)
            )
        vals = list(map(float, res[-len(tokens) :]))
        if len(vals) != len(tokens) or not all(map(math.isfinite, vals)):
            raise ValueError("Incomplete log probability replay")
        return vals

    groups = {"search": [], "thinking": [], "answer": []}
    gaps = []

    async def score_call(c, prompt):
        if replay:
            return await asyncio.gather(score(prompt, c.tokens), score(c.prompt, c.tokens))
        return await score(prompt, c.tokens), None

    scored = await asyncio.gather(*(score_call(c, p) for c, p in zip(ep.calls, prompts, strict=True)))
    for i, (c, (priv, reference)) in enumerate(zip(ep.calls, scored, strict=True)):
        if reference is not None:
            gaps.extend(abs(x - y) for x, y in zip(reference, c.logprobs, strict=True))
        if i < len(ep.calls) - 1:
            groups["search"].append(segment(c.logprobs, priv))
        else:
            split = render.split_point(c.tokens)
            groups["thinking"].append(segment(c.logprobs[:split], priv[:split]))
            groups["answer"].append(segment(c.logprobs[split:], priv[split:]))
    scores = {k: {"n": sum(s["n"] for s in v), "d": math.fsum(s["d"] for s in v)} for k, v in groups.items()}
    scores["total"] = {"n": sum(s["n"] for s in scores.values()), "d": math.fsum(s["d"] for s in scores.values())}
    if scores["total"]["n"] != ep.output_tokens:
        raise ValueError("Segment accounting mismatch")
    return {
        "scores": scores,
        "teacher_input_tokens": sum(map(len, prompts)),
        "shortened": sum(k < len(extra) for k in kept),
        "replay_n": len(gaps),
        "replay_abs_mean": math.fsum(gaps) / len(gaps) if gaps else None,
        "replay_abs_max": max(gaps, default=None),
    }


async def run(name, sampler, workers):
    out = OUT / name
    (out / "traces").mkdir(parents=True, exist_ok=True)
    pool = data.grouped_split(data.tasks(name))[0]
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfgpath = out / "config.json"
        cfg = json.loads(cfgpath.read_text()) if cfgpath.exists() else manifest(name, pool)
        source = CORPORA[name].out("contracts", "prompts.jsonl")
        if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["pool_sha256"] or cfg["model"] != MODEL:
            raise ValueError("Practice pool or reference changed")
        tasks = {t.id: t for t in pool if t.id in cfg["tasks"]}
        if tasks.keys() != cfg["tasks"].keys():
            raise ValueError("Tasks no longer in grouped training split")
        if not cfgpath.exists():
            write_json(cfgpath, cfg)
        refs = {r["id"]: r["reference"] for r in map(json.loads, source.read_text().splitlines())}
        wpath, dest = out / "witnesses.jsonl", out / "episodes.jsonl"
        witnesses = {r["task"]: r for r in resume_rows(wpath)}
        old = resume_rows(dest)
        done = {(r["task"], r["sample"]) for r in old}
        jobs = [(t, s) for t in tasks.values() for s in range(cfg["tasks"][t.id]["samples"])]
        random.Random(391).shuffle(jobs)
        if len(done) != len(old) or done - {(t.id, s) for t, s in jobs}:
            raise ValueError("Invalid partial grid")
        local, gen = asyncio.Semaphore(2), asyncio.Semaphore(workers or len(jobs))
        teacher = asyncio.Semaphore(workers or len(jobs) * (BUDGET + 1) * 2)

        async def witness(t):
            if t.id not in witnesses:
                async with local:
                    w = {"task": t.id, **await dependence.calibrate(t, refs[t.id])}
                    append(wpath, w)
                    witnesses[t.id] = w
            return witnesses[t.id]

        pending = {t.id: asyncio.create_task(witness(t)) for t in tasks.values()}
        checked = next(iter(cfg["tasks"]))

        async def one(task, s):
            if (task.id, s) in done:
                return
            path = trace_path(out, task, s)
            sampling_seed = seed("draw-v1", name, task.id, s)
            async with gen:
                if path.exists():
                    ep = load_trace(path)
                else:
                    ep = await episode.play(sampler, name, task.question, BUDGET, CAP, WINDOW, seed=sampling_seed)
                    if ep.failed or not ep.calls:
                        raise RuntimeError(f"Incomplete episode: {ep.failed}")
                    save_trace(path, ep)
                scored = await score_teacher(sampler, task, ep, task.id == checked and s == 0, teacher)
            w = await pending[task.id]
            async with local:
                g = await grade.score(name, ep.answer, task.hidden, task.expected)
                audit = await dependence.audit(task, {"answer": ep.answer, **g}, w)
            row = {
                "task": task.id,
                "sample": s,
                "seed": sampling_seed,
                **scored,
                **g,
                "audit": audit,
                "calibrated": w["status"] == "calibrated",
                "answer": ep.answer,
                "empty": not ep.answer.strip(),
                "truncated": ep.truncated,
                "calls": len(ep.calls),
                "tool_calls": ep.tool_calls,
                "seen": evidence.seen(task.defs, ep.messages),
                "cost": ep.cost,
                "input_tokens": ep.input_tokens,
                "seconds": ep.seconds,
            }
            append(dest, row)
            done.add((task.id, s))
            print(f"{name} {len(done)}/{len(jobs)} scored", flush=True)

        results = await asyncio.gather(*(one(t, s) for t, s in jobs), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result


async def main(workers):
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    try:
        result = await asyncio.gather(*(run(name, sampler, workers) for name in REPOS), return_exceptions=True)
        for r in result:
            if isinstance(r, BaseException):
                raise r
    finally:
        mutation.Copies.remove_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int, help="Optional cap on concurrent episodes and scoring calls per repository"
    )
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    asyncio.run(main(args.workers))
