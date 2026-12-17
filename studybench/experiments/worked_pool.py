"""Collect the shared, training-only candidate pool for the verified worked-example study."""

import argparse
import asyncio
import fcntl
import json
import random

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import mutation
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement
from ..train import data, dependence, episode, grade
from .agreement import BUDGET, CAP, REPOS, WINDOW, append, load_trace, save_trace, seed, trace_path
from ..train.validate import multi_file, resume_rows

POOL = ROOT / "runs/train/worked-pool-v1"
DRAWS = 4


def task_manifest(name, pool):
    prior = json.loads((agreement.OUT / name / "config.json").read_text())
    selected = dict.fromkeys(prior["tasks"], agreement.OUT.name)
    seen = {t.defs[0]["id"] for t in pool if t.id in selected}
    candidates = sorted(
        (
            t
            for t in pool
            if t.id not in selected and any(tag in t.defs[0]["path"] for tag in agreement.FEATURES[name])
        ),
        key=lambda t: seed("worked-pool-v1", name, t.id),
    )
    for multi, target in ((True, 26), (False, 40)):
        for task in candidates:
            if len(selected) >= target:
                break
            if multi_file(task.defs) == multi and task.defs[0]["id"] not in seen:
                selected[task.id] = POOL.name
                seen.add(task.defs[0]["id"])
    if len(selected) != 40:
        raise ValueError("Insufficient training questions")
    return {
        **{k: prior[k] for k in ("model", "window", "cap", "budget", "render", "pool_sha256")},
        "draws": DRAWS,
        "tasks": selected,
    }


def source_dir(name, source):
    return (agreement.OUT if source == agreement.OUT.name else POOL) / name


async def collect(name, sampler, workers):
    root = POOL / name
    (root / "traces").mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool = data.grouped_split(data.tasks(name))[0]
        cfg = task_manifest(name, pool)
        config = root / "config.json"
        if config.exists() and json.loads(config.read_text()) != cfg:
            raise ValueError("Candidate manifest changed")
        write_json(config, cfg)
        source = CORPORA[name].out("contracts", "prompts.jsonl")
        if dependence.digest(source.read_text()) != cfg["pool_sha256"]:
            raise ValueError("Practice pool changed")
        tasks = {t.id: t for t in pool if t.id in cfg["tasks"]}
        refs = {r["id"]: r["reference"] for r in map(json.loads, source.read_text().splitlines())}
        prior = agreement.OUT / name
        archived = {
            (r["task"], r["sample"]): r
            for r in map(json.loads, (prior / "episodes.jsonl").read_text().splitlines())
        }
        witnesses = {r["task"]: r for r in map(json.loads, (prior / "witnesses.jsonl").read_text().splitlines())}
        wpath = root / "witnesses.jsonl"
        witnesses.update({r["task"]: r for r in resume_rows(wpath)})
        dest = root / "rollouts.jsonl"
        old = resume_rows(dest)
        done = {(r["task"], r["sample"]) for r in old}
        jobs = [(t, i) for t in tasks.values() for i in range(DRAWS)]
        if len(old) != len(done) or done - {(t.id, i) for t, i in jobs}:
            raise ValueError("Invalid partial grid")
        local, remote = asyncio.Semaphore(3), asyncio.Semaphore(workers or len(jobs))

        async def witness(t):
            if t.id not in witnesses:
                async with local:
                    w = {"task": t.id, **await dependence.calibrate(t, refs[t.id])}
                    append(wpath, w)
                    witnesses[t.id] = w
            return witnesses[t.id]

        pending = {t.id: asyncio.create_task(witness(t)) for t in tasks.values()}

        async def one(t, i):
            if (t.id, i) in done:
                return
            source_label = cfg["tasks"][t.id]
            path = trace_path(source_dir(name, source_label), t, i)
            if source_label == agreement.OUT.name:
                row = archived[t.id, i]
                ep = load_trace(path)
                if row["answer"] != ep.answer:
                    raise ValueError("Archived answer differs from trace")
                g = {k: row[k] for k in ("passed", "ran", "has_program")}
                audit = row["audit"]
            else:
                async with remote:
                    if path.exists():
                        ep = load_trace(path)
                    else:
                        ep = await episode.play(
                            sampler, name, t.question, BUDGET, CAP, WINDOW, seed=seed("draw-v1", name, t.id, i)
                        )
                        if ep.failed or not ep.calls:
                            raise RuntimeError(f"Incomplete candidate: {ep.failed}")
                        save_trace(path, ep)
                w = await pending[t.id]
                async with local:
                    g = await grade.score(name, ep.answer, t.hidden, t.expected)
                    audit = await dependence.audit(t, {**g, "answer": ep.answer}, w)
            row = {
                "task": t.id,
                "sample": i,
                "seed": seed("draw-v1", name, t.id, i),
                "source": source_label,
                "answer_hash": dependence.digest(ep.answer),
                "empty": not ep.answer.strip(),
                "truncated": ep.truncated,
                "input_tokens": ep.input_tokens,
                "output_tokens": ep.output_tokens,
                "cost": ep.cost,
                **g,
                "audit": audit,
            }
            append(dest, row)
            done.add((t.id, i))
            if len(done) % 10 == 0:
                print(f"{name}: {len(done)}/{len(jobs)} candidates", flush=True)

        random.Random(8197).shuffle(jobs)
        results = await asyncio.gather(*(one(t, i) for t, i in jobs), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        if len(done) != len(jobs):
            raise ValueError("Incomplete grid")


async def main(workers=None):
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    try:
        results = await asyncio.gather(*(collect(n, sampler, workers) for n in REPOS), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
    finally:
        mutation.Copies.remove_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, help="Optional maximum concurrent sampling episodes per repository")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    asyncio.run(main(args.workers))
