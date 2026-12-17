"""Collect matched final reasoning traces at two study-time effort settings."""

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json

import tinker
from dotenv import load_dotenv
from tinker import types

from ..agent import _view
from ..config import MODEL, ROOT
from ..practice import mutation
from ..practice.corpus import CORPORA
from . import worked_pool
from ..train import data, dependence, episode, grade, render
from .agreement import CAP, REPOS, WINDOW, append, load_trace, seed, trace_path
from .opening_query import freeze, ledger
from ..train.validate import multi_file

OUT = ROOT / "runs/train/final-effort-pool-v1"
EFFORTS = (500, 900)
DRAWS = 3


def sources(name):
    root = worked_pool.POOL / name
    cfg = json.loads((root / "config.json").read_text())
    if cfg["model"] != MODEL or cfg["pool_sha256"] != dependence.digest(
        CORPORA[name].out("contracts", "prompts.jsonl").read_text()
    ):
        raise ValueError("Candidate source changed")
    src = data.grouped_split(data.tasks(name))[0]
    allowed = []
    for t in src:
        if t.id not in cfg["tasks"]:
            continue
        # Use ordinary product features and fixed, previously collected on-policy search histories.
        if any(
            d["path"].endswith(
                (
                    "/plugins/catalogue.ts",
                    "/computer/target.ts",
                    "/agents/endpoint.ts",
                    "/demo_common/host.py",
                    "/model-providers.ts",
                    "/components/routes.ts",
                )
            )
            or d["qual"] in ("createAttachmentRoutes", "withoutControlCharacters", "classifyTool")
            or d["qual"].endswith((".execute_analysis_query", ".query_metrics"))
            for d in t.defs
        ):
            continue
        allowed.append(t)
    allowed.sort(key=lambda t: seed("effort-cohort", name, t.id))
    chosen = {}
    for multi, limit in [(True, 16), (False, 32), (True, 32)]:
        for t in allowed:
            if len(chosen) >= limit:
                break
            if multi_file(t.defs) == multi:
                chosen[t.id] = t
    return root, cfg, chosen


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def artifact(root, task, budget, effort, i):
    return root / "samples" / f"{dependence.digest(task)}-{budget}-{effort}-{i}.json.gz"


def write_tokens(path, tokens, cut):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", compresslevel=1) as f:
        json.dump({"tokens": tokens, "truncated": cut}, f, separators=(",", ":"))
    tmp.replace(path)


def source_witnesses(name, task_sources):
    witnesses = {}
    for source in set(task_sources.values()):
        path = worked_pool.source_dir(name, source) / "witnesses.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            task = row["task"]
            if task_sources.get(task) == source:
                if task in witnesses:
                    raise ValueError(f"Duplicate witness for {task}")
                witnesses[task] = row
    if witnesses.keys() != task_sources.keys():
        raise ValueError(f"Missing archived witnesses for {sorted(task_sources.keys() - witnesses.keys())}")
    return witnesses


def setup(name):
    _, prior, tasks = sources(name)
    witnesses = source_witnesses(name, {k: prior["tasks"][k] for k in tasks})
    records = {}
    views = {}
    prompts = {}
    for k, t in tasks.items():
        path = trace_path(worked_pool.source_dir(name, prior["tasks"][k]), t, 0)
        ep = load_trace(path)
        final = ep.calls[-1]
        if final.tools or ep.tool_calls != 5 or ep.failed:
            raise ValueError("Missing ordinary terminal search state")
        if ep.messages[-2]["role"] != "user" or ep.messages[-1]["role"] != "assistant":
            raise ValueError("Unexpected final transcript")
        contexts = {0: episode.opening(name, t.question, 0), 5: _view(ep.messages[:-1], final.elided)}
        r = {}
        for b, messages in contexts.items():
            for e in EFFORTS:
                ids, parser = render.conversation(messages, None, effort=e)
                prompts[k, b, e] = (ids, parser)
            high = prompts[k, b, 900][0]
            low = prompts[k, b, 500][0]
            if high == low or (b == 5 and high != final.prompt):
                raise ValueError("Final effort render does not match the archived state")
            prefix_in = ep.input_tokens - len(final.prompt) if b else 0
            prefix_out = ep.output_tokens - len(final.tokens) if b else 0
            views[k, b] = (prefix_in, prefix_out)
            r[b] = {
                "prefix_input": prefix_in,
                "prefix_output": prefix_out,
                "prompt_sha256": {str(e): token_digest(prompts[k, b, e][0]) for e in EFFORTS},
                "seeds": [seed("final-effort-v1", name, k, b, i) for i in range(DRAWS)],
            }
        records[k] = {"multi": multi_file(t.defs), "views": {str(b): v for b, v in r.items()}}
    cfg = {
        "model": MODEL,
        "pool_sha256": prior["pool_sha256"],
        "window": WINDOW,
        "cap": CAP,
        "temperature": 1,
        "efforts": list(EFFORTS),
        "draws": DRAWS,
        "source": worked_pool.POOL.name,
        "tasks": records,
    }
    return cfg, tasks, prompts, views, witnesses


async def collect(name, sampler, *, directory=None, build=None, budgets=(0, 5), manifest="config.json", grade_slots=None):
    root = (directory or OUT) / name
    (root / "samples").mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, tasks, prompts, views, witnesses = (build or setup)(name)
        freeze(root / manifest, cfg)
        jobs = {(k, b, e, i) for k in tasks for b in budgets for e in cfg["efforts"] for i in range(DRAWS)}
        dest = root / "scores.jsonl"
        done = ledger(dest, ["task", "budget", "effort", "draw"], jobs)
        local = grade_slots if grade_slots is not None else asyncio.Semaphore(2)

        async def one(k, b, e, i):
            ids, parser = prompts[k, b, e]
            draw = cfg["tasks"][k]["views"][str(b)]["seeds"][i]
            path = artifact(root, k, b, e, i)
            if path.exists():
                with gzip.open(path, "rt") as f:
                    obj = json.load(f)
                toks, cut = obj["tokens"], obj["truncated"]
            else:
                result = await sampler.sample(
                    prompt=types.ModelInput.from_ints(ids),
                    num_samples=1,
                    sampling_params=types.SamplingParams(
                        temperature=1, max_tokens=min(CAP, WINDOW - len(ids)), stop=render.STOP, seed=draw
                    ),
                )
                seq = result.sequences[0]
                toks, cut = list(seq.tokens), getattr(seq, "stop_reason", "stop") != "stop"
                write_tokens(path, toks, cut)
            message = render.reply(parser, toks)
            answer = message["content"]
            t = tasks[k]
            w = witnesses[k]
            async with local:
                g = await grade.score(name, answer, t.hidden, t.expected)
                audit = await dependence.audit(t, {**g, "answer": answer}, w)
            pre_in, pre_out = views[k, b]
            row = {
                "task": k,
                "budget": b,
                "effort": e,
                "draw": i,
                "seed": draw,
                "multi": cfg["tasks"][k]["multi"],
                "input_tokens": len(ids),
                "output_tokens": len(toks),
                "reasoning_prefix_tokens": render.split_point(toks),
                "cost": (pre_in + len(ids)) / 6 + pre_out + len(toks),
                "empty": not answer.strip(),
                "truncated": cut,
                "tool_reply": bool(message.get("tool_calls")),
                "answer_sha256": dependence.digest(answer),
                "tokens_sha256": token_digest(toks),
                "calibrated": w["status"] == "calibrated",
                **g,
                "audit": {field: audit[field] for field in ("status", "flags", "verified_credit")},
            }
            append(dest, row)
            done[k, b, e, i] = row
            if len(done) % 40 == 0 or len(done) == len(jobs):
                print(f"{name}: graded {len(done)}/{len(jobs)}", flush=True)

        pending = sorted(jobs - done.keys(), key=lambda j: seed("effort-order", name, *j))
        print(f"{name}: submitting {len(pending)} final calls", flush=True)
        successful = await asyncio.gather(*(one(*j) for j in pending), return_exceptions=True)
        for r in successful:
            if isinstance(r, BaseException):
                raise r
        if done.keys() != jobs:
            raise ValueError("Incomplete effort grid")


async def main(manifest_only=False):
    if manifest_only:
        for n in REPOS:
            cfg, *_ = setup(n)
            freeze(OUT / n / "config.json", cfg)
            print(n, len(cfg["tasks"]), sum(t["multi"] for t in cfg["tasks"].values()))
        return
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    try:
        results = await asyncio.gather(*(collect(n, sampler) for n in REPOS), return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise r
    finally:
        mutation.Copies.remove_all()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(p.parse_args().manifest_only))
