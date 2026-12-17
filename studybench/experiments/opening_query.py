"""Measure the reproducibility of outcomes for two model-proposed opening searches."""

import argparse
import asyncio
import fcntl
import json
import subprocess
from itertools import combinations

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import CODEBASES, MODEL, ROOT
from ..practice import mutation
from ..practice.corpus import CORPORA
from ..run import write_json
from ..tools import SCHEMAS
from . import agreement, opening_cohort
from ..train import data, dependence, episode, evidence, grade, render
from .agreement import (
    BUDGET,
    CAP,
    REPOS,
    WINDOW,
    append,
    load_trace,
    save_trace,
    seed,
    trace_path,
)
from ..train.validate import multi_file, resume_rows
from .worked_pool import POOL

OUT = ROOT / "runs/train/opening-query-v1"
BATCH_OUT = ROOT / "runs/train/opening-query-batch-v1"
REPLICATION = ROOT / "runs/train/opening-query-replication-v1"
DRAWS = 4
SEEDS = 4
PROPOSAL_CAP = 4096


def pilot_tasks(name, train, prior, used):
    candidates = sorted(
        (
            t
            for t in train
            if t.id not in prior
            and any(tag in t.defs[0]["path"] for tag in agreement.FEATURES[name] if tag != "/catalogue.ts")
            and not any(d["path"].endswith(("/plugins/catalogue.ts", "/computer/target.ts")) for d in t.defs)
        ),
        key=lambda t: (t.defs[0]["id"] in used, seed("opening-query-v1", name, t.id)),
    )
    chosen, primary = {}, set()
    for multi, limit in ((True, 6), (False, 20)):
        for t in candidates:
            if len(chosen) >= limit:
                break
            if multi_file(t.defs) == multi and t.defs[0]["id"] not in primary:
                chosen[t.id] = t
                primary.add(t.defs[0]["id"])
    if len(chosen) != 20:
        raise ValueError("Insufficient distinct training questions")
    return chosen


def manifest(name, batch=False, replication=False):
    source = CORPORA[name].out("contracts", "prompts.jsonl")
    repo = CORPORA[name].repo
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if commit != CODEBASES[name].commit or subprocess.check_output(
        ["git", "-C", repo, "status", "--porcelain"]
    ):
        raise ValueError(f"Unexpected checkout for {name}")
    train = data.grouped_split(data.tasks(name))[0]
    old = json.loads((POOL / name / "config.json").read_text())
    pool_hash = dependence.digest(source.read_text())
    if pool_hash != old["pool_sha256"]:
        raise ValueError("Practice pool changed")
    used = {d["id"] for t in train if t.id in old["tasks"] for d in t.defs}
    prefix = "oq-batch" if batch else "oq"
    if replication:
        previous = json.loads((BATCH_OUT / name / "config.json").read_text())
        if previous["pool_sha256"] != pool_hash or previous["commit"] != commit:
            raise ValueError("Pilot inputs differ from the replication")
        chosen = opening_cohort.select(name, train, set(old["tasks"]) | set(previous["tasks"]))
        prefix = "oq-replication"
        batch = True
    else:
        chosen = pilot_tasks(name, train, old["tasks"], used)
    cfg = {
        "model": MODEL,
        "commit": commit,
        "pool_sha256": pool_hash,
        "budget": BUDGET,
        "window": WINDOW,
        "proposal_cap": PROPOSAL_CAP,
        "continuation_cap": CAP,
        "render": "server",
        "temperature": 1,
        "tasks": {
            k: {
                "multi": multi_file(t.defs),
                "fresh_primary": t.defs[0]["id"] not in used,
                "proposal_seeds": [seed(f"{prefix}-proposal", name, k, i) for i in range(DRAWS)],
                "continuation_seeds": [seed(f"{prefix}-continuation", name, k, i) for i in range(SEEDS)],
            }
            for k, t in chosen.items()
        },
    }
    if batch:
        cfg["proposal_mode"] = "one search taken from an ordinary opening batch"
    if replication:
        cfg["prior_cohorts"] = [POOL.name, BATCH_OUT.name]
        for k, t in chosen.items():
            cfg["tasks"][k]["pilot_feature"] = opening_cohort.pilot_feature(name, t)
            cfg["tasks"][k]["definitions"] = [
                {field: d[field] for field in ("id", "path", "start", "end")} for d in t.defs
            ]
    return cfg, chosen


def freeze(path, obj):
    if not path.exists():
        try:
            write_json(path, obj, exclusive=True)
            return
        except FileExistsError:
            pass  # A concurrent writer published its complete value first.
    if json.loads(path.read_text()) != obj:
        raise ValueError(f"Frozen experiment changed in {path}")


def query(message):
    calls = message.get("tool_calls", [])
    if len(calls) != 1:
        return None
    return normalize(calls[0]["function"])


def normalize(fn):
    name = fn["name"]
    if name not in ("grep", "glob"):
        return None
    try:
        arguments = json.loads(fn["arguments"])
    except (TypeError, ValueError):
        return None
    if not isinstance(arguments, dict) or not isinstance(arguments.get("pattern"), str):
        return None
    if name == "glob":
        if set(arguments) != {"pattern"}:
            return None
        arguments["pattern"] = arguments["pattern"].removeprefix("./")
    else:
        allowed = {"pattern": str, "path": str, "glob": str, "ignore_case": bool}
        if any(k not in allowed or not isinstance(v, allowed[k]) for k, v in arguments.items()):
            return None
        if arguments.get("path") in ("", ".", "./"):
            arguments.pop("path", None)
        if not arguments.get("ignore_case"):
            arguments.pop("ignore_case", None)
        if not arguments.get("glob"):
            arguments.pop("glob", None)
    return {"name": name, "arguments": arguments}


def pair(proposals):
    chosen = []
    for r in sorted(proposals, key=lambda r: r["draw"]):
        action = r["query"]
        if action is not None and all(action != p["query"] for p in chosen):
            chosen.append({"draw": r["draw"], "query": action})
            if len(chosen) == 2:
                return chosen
    return []


def batch_pair(proposals, name, task):
    """Deduplicate action pairs across independent first turns before choosing by hash."""
    choices = {}
    for left, right in combinations(sorted(proposals, key=lambda r: r["draw"]), 2):
        for i, a in enumerate(left["actions"]):
            for j, b in enumerate(right["actions"]):
                if a == b or a is None or b is None:
                    continue
                aa = {"draw": left["draw"], "index": i, "query": a}
                bb = {"draw": right["draw"], "index": j, "query": b}
                ordered = sorted((aa, bb), key=lambda p: json.dumps(p["query"], sort_keys=True))
                key = json.dumps([p["query"] for p in ordered], sort_keys=True)
                choices.setdefault(key, ordered)
    if not choices:
        return []
    key = min(choices, key=lambda k: (seed("oq-batch-pair", name, task, k), k))
    return choices[key]


def ledger(path, fields, expected):
    rows = resume_rows(path)
    saved = {tuple(r[k] for k in fields): r for r in rows}
    if len(saved) != len(rows) or saved.keys() - expected:
        raise ValueError(f"Duplicate or unexpected rows in {path}")
    return saved


async def run(name, sampler, batch, replication=False):
    root = (REPLICATION if replication else BATCH_OUT if batch else OUT) / name
    batch = batch or replication
    (root / "traces").mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, tasks = manifest(name, batch, replication)
        freeze(root / "config.json", cfg)
        jobs = {(k, i) for k in tasks for i in range(DRAWS)}
        proposals = ledger(root / "proposals.jsonl", ["task", "draw"], jobs)
        prompts = {
            k: render.conversation(episode.opening(name, t.question, BUDGET), SCHEMAS)
            for k, t in tasks.items()
        }

        async def propose(k, i):
            ids, parser = prompts[k]
            result = await sampler.sample(
                prompt=types.ModelInput.from_ints(ids),
                num_samples=1,
                sampling_params=types.SamplingParams(
                    temperature=1,
                    max_tokens=PROPOSAL_CAP,
                    stop=render.STOP,
                    seed=cfg["tasks"][k]["proposal_seeds"][i],
                ),
            )
            seq = result.sequences[0]
            cut = getattr(seq, "stop_reason", "stop") != "stop"
            msg = {} if cut else render.reply(parser, list(seq.tokens))
            row = {
                "task": k,
                "draw": i,
                "query": query(msg),
                "truncated": cut,
                "input_tokens": len(ids),
                "output_tokens": len(seq.tokens),
            }
            if batch:
                calls = msg.get("tool_calls", [])
                row["tool_names"] = [c["function"]["name"] for c in calls]
                row["actions"] = [normalize(c["function"]) for c in calls]
            append(root / "proposals.jsonl", row)
            proposals[k, i] = row

        pending = sorted(jobs - proposals.keys())
        print(f"{name} submitting {len(pending)} opening proposals", flush=True)
        await asyncio.gather(*(propose(*j) for j in pending))
        pairs = {}
        for k in tasks:
            options = [proposals[k, i] for i in range(DRAWS)]
            pairs[k] = batch_pair(options, name, k) if batch else pair(options)
        freeze(root / "pairs.json", pairs)
        paired = {k for k in tasks if pairs[k]}
        jobs = {(k, i, arm) for k in paired for i in range(SEEDS) for arm in range(2)}
        local = asyncio.Semaphore(2)
        witnesses = ledger(root / "witnesses.jsonl", ["task"], {(k,) for k in paired})
        refs = {
            r["id"]: r["reference"]
            for r in map(json.loads, CORPORA[name].out("contracts", "prompts.jsonl").read_text().splitlines())
        }

        async def calibrate(k):
            if (k,) not in witnesses:
                async with local:
                    row = {"task": k, **await dependence.calibrate(tasks[k], refs[k])}
                append(root / "witnesses.jsonl", row)
                witnesses[k,] = row
            return witnesses[k,]

        calibration = {k: asyncio.create_task(calibrate(k)) for k in sorted(paired)}
        scores = ledger(root / "scores.jsonl", ["task", "seed_index", "arm"], jobs)

        async def one(k, i, arm):
            t = tasks[k]
            path = trace_path(root, t, 2 * i + arm)
            action = pairs[k][arm]["query"]
            if path.exists():
                ep = load_trace(path)
            else:
                ep = await episode.play(
                    sampler,
                    name,
                    t.question,
                    BUDGET,
                    CAP,
                    WINDOW,
                    first_query=action,
                    seed=cfg["tasks"][k]["continuation_seeds"][i],
                )
                if ep.failed or not ep.calls:
                    raise ValueError(f"Incomplete continuation {k}: {ep.failed}")
                save_trace(path, ep)
            if not 1 <= ep.tool_calls <= BUDGET or ep.messages[:2] != episode.opening(
                name, t.question, BUDGET
            ):
                raise ValueError("Invalid continuation history")
            fn = ep.messages[2]["tool_calls"][0]["function"]
            if fn["name"] != action["name"] or json.loads(fn["arguments"]) != action["arguments"]:
                raise ValueError("Checkpointed continuation has a different opening query")
            w = await calibration[k]
            async with local:
                g = await grade.score(name, ep.answer, t.hidden, t.expected)
                audit = await dependence.audit(t, {**g, "answer": ep.answer}, w)
            obs = ep.messages[3]
            row = {
                "task": k,
                "seed_index": i,
                "arm": arm,
                "seed": cfg["tasks"][k]["continuation_seeds"][i],
                "multi": cfg["tasks"][k]["multi"],
                "calibrated": w["status"] == "calibrated",
                "input_tokens": ep.input_tokens,
                "output_tokens": ep.output_tokens,
                "cost": ep.cost,
                "tool_calls": ep.tool_calls,
                "empty": not ep.answer.strip(),
                "truncated": ep.truncated,
                "observation_sha256": dependence.digest(obs["content"]),
                "first_seen": any(evidence.seen(t.defs, [obs])),
                "ever_seen": any(evidence.seen(t.defs, ep.messages)),
                "answer_sha256": dependence.digest(ep.answer),
                **g,
                "audit": {key: audit[key] for key in ("status", "flags", "verified_credit")},
            }
            append(root / "scores.jsonl", row)
            scores[k, i, arm] = row
            if len(scores) % 16 == 0 or len(scores) == len(jobs):
                print(f"{name} graded {len(scores)}/{len(jobs)}", flush=True)

        pending = sorted(jobs - scores.keys())
        print(
            f"{name} froze {len(paired)}/{len(tasks)} pairs, submitting {len(pending)} continuations",
            flush=True,
        )
        results = await asyncio.gather(
            *(one(*j) for j in pending), *calibration.values(), return_exceptions=True
        )
        for r in results:
            if isinstance(r, BaseException):
                raise r
        if scores.keys() != jobs:
            raise ValueError("Incomplete continuation grid")
        print(f"{name} complete", flush=True)


async def main(batch=False, replication=False):
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    try:
        results = await asyncio.gather(
            *(run(n, sampler, batch, replication) for n in REPOS), return_exceptions=True
        )
        for r in results:
            if isinstance(r, BaseException):
                raise r
    finally:
        mutation.Copies.remove_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", action="store_true", help="Use individual searches from multi-call first turns"
    )
    parser.add_argument(
        "--replication", action="store_true", help="Repeat the batch intervention on the disjoint cohort"
    )
    args = parser.parse_args()
    asyncio.run(main(args.batch, args.replication))
