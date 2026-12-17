"""Continue a frozen student history after either of two visible reads, under paired seeds."""

import asyncio
import fcntl
import json
import re
from collections import Counter, defaultdict
from itertools import chain
from operator import itemgetter
from pathlib import PurePosixPath
from statistics import fmean

import numpy as np
import tinker
from dotenv import load_dotenv
from tinker import types

from ..agent import _view
from ..config import MODEL, ROOT
from ..practice import mutation
from ..run import write_json
from ..train import data, dependence, episode, evidence, grade, render
from .agreement import BUDGET, CAP, OUT, REPOS, WINDOW, append, load_trace, save_trace, seed, trace_path
from .agreement_stats import cmp, strict_credit
from ..train.validate import resume_rows

FORK = OUT.parent / "student-read-fork-v1"


def candidates(output, files):
    lines = output.splitlines()
    if not lines:
        return []
    picks = []
    for line in lines[1:]:
        if "matching lines" in lines[0]:
            match = re.match(r"^(.+?):(\d+):", line)
            if not match:
                continue
            path, center = match[1], int(match[2])
        elif lines[0].endswith(" files"):
            path, center = line, 1
        else:
            break
        path = path.removeprefix("./")
        if path not in files or PurePosixPath(path).suffix not in (".py", ".ts", ".tsx", ".js", ".jsx"):
            continue
        start = max(1, center - 19)
        end = start + 39
        if any(p["path"] == path and p["start_line"] <= end and start <= p["end_line"] for p in picks):
            continue
        picks.append({"path": path, "start_line": start, "end_line": end})
        if len(picks) == 48:
            break
    return picks


def branch_point(ep, files):
    used = calls = 0
    for i, m in enumerate(ep.messages):
        if m["role"] != "assistant":
            continue
        calls += 1
        tool_calls = m.get("tool_calls", [])
        used += len(tool_calls)
        if not tool_calls or used > 3:
            break
        if len(tool_calls) != 1 or tool_calls[0]["function"]["name"] not in ("grep", "glob"):
            continue
        function = tool_calls[0]["function"]
        try:
            args = json.loads(function["arguments"])
        except (ValueError, TypeError):
            continue
        if not isinstance(args, dict):
            continue
        words = re.findall(r"[a-zA-Z]{2,}", str(args.get("pattern", "")) + " " + str(args.get("path", "")))
        if not any(
            w.lower() not in {"py", "ts", "tsx", "js", "jsx", "src", "server", "app", "test", "tests"}
            for w in words
        ):
            continue
        obs = ep.messages[i + 1]
        if obs["role"] != "tool" or obs["tool_call_id"] != tool_calls[0]["id"]:
            raise ValueError("Unexpected transcript")
        pair = candidates(obs["content"], files)
        if len(pair) >= 2:
            prefix = episode.Episode(ep.messages[: i + 2], ep.calls[:calls], used)
            return prefix, pair
    return None


def search_states(name, cfg, tasks):
    out = OUT / name
    files = set(episode.repo(name).files)
    by_type = [[k for k, v in cfg["tasks"].items() if v["multi"] == multi] for multi in (False, True)]
    states = {}
    for task_id in chain.from_iterable(zip(*by_type, strict=True)):
        for draw in range(cfg["tasks"][task_id]["samples"]):
            ep = load_trace(trace_path(out, tasks[task_id], draw))
            pair = branch_point(ep, files)
            if pair:
                prefix, reads = pair
                states[task_id] = (draw, prefix, reads)
                break
    return states


async def nominate(sampler, name, task_id, prefix, options):
    menu = "\n".join(
        f"{idx}. {r['path']} lines {r['start_line']}-{r['end_line']}" for idx, r in enumerate(options, 1)
    )
    instruction = (
        "Pause before your next read. Which two distinct windows from the lookup above would you "
        "actually consider reading next to answer this user's question? Put your most promising first. "
        "Return just the two window numbers as a JSON array [first, second]. Return [] if fewer than "
        "two seem useful.\n" + menu
    )
    history = _view(prefix.messages, prefix.calls[-1].elided) + [{"role": "user", "content": instruction}]
    ids, parser = render.conversation(history, None, effort=200)
    count = min(2048, WINDOW - len(ids))
    if count < 1:
        return {"indices": [], "input_tokens": 0, "output_tokens": 0, "status": "no_room"}
    response = await sampler.sample(
        prompt=types.ModelInput.from_ints(ids),
        num_samples=1,
        sampling_params=types.SamplingParams(
            temperature=1.0, max_tokens=count, stop=render.STOP, seed=seed("read-nomination-v1", name, task_id)
        ),
    )
    seq = response.sequences[0]
    answer = render.reply(parser, list(seq.tokens))["content"].strip()
    match = re.fullmatch(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]", answer)
    picks = list(map(int, match.groups())) if match else []
    valid = len(set(picks)) == 2 and min(picks) >= 1 and max(picks) <= len(options)
    return {
        "indices": picks if valid else [],
        "input_tokens": len(ids),
        "output_tokens": len(seq.tokens),
        "answer": answer,
        "status": "pair" if valid else ("declined" if answer == "[]" else "invalid"),
    }


def summarize(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["task"]][row["seed_index"], row["arm"]] = row
    if not all(set(v) == {(s, a) for s in range(2) for a in range(2)} for v in grouped.values()):
        raise ValueError("Incomplete fork")
    results = {}
    for target in ("strict", "raw"):
        outcome = strict_credit if target == "strict" else itemgetter("passed")
        stats = []
        for task, v in grouped.items():
            if outcome(v[0, 0]) is None:
                continue
            choice = cmp(outcome(v[0, 0]), outcome(v[0, 1]))
            check = outcome(v[1, 0]) - outcome(v[1, 1])
            stats.append(
                {
                    "task": task,
                    "multi": v[0, 0]["multi"],
                    "choice": choice,
                    "second_delta": check,
                    "selected_delta": choice * check,
                    "selected_cost_delta": choice * (v[1, 0]["cost"] - v[1, 1]["cost"]),
                }
            )
        if stats:
            rng = np.random.default_rng(716)
            boots = np.zeros((6000, 2))
            for multi in (True, False):
                sub = [[r["selected_delta"], r["selected_cost_delta"]] for r in stats if r["multi"] == multi]
                if sub:
                    x = np.asarray(sub)
                    boots += x[rng.integers(len(x), size=(6000, len(x)))].sum(axis=1)
            bounds = np.quantile(boots / len(stats), [0.025, 0.975], axis=0).T.tolist()
            results[target] = {
                "tasks": len(stats),
                "ties_on_selection": sum(r["choice"] == 0 for r in stats),
                "reproduced": sum(r["selected_delta"] > 0 for r in stats),
                "reversed": sum(r["selected_delta"] < 0 for r in stats),
                "delta": fmean(r["selected_delta"] for r in stats),
                "ci": bounds[0],
                "cost_delta": fmean(r["selected_cost_delta"] for r in stats),
                "cost_ci": bounds[1],
                "by_task": stats,
            }
        else:
            results[target] = {"tasks": 0}
    return results


def save_scores(root, rows):
    saved = []
    for r in rows:
        saved.append(
            {
                **{k: v for k, v in r.items() if k not in ("answer", "audit")},
                "answer_sha256": dependence.digest(r["answer"]),
                "audit": {k: r["audit"][k] for k in ("status", "flags", "verified_credit")},
            }
        )
    temp = root / "scores.tmp"
    temp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in saved))
    temp.replace(root / "scores.jsonl")


async def coverage(name, manifest, states, tasks):
    """Post-selection check using only lines actually visible after output clipping."""

    def lines(messages):
        return {(p, i) for p, a, b in evidence.spans(messages) for i in range(a, b + 1)}

    out = {}
    for k, config in manifest["tasks"].items():
        _, prefix, options = states[k]
        known = lines(_view(prefix.messages, prefix.calls[-1].elided))
        annotated = {(d["path"], i) for d in tasks[k].defs for i in range(d["start"], d["end"] + 1)}
        counts = []
        for args in options:
            text = await episode.repo(name).call("read_file", json.dumps(args))
            shown = lines([{"role": "tool", "content": text}])
            counts.append(len((shown - known) & annotated))
        out[k] = {
            "options": len(options),
            "options_with_new_annotated_lines": sum(n > 0 for n in counts),
            "selected_new_annotated_lines": [counts[options.index(r)] for r in config["reads"]],
        }
    return out


async def run(name, sampler):
    root = FORK / name
    (root / "traces").mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.loads((OUT / name / "config.json").read_text())
        tasks = {t.id: t for t in data.grouped_split(data.tasks(name))[0] if t.id in cfg["tasks"]}
        states = search_states(name, cfg, tasks)
        proposal_path = root / "nominations.jsonl"
        proposals = {r["task"]: r for r in resume_rows(proposal_path)}

        async def propose(k, prefix, options):
            if k not in proposals:
                row = {"task": k, **await nominate(sampler, name, k, prefix, options)}
                append(proposal_path, row)
                proposals[k] = row

        await asyncio.gather(*(propose(k, p, opts) for k, (_, p, opts) in states.items()))
        eligible = {k: draw for k, (draw, _, _) in states.items() if proposals[k]["indices"]}
        found = {}
        for k in list(eligible)[:6]:
            draw, prefix, options = states[k]
            found[k] = (draw, prefix, [options[i - 1] for i in proposals[k]["indices"]])
        manifest = {
            "source_experiment": OUT.name,
            "source_sha256": cfg["pool_sha256"],
            "model": MODEL,
            "eligible": eligible,
            "considered": len(tasks),
            "proposals": proposals,
            "tasks": {
                k: {"source_draw": s, "prior_calls": p.tool_calls, "prefix_cost": p.cost, "reads": args}
                for k, (s, p, args) in found.items()
            },
        }
        if (root / "config.json").exists() and json.loads((root / "config.json").read_text()) != manifest:
            raise ValueError("Fork manifest changed")
        write_json(root / "config.json", manifest)
        write_json(root / "coverage.json", await coverage(name, manifest, states, tasks))
        witnesses = {
            r["task"]: r for r in map(json.loads, (OUT / name / "witnesses.jsonl").read_text().splitlines())
        }
        dest = root / "episodes.jsonl"
        rows = resume_rows(dest)
        old = {(r["task"], r["seed_index"], r["arm"]) for r in rows}
        if len(old) != len(rows):
            raise ValueError("Duplicate partial fork")
        local = asyncio.Semaphore(2)

        async def one(k, s, arm):
            if (k, s, arm) in old:
                return
            _, prefix, reads = found[k]
            t = tasks[k]
            draw = seed("read-fork-v1", name, k, s)
            path = trace_path(root, t, 2 * s + arm)
            if path.exists():
                ep = load_trace(path)
            else:
                ep = await episode.play(
                    sampler, name, t.question, BUDGET, CAP, WINDOW, seed=draw, first_read=reads[arm], prefix=prefix
                )
                if ep.failed or len(ep.calls) <= len(prefix.calls):
                    raise ValueError(f"Fork failed: {ep.failed}")
                save_trace(path, ep)
            async with local:
                g = await grade.score(name, ep.answer, t.hidden, t.expected)
                audit = await dependence.audit(t, {"answer": ep.answer, **g}, witnesses[k])
            before = evidence.seen(t.defs, prefix.messages)
            after_read = evidence.seen(t.defs, ep.messages[: len(prefix.messages) + 2])
            row = {
                "task": k,
                "multi": cfg["tasks"][k]["multi"],
                "seed": draw,
                "seed_index": s,
                "arm": arm,
                "cost": ep.cost,
                "continuation_cost": ep.cost - prefix.cost,
                "output_tokens": ep.output_tokens - prefix.output_tokens,
                "input_tokens": ep.input_tokens - prefix.input_tokens,
                "prior_calls": prefix.tool_calls,
                "new_defs": sum(x and not y for x, y in zip(after_read, before, strict=True)),
                "tool_calls": ep.tool_calls,
                "empty": not ep.answer.strip(),
                "truncated": ep.truncated,
                "answer": ep.answer,
                "calibrated": witnesses[k]["status"] == "calibrated",
                **g,
                "audit": audit,
            }
            append(dest, row)
            rows.append(row)
            print(f"{name} {len(rows)}/{4 * len(found)} forks scored", flush=True)

        jobs = [(k, s, arm) for k in found for s in range(2) for arm in range(2)]
        if old - set(jobs):
            raise ValueError("Unexpected partial fork")
        results = await asyncio.gather(*(one(*job) for job in jobs), return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise r
        save_scores(root, rows)
        summary = {
            "eligible": len(eligible),
            "considered": len(tasks),
            "selected": len(found),
            "episodes": len(rows),
            "empty": sum(r["empty"] for r in rows),
            "truncated": sum(r["truncated"] for r in rows),
            "continuation_output_tokens": sum(r["output_tokens"] for r in rows),
            "continuation_input_tokens": sum(r["input_tokens"] for r in rows),
            "proposal_input_tokens": sum(r["input_tokens"] for r in proposals.values()),
            "proposal_output_tokens": sum(r["output_tokens"] for r in proposals.values()),
            "new_evidence_arms_by_task": {
                k: [
                    r["new_defs"]
                    for r in sorted(rows, key=lambda r: r["arm"])
                    if r["task"] == k and r["seed_index"] == 0
                ]
                for k in found
            },
            "status": dict(Counter(r["audit"]["status"] for r in rows)),
            **summarize(rows),
        }
        write_json(root / "summary.json", summary)


async def main():
    result = json.loads((OUT / "analysis" / "summary.json").read_text())
    if result["qualifying_segments"]:
        raise ValueError("The registered rule chose the training branch")
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    try:
        results = await asyncio.gather(*(run(n, sampler) for n in REPOS), return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise r
    finally:
        mutation.Copies.remove_all()


if __name__ == "__main__":
    asyncio.run(main())
