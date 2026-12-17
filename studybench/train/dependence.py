"""Calibrate a changed repository behavior on reference solutions, then independently audit
complete validation answers. Each witness is a stable, localized edit to a scratch checkout.
A match requires a previously correct case to track the changed reference output. Failure to
find a witness (or an equivalent solution that uses another API) is inconclusive.

python -m studybench.train.dependence commerce calibrate [--split watch|challenge]
python -m studybench.train.dependence commerce score --label audit-base
"""
import argparse
import asyncio
import fcntl
import hashlib
import json
import random
import re

from ..practice import contracts, mutation, rules
from ..practice.corpus import CORPORA
from . import data, grade
from .validate import BASE, key, population, population_digest, resume_rows, select_tasks

VERSION = 1


def score_jobs(path, expected, partial=False):
    payload = b"" if partial and not path.exists() else path.read_bytes()
    if partial:
        payload = payload[:payload.rfind(b"\n") + 1]
    rows = list(map(json.loads, payload.splitlines()))
    keys = {key(r) for r in rows}
    if len(keys) != len(rows) or keys - expected:
        raise ValueError("Duplicate or unexpected validation rows")
    if not partial and keys != expected:
        raise ValueError("Finish the validation grid before scoring")
    return [(key(r), r) for r in rows]


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def changed_cases(original, altered):
    if altered is None:
        return []
    return [i for i, (a, b) in enumerate(zip(original, altered, strict=True))
            if contracts.canon(a) != contracts.canon(b) and not (isinstance(b, dict) and "__raised__" in b)]


def patch(original, altered):
    start = 0
    shorter = min(len(original), len(altered))
    while start < shorter and original[start] == altered[start]:
        start += 1
    end = 0
    while end < shorter - start and original[-end - 1] == altered[-end - 1]:
        end += 1
    return {"offset": start, "old": original[start:len(original) - end], "new": altered[start:len(altered) - end]}


async def outputs_on(name, rel, text, program, cases):
    copy = await mutation.Copies.take(name)
    try:
        copy.swap(rel, text)
        try:
            got, _, _ = await contracts.outputs(name, program, cases, timeout=grade.TIMEOUT, root=copy.root)
            return got
        finally:
            copy.restore(rel)
    finally:
        mutation.Copies.give(name, copy)


async def calibrate(task, ref):
    name = task.codebase
    original, _, _ = await contracts.outputs(name, ref, task.hidden, timeout=grade.TIMEOUT)
    if contracts.canon(original) != contracts.canon(task.expected):
        return {"status": "reference_mismatch"}
    rng = random.Random("mutation-audit-v1|" + task.id)
    site = re.search(r":(\d+):\w+$", task.id)
    # Give each annotated definition a turn, prioritizing the decision targeted by single-site tasks.
    options = []
    for d in task.defs[:4]:
        rel = d["path"]
        src = (CORPORA[name].repo / rel).read_text()
        edits = mutation.mutants(rel, src, d["start"], d["end"], set(range(d["start"], d["end"] + 1)))
        rng.shuffle(edits)
        if site:
            edits.sort(key=lambda m: abs(m[0] - int(site[1])))
        options.append((rel, src, edits[:6]))
    for ix in range(6):
        for rel, src, edits in options:
            if ix >= len(edits):
                continue
            line, _, _, text = edits[ix]
            altered = await outputs_on(name, rel, text, ref, task.hidden)
            changed = changed_cases(original, altered)
            if changed and contracts.canon(altered) == contracts.canon(await outputs_on(name, rel, text, ref, task.hidden)):
                return {"status": "calibrated", "path": rel, "line": line, "sha256": digest(src), **patch(src, text),
                        "changed": changed, "outputs": altered}
    return {"status": "no_witness"}


async def audit(task, row, w):
    if row["passed"] == 0:
        return {"status": "raw_zero", "flags": [], "verified_credit": 0.0}
    prog = grade.program(row["answer"])
    if prog is None:
        raise ValueError("Missing full program for an episode with positive credit")
    flags = rules.problems(task.codebase, prog)
    if w["status"] != "calibrated":
        return {"status": w["status"], "flags": flags, "verified_credit": None}
    src = (CORPORA[task.codebase].repo / w["path"]).read_text()
    i = w["offset"]
    if digest(src) != w["sha256"] or src[i:i+len(w["old"])] != w["old"]:
        raise ValueError("Witness checkout differs from calibration")
    text = src[:i] + w["new"] + src[i+len(w["old"]):]
    original, _, _ = await contracts.outputs(task.codebase, prog, task.hidden, timeout=grade.TIMEOUT)
    if original is None:
        return {"status": "replay_failed", "flags": flags, "verified_credit": None}
    correct = [contracts.canon(a) == contracts.canon(b) for a, b in zip(original, task.expected, strict=True)]
    if sum(correct) / len(correct) != row["passed"]:
        return {"status": "replay_changed", "flags": flags, "verified_credit": None}
    eligible = [i for i in w["changed"] if correct[i]]
    if not eligible:
        return {"status": "no_correct_witness_case", "flags": flags, "verified_credit": None}
    altered = await outputs_on(task.codebase, w["path"], text, prog, task.hidden)
    if altered is None:
        return {"status": "mutant_did_not_run", "flags": flags, "verified_credit": None}
    matched = [i for i in eligible if contracts.canon(altered[i]) == contracts.canon(w["outputs"][i])]
    return {"status": "tracked" if matched else "unconfirmed", "flags": flags,
            "matched": matched, "eligible": eligible, "verified_credit": row["passed"] if matched else 0.0}


async def main(a):
    name = a.codebase
    pool = data.tasks(name)
    tasks = {t.id: t for t in population(name, pool, a.split)}
    source = CORPORA[name].out("contracts", "prompts.jsonl")
    stamp = hashlib.sha256(source.read_bytes()).hexdigest()
    root = BASE / f"witness-v{VERSION}-{a.split}" / name
    root.mkdir(parents=True, exist_ok=True)
    witnesses = root / "witnesses.jsonl"
    gate = asyncio.Semaphore(a.workers)
    if a.stage == "calibrate":
        refs = {r["id"]: r["reference"] for r in map(json.loads, source.read_text().splitlines())}
        dest = witnesses
        jobs = [(t.id, t) for t in tasks.values()]

        async def evaluate(t):
            return {"task": t.id, **await calibrate(t, refs[t.id])}
    else:
        base = BASE / a.label / name
        cfg = json.loads((base / "config.json").read_text())
        if cfg.get("schema") != 2 or cfg["pool_sha256"] != stamp or cfg["split"] != a.split:
            raise ValueError("A matching full-answer validation manifest is required")
        calibrated = list(map(json.loads, witnesses.read_text().splitlines()))
        lookup = {r["task"]: r for r in calibrated}
        if len(lookup) != len(calibrated) or set(lookup) != set(tasks) or any(r["pool_sha256"] != stamp for r in calibrated):
            raise ValueError("Incomplete or stale witness calibration")
        if "task_subset_sha256" in cfg:
            tasks = {t.id: t for t in select_tasks(tasks.values(), cfg["tasks"])}
            if cfg["task_subset_sha256"] != population_digest(list(tasks)):
                raise ValueError("Validation population digest differs from the manifest")
        if list(tasks) != cfg["tasks"]:
            raise ValueError("Validation task list differs from the requested split")
        expected = {(t, b, k) for t in tasks for b in cfg["budgets"] for k in range(cfg["samples"])}
        dest = base / f"dependence-v{VERSION}.jsonl"

        async def evaluate(r):
            return {"task": r["task"], "budget": r["budget"], "sample": r["sample"], "raw": r["passed"],
                    "answer_sha256": digest(r["answer"]), **await audit(tasks[r["task"]], r, lookup[r["task"]])}

    with dest.with_suffix(".lock").open("a") as lock:
        if a.stage == "score":
            # A final audit can follow a partial pass while generation is still finishing.
            await asyncio.to_thread(fcntl.flock, lock, fcntl.LOCK_EX)
            jobs = score_jobs(base / "episodes.jsonl", expected, getattr(a, "available", False))
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = resume_rows(dest)
        if any(r["pool_sha256"] != stamp for r in old):
            raise ValueError("Stale scores from a different practice pool")
        done = {r["task"] if a.stage == "calibrate" else key(r): r for r in old}
        if len(old) != len(done) or done.keys() - {i for i, _ in jobs}:
            raise ValueError("Duplicate or unexpected audit rows")

        async def one(index, value):
            if index in done:
                if a.stage == "score" and done[index]["answer_sha256"] != digest(value["answer"]):
                    raise ValueError("A validation answer changed since the audit")
                return
            async with gate:
                row = await evaluate(value)
                with dest.open("a") as f:
                    f.write(json.dumps({**row, "pool_sha256": stamp}) + "\n")
        try:
            results = await asyncio.gather(*(one(i, v) for i, v in jobs), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            mutation.Copies.remove_all()
    print(name, a.stage, len(jobs), dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codebase", choices=sorted(CORPORA))
    parser.add_argument("stage", choices=("calibrate", "score"))
    parser.add_argument("--split", default="watch", choices=("watch", "challenge", "memory-transfer"))
    parser.add_argument("--label")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--available", action="store_true", help="Audit rows already saved during generation. Follow with a complete pass.")
    a = parser.parse_args()
    if a.stage == "score" and not a.label:
        parser.error("Scoring requires --label")
    if a.available and a.stage != "score":
        parser.error("--available is for scoring only")
    asyncio.run(main(a))
