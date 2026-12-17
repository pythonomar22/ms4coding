"""Revalidate held-back Astra drafts in the offline sandbox, preserving the originals."""
import argparse
import asyncio
import re
from collections import Counter
from types import SimpleNamespace

from ... import devset as dev
from ...config import RUNS_DIR
from ...practice import contracts, rules
from .freeze import WORK, SEED, digest, rows, freeze
from .status import TRAIN


def writer(name):
    return dev.Writer(name, SimpleNamespace(set="confirm", concurrency=1))


def repair_imports(program):
    """Use the real local packages installed under server. No change to any assertions."""
    return re.sub(r"""Bun\.resolveSync\((['"])(drizzle-orm/(?:pg-proxy|bun-sql)|eventsource)\1,\s*"""
                  r"""import\.meta\.dir\s*\+\s*['"]/server['"]\)""",
                  r"'./server/node_modules/\2'", program)


def drafts(name):
    source = RUNS_DIR / "devset/c" / name
    original = {i["question"] for r in rows(source / "written.jsonl") for i in r["items"]}
    data = list(rows(source / "ran.jsonl"))
    if len(original) != len(data) or any(r["question"] not in original for r in data):
        raise ValueError(f"Cannot trace {name} drafts to author")
    data.extend(rows(WORK / name / "additional.jsonl"))
    return sorted(data, key=lambda r: digest(SEED + r["key"]))


async def validate(name, limit):
    w = writer(name)
    existing = {r["key"] for r in w.rows("ran.jsonl")}
    data = drafts(name)
    if limit:
        # Smoke includes a clean program and a path repair wherever possible.
        sample = [next(r for r in data if not r["problems"])]
        sample += [r for r in data if repair_imports(r["gold_answer"]) != r["gold_answer"]]
        data = list({r["key"]: r for r in sample + data}.values())[:limit]

    async def check(r):
        if digest(r["question"])[:12] != r["key"]:
            raise ValueError("Question digest mismatch")
        old = r["gold_answer"]
        program = repair_imports(old) if name == "openbot" and r["problems"] else old
        errors = w.problems(r) + rules.problems(name, program)
        if not re.search(w.corpus.imports, program, re.M):
            errors.append("missing repository import")
        output = ""
        if not errors:
            code, output = await contracts.run_checked(name, program, stdout_only=True)
            if "sandbox_apply" in output or "sandbox-exec:" in output:
                raise RuntimeError("sandbox unavailable")
            if code:
                errors.append(f"exit {code}")
        w.append("ran.jsonl", {**r, "gold_answer": program, "path_repair": old != program,
                                "problems": errors, "execution": output[:5000]})

    await asyncio.gather(*(check(r) for r in data if r["key"] not in existing))
    saved = w.rows("ran.jsonl")
    print(name, "attempted", len(saved), "passed", sum(not r["problems"] for r in saved),
          "with import repair", sum(r["path_repair"] and not r["problems"] for r in saved),
          "failures", Counter(r["problems"][0][:40] for r in saved if r["problems"]), flush=True)


async def answer_checks(budget, limit, available):
    """Secondary outcome, kept apart from grading. Check the last marked program in each answer."""
    from ..staged.programs_run import program
    from .audit import trials
    from .evaluate import GRID
    from .panel import verify
    verify()
    slots = asyncio.Semaphore(5)
    stores = {n: writer(n) for n in TRAIN}
    done = {r["path"]: r["digest"] for w in stores.values() for r in w.rows("executions.jsonl")}

    async def one(path, name, answer):
        ref, key = str(path.relative_to(RUNS_DIR)), digest(answer)
        if ref in done:
            if done[ref] != key:
                raise ValueError("Transcript changed after execution")
            return
        w = stores[name]
        src = program(answer)
        if not src:
            status = "no program"
        elif not re.search(w.corpus.imports, src, re.M):
            status = "no import"
        elif rules.problems(name, src):
            status = "static rejection"
        else:
            async with slots:
                code, out = await contracts.run_checked(name, src)
            if "sandbox_apply" in out or "sandbox-exec:" in out:
                raise RuntimeError("sandbox unavailable")
            status = "ran" if code == 0 else "timeout" if code == -9 else "execution failed"
        w.append("executions.jsonl", {"path": ref, "digest": key, "status": status})

    async def check_arm(arm):
        await asyncio.gather(*(one(p, t["codebase"], t["answer"])
                              for p, t, _ in trials("confirm", arm, budget, limit or 50, available=available)))
        print("Checked", arm, budget, flush=True)

    await asyncio.gather(*(check_arm(arm) for arm in GRID[budget]))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--answers", choices=("direct", "k5", "k20"))
    parser.add_argument("--available", action="store_true", help="Check the currently completed answers")
    args = parser.parse_args()
    freeze()
    if args.answers:
        return await answer_checks(args.answers, args.limit, args.available)
    for name in TRAIN:
        await validate(name, args.limit)


if __name__ == "__main__":
    asyncio.run(main())
