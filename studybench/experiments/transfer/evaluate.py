"""Sample or verify only the cells recorded for this comparison, retaining pilot trials."""
import argparse
import asyncio
import json
from contextlib import closing

from ...config import CODEBASES, CODEBASE_DIR
from ...llm import Throttle
from ...tools import Repo
from ..confirm import audit, billing
from ..confirm.evaluate import ARMS, complete, configured_run, short
from ..confirm.freeze import rows
from .plan import EXAM, EXAMS, GRID, RUNS_DIR, SHORT, WORK, check, model, selected, sheet

CAP = 125


def folder(arm, budget):
    return WORK / "evaluation" / f"{arm}-{budget}"


def records(name, arm, budget, take=150):
    questions = list(rows(EXAMS["test"] / (name + ".jsonl")))
    if len(questions) != 50 or len({q["id"] for q in questions}) != 50:
        raise ValueError("Expected 50 distinct questions")
    condition = "cheatsheet" if arm == "sheet" else "nostudy"
    path = folder(arm, budget) / "trials" / name / condition / ("direct" if budget in SHORT else budget)
    for i in range(3):
        for j, q in enumerate(questions):
            if 50 * i + j >= take:
                return
            yield path / f"{q['id']}__r{i}.json", q, i


def checked(name, arm, budget, take=150, available=False):
    expected = model(name, ARMS[arm].trained, budget)
    note = sheet(name) if arm == "sheet" else None
    paths = set()
    for path, q, i in records(name, arm, budget, take):
        if available and not path.is_file():
            continue
        t = json.loads(path.read_bytes())
        audit.check_trial(t, "test", arm, budget, name, q, i, model=expected, sheet=note)
        paths.add(path)
        yield path, t, q
    root = folder(arm, budget) / "trials" / name
    if not available and take == 150 and paths != set(root.glob("*/*/*.json")):
        raise ValueError("Unexpected trials")


async def sample(args, db, cells):
    if "cap" in args.budgets and "brief" in args.budgets:
        raise ValueError("Complete and verify brief before launching cap")
    throttle = Throttle(args.concurrency, floor=1)
    clients, repos, jobs = [], {}, []
    for name, arm, budget in cells:
        spec = ARMS[arm]
        cb = CODEBASES[name]
        label = str(folder(arm, budget).relative_to(RUNS_DIR))
        run = configured_run(label, "test", spec, model(name, spec.trained, budget), budget, throttle)
        clients.append(run)
        billing.meter(run.llm, label, db, ceiling=CAP)
        note = sheet(name) if spec.sheet else None
        if budget not in SHORT and (name, spec.keys) not in repos:
            index = audit.index(name, spec.keys) if spec.keys else None
            repos[name, spec.keys] = Repo(CODEBASE_DIR / name, cb.hidden, index)
        for path, q, i in records(name, arm, budget, args.take):
            if path.exists():
                continue
            if budget in SHORT:
                task = short(run, cb, spec, q, i, budget, path, sheet=note)
            else:
                task = run.trial(cb, repos[name, spec.keys], q, "nostudy", budget, i, None)
            jobs.append(task)
    try:
        await complete(jobs, clients, db, "exam")
    finally:
        for run in clients:
            await run.llm.client.close()


async def main(args):
    selected()
    WORK.mkdir(parents=True, exist_ok=True)
    with closing(billing.ledger(WORK / "exam.sqlite3")) as db:
        if args.task == "spend":
            billing.reconcile(db)
            print("Exam USD incl. reserves, attempts, unresolved", billing.usage(db))
            return
        if not args.names or not args.budgets:
            raise ValueError("Specify the repositories and budgets")
        cells = [(n, a, b) for b in args.budgets for a in args.arms or GRID[b] for n in args.names]
        if len(set(cells)) != len(cells) or any(a not in GRID[b] for _, a, b in cells):
            raise ValueError("Unknown or duplicated cell")
        for n in args.names:
            check(n)
        if args.task == "sample":
            await sample(args, db, cells)
            return
        pending = []
        for name, arm, budget in cells:
            count = 0
            for path, t, q in checked(name, arm, budget, args.take, args.available):
                if args.task == "grade" and not audit.grade_path(path).exists():
                    pending.append((path, name, t["answer"], q))
                elif args.task != "audit":
                    audit.result(path, t, q)
                count += 1
            print(name, arm, budget, count, "verified", flush=True)
            audit.index.cache_clear()
        if args.task == "grade":
            await audit.mark(pending, args.concurrency)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("sample", "audit", "grade", "verify", "spend"))
    p.add_argument("--names", nargs="+", choices=EXAM)
    p.add_argument("--budgets", nargs="+", choices=GRID)
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--take", type=int, default=150)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--available", action="store_true")
    args = p.parse_args()
    if not 1 <= args.concurrency <= 128 or not 1 <= args.take <= 150:
        p.error("Invalid run size")
    asyncio.run(main(args))
