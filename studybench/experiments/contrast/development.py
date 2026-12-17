"""Evaluate ordinary-tool continuations on development data only, under a separate paid ceiling."""
import argparse
import asyncio
import json
from contextlib import closing
from itertools import islice

from ...config import CODEBASES, CODEBASE_DIR, EXAMS, MODEL, PAID_MODEL, RUNS_DIR
from ...llm import Throttle
from ...tools import Repo
from ..confirm import audit, billing, panel
from ..confirm.evaluate import ARMS as SPECS, complete, configured_run
from ..confirm.freeze import freeze
from ..publication.records import ALL
from .adapt import checkpoint, check_plans
from .lessons import ARMS
from .source import ADAPTERS, DOC, rows

WORK = RUNS_DIR / "devset/contrast"
CAP = 80
PANELS = {"new": ("confirm",), "old": ("dev", "dev-b")}


def directory(split, arm, budget):
    return WORK / split / f"{arm}-{budget}"


def records(name, split, arm, budget, take):
    qs = list(rows(EXAMS[split] / (name + ".jsonl")))
    path = directory(split, arm, budget) / "trials" / name / "nostudy" / budget
    for i in range(3):
        for j, q in enumerate(qs):
            if take and i * len(qs) + j >= take:
                return
            yield path / f"{q['id']}__r{i}.json", q, i


def sampler(name, arm, budget):
    model = PAID_MODEL if budget == "k20" else MODEL
    return model + ";" + checkpoint(name, arm)["sampler"]


def checked(name, split, arm, budget, take=None, available=False):
    expected = sampler(name, arm, budget)
    for path, q, i in records(name, split, arm, budget, take):
        if available and not path.is_file():
            continue
        t = json.loads(path.read_bytes())
        audit.check_trial(t, split, "long", budget, name, q, i, model=expected)
        yield path, t, q


async def sample(args, cells, db):
    throttle = Throttle(args.concurrency, floor=1)
    runs, jobs = [], []
    for name, split, arm, b in cells:
        label = str(directory(split, arm, b).relative_to(RUNS_DIR))
        run = configured_run(label, split, SPECS["long"], sampler(name, arm, b), b, throttle)
        runs.append(run)
        billing.meter(run.llm, label, db, ceiling=CAP)
        cb = CODEBASES[name]
        repo = Repo(CODEBASE_DIR / name, cb.hidden)
        for path, q, i in islice(records(name, split, arm, b, args.take), args.skip, None):
            if not path.exists():
                jobs.append(run.trial(cb, repo, q, "nostudy", b, i, None))
    try:
        await complete(jobs, runs, db, args.panel)
    finally:
        for run in runs:
            await run.llm.client.close()


async def main(args):
    WORK.mkdir(exist_ok=True, parents=True)
    with closing(billing.ledger(WORK / "development.sqlite3")) as db:
        if args.task == "spend":
            billing.reconcile(db)
            print("Development USD incl. reserves, attempts, unresolved", billing.usage(db))
            return
        freeze()
        panel.verify()
        check_plans()
        if args.panel == "old" and "k20" in args.budgets:
            if args.arms != ["selected"] or not json.loads((DOC / "development.json").read_text())["check_old_k20"]:
                raise ValueError("The selection rules do not require more older-panel calls")
        cells = [(n, s, a, b) for s in PANELS[args.panel] for n in ADAPTERS for a in args.arms for b in args.budgets]
        if len(cells) != len(set(cells)):
            raise ValueError("Duplicate conditions")
        if args.task == "sample":
            await sample(args, cells, db)
            return
        pending, count = [], 0
        for n, s, a, b in cells:
            for path, t, q in checked(n, s, a, b, args.take, args.available):
                if args.task == "grade" and not audit.grade_path(path).exists():
                    pending.append((path, n, t["answer"], q))
                elif args.task != "audit":
                    audit.result(path, t, q)
                count += 1
        print(count, "verified", flush=True)
        if args.task == "grade":
            await audit.mark(pending, args.concurrency)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("sample", "audit", "grade", "verify", "spend"))
    p.add_argument("--panel", choices=PANELS, default="new")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--budgets", nargs="+", choices=ALL, default=ALL[:2])
    p.add_argument("--take", type=int)
    p.add_argument("--skip", type=int, default=0, help="Reserve a leading block per cell for a running pilot")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--available", action="store_true")
    args = p.parse_args()
    if args.skip and (args.task != "sample" or args.take or not 0 < args.skip < 150):
        p.error("Use --skip only when sampling the remainder of a batch")
    if not 1 <= args.concurrency <= 128 or (args.take is not None and not 1 <= args.take <= 150):
        p.error("Check concurrency and sample size")
    asyncio.run(main(args))
