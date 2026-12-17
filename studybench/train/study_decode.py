"""A study step that touches no weights: the studied system chooses the temperature it answers at.

usage: python -m studybench.train.study_decode <codebase> --label NAME [--model tinker://<sampler>]
           [--cheatsheet FILE] [--round 4] [--questions 150] [--temperatures 1.0,0.6,0.3] [--budgets 0,5]
           [--effort 200] [--concurrency 48] [--seed 0]
       python -m studybench.train.study_decode <codebase> --label NAME --report
-> runs/study/<codebase>/decode-<label>.jsonl (resumable; one row an answer: {"id", "budget", "temperature",
   "score", "cost", "cut", "empty"}) and, printed, each budget's judged score @ cost by temperature with the pair of
   temperatures (closed book, with tools) of the highest expertise by the system's own judging

Exploratory analysis (2026-12-07). The
paper defines the system as (M, C, H, A, N, T), the harness H "such as ReAct, RLM, and inference policies", and a
study procedure as "any modification that the agentic system applies to any component of itself before
evaluation, using D without prior knowledge of the test". The temperature a system samples at is an inference
policy. Measured on the development sets (12-06): a recitation adapter loses 7-9 points at both budgets to the
draw at the default 1.0; whatever reasons at length (the unstudied model, the cheatsheet arm, the adapter after
distillation with tools) loops below it and loses far more; so one temperature for all is wrong for someone, and
one chosen by us on the development sets is a choice the system did not make. Here the system makes it, from the
corpus alone: it answers practice questions it has not studied (a round kept out of every stage) at each
temperature of a small grid, closed book and with tools; Inkling scores every answer against the question's
rubric as the exam's are scored (exam_rl.judged); and the pair of temperatures is taken whose two points (judged
score @ measured cost, the cost counting every answer that ran on to the window's end) have the highest expertise
(studybench.expertise). A tie goes to the higher temperature, the model's default. The same step can be given to
any system, the cheatsheet arm and the unstudied model too (`--cheatsheet`, no `--model`): what it leaves them
at is part of what it shows. Nothing but Inkling 2 Mini answers or judges anything.
"""
import argparse
import asyncio
import collections
import itertools
import json
import random
import statistics

import tinker
from dotenv import load_dotenv

from .. import notebook
from ..agent import scripted
from ..config import MODEL, ROOT
from ..expertise import expertise
from . import episode, exam_rl, study_exam


def points(rows: list[dict]) -> dict[tuple[int, float], tuple[float, float, int, int]]:
    """(budget, temperature) -> (mean cost, mean judged score in points, answers, answers cut or empty). An answer
    that was never written scores zero; one the judge could not score is left out."""
    cells = collections.defaultdict(list)
    for r in rows:
        if r["empty"] or r["score"] is not None:
            cells[r["budget"], r["temperature"]].append(r)
    return {k: (statistics.fmean(r["cost"] for r in v), 100 * statistics.fmean(r["score"] or 0 for r in v), len(v),
                sum(r["cut"] or r["empty"] for r in v)) for k, v in cells.items()}


def choice(rows: list[dict]) -> tuple[dict[int, float], float]:
    """({budget: temperature}, expertise): the temperatures, one a budget, whose points have the highest expertise
    by the system's own judging; of equals, the higher temperatures."""
    got = points(rows)
    budgets = sorted({b for b, _ in got})
    grids = [sorted((t for b, t in got if b == budget), reverse=True) for budget in budgets]
    best = max(itertools.product(*grids), key=lambda ts: (round(expertise([got[b, t][:2] for b, t in zip(budgets, ts)]), 6), ts))
    return dict(zip(budgets, best)), expertise([got[b, t][:2] for b, t in zip(budgets, best)])


def report(rows: list[dict]) -> str:
    got = points(rows)
    lines = [f"  {'closed book' if b == 0 else f'{b} calls'}, temperature {t}: {s:.1f} @ {c:,.0f} ({n} answers, {bad} cut or empty)"
             for (b, t), (c, s, n, bad) in sorted(got.items(), key=lambda kv: (kv[0][0], -kv[0][1]))]
    picked, e = choice(rows)
    default = {b: max(t for bb, t in got if bb == b) for b in picked}
    e0 = expertise([got[b, t][:2] for b, t in default.items()])
    return "\n".join(lines + [f"  chosen: {picked} (expertise by its own judging {e:.1f}; at {default}: {e0:.1f})"])


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    folder = study_exam.OUT / a.codebase
    path = folder / f"decode-{a.label}.jsonl"
    if a.report:
        print(report(list(map(json.loads, open(path)))))
        return
    studied = {json.loads(line)["id"] for label in filter(None, a.exclude.split(","))
               for line in open(folder / f"taught-{label}.jsonl")}  # (questions a stage's taught rows were played on)
    pool = [q for q in map(json.loads, open(folder / "questions.jsonl"))
            if q.get("round", 1) == a.round and q["id"] not in studied]
    pool = random.Random(a.seed).sample(pool, min(a.questions, len(pool)))
    temperatures, budgets = [float(t) for t in a.temperatures.split(",")], [int(b) for b in a.budgets.split(",")]
    cheatsheet = open(a.cheatsheet).read() if a.cheatsheet else None
    book = notebook.Notebook.of(a.codebase) if a.notebook else None
    done = {(r["id"], r["budget"], r["temperature"]) for r in map(json.loads, open(path))} if path.exists() else set()
    service = tinker.ServiceClient()
    system = await (service.create_sampling_client(model_path=a.model, base_model=MODEL) if a.model else
                    service.create_sampling_client(base_model=MODEL))
    marker = await service.create_sampling_client(base_model=MODEL)
    answering, judging = asyncio.Semaphore(a.concurrency * 5 // 8), asyncio.Semaphore(a.concurrency * 3 // 8)

    async def one(i: int, q: dict, budget: int, temperature: float) -> None:
        seed = 49_979_687 * a.seed + 7919 * i + 13 * budget + int(100 * temperature)
        # with the notebook: a tool-budget answer opens on the scripted search, the question's own text not among the keys
        seen = dict(notebook=book, without=(q["id"],), first_turn=scripted(notebook.NAME)) if book is not None and budget else {}
        async with answering:
            ep = await episode.play(system, a.codebase, q["question"], budget, 60_000, 65_536, temperature=temperature,
                                    cheatsheet=cheatsheet, seed=seed, record_api_errors=True, **seen)
        empty, score = not ep.answer.strip(), None
        if not empty:
            async with judging:
                score = await exam_rl.judged(marker, a.codebase, q, ep.answer, a.effort, seed)
        with open(path, "a") as f:
            f.write(json.dumps({"id": q["id"], "budget": budget, "temperature": temperature, "score": score,
                                "cost": ep.cost, "cut": ep.truncated, "empty": empty, "calls": ep.tool_calls}) + "\n")

    await asyncio.gather(*(one(i, q, b, t) for i, q in enumerate(pool) for b in budgets for t in temperatures
                           if (q["id"], b, t) not in done))
    print(f"DECODE-DONE {a.label}\n" + report(list(map(json.loads, open(path)))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--label", required=True)
    p.add_argument("--model", default="", help="the studied system's sampler checkpoint (none: the unstudied model)")
    p.add_argument("--cheatsheet", default="", help="a cheatsheet file put in the prompt as the exam puts it")
    p.add_argument("--round", type=int, default=4, help="the writing of the practice exam kept out of every stage")
    p.add_argument("--questions", type=int, default=150)
    p.add_argument("--exclude", default="", help="labels of taught files whose questions are left out of the round "
                   "(where the unstudied questions are what is left of a round the teacher's rows were played on)")
    p.add_argument("--temperatures", default="1.0,0.6,0.3")
    p.add_argument("--budgets", default="0,5", help="tool budgets answered under (0: closed book)")
    p.add_argument("--effort", type=int, default=200, help="the judge's reasoning effort in thousandths")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--notebook", action="store_true", help="tool-budget answers are sat as run.py --notebook "
                   "--notebook-first sits them (the scripted search first, the question left out of the keys)")
    p.add_argument("--report", action="store_true", help="print the table and the choice from the rows already there")
    asyncio.run(main(p.parse_args()))
