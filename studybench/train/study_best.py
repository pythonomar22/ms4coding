"""Select the highest-scoring student answer to each question using Inkling as the grader.

usage: python -m studybench.train.study_best <codebase> --model tinker://<sampler> --label NAME [--rounds 3,5,6]
           [--exclude taught-base] [--questions 1200] [--samples 5] [--budgets 0] [--window 65536] [--effort 200]
           [--concurrency 32] [--seed 0]
-> runs/study/<codebase>/best-<label>.jsonl (resumable), one row an answer: {"id", "budget", "sample", "score",
   "kept", "ran", "why", "cost", "calls", "messages"} (`sft --best <label>` studies `chosen`'s rows as
   `exam-best`; with `--best-runs`, only answers whose program ran)

Why (2026-12-07): Inkling uses the exam rubric. Every rollout is scored
against the question's rubric as exam answers are, nothing hand-made in the reward. As a policy gradient from the
terse adapter it made answers cheaper and no more accurate (40 small updates, 12-04). Here it is taken as one
supervised step at a dose a study stage has: the student answers each unstudied practice question several times at
the exam's own sampling, Inkling scores every answer by the question's rubric (exam_rl.judged: the exam's grader
prompt, the question's points as claims, its deciding lines as evidence), and the student studies the answer
ranked first where the judging separates it from the rest. Measured on development answers under the judge of
record (12-04, 12-05): the answer Inkling ranks first of five scores 37.5 where any one scores 29.4 closed book,
and 79.0 against 68.7 at five calls for the adapter that reasons at length.

An answer is eligible when the episode ended with one (not cut, not failed) whose program keeps the practice
rules (study_exam.fault: the gate every studied answer passes; no part of the reward) and when it is `fit`
(study_steady.fit: no loop, no talk of the budget, no failed call). Of a question's eligible answers the one
scored highest is studied when at least FEW were scored, no other shares its score, and it stands SPREAD over the
one scored lowest: where the judging does not separate them there is nothing to choose. (The first rule, a lead
of 0.10 over the question's mean, was changed after the audit of 12-07: of twelve first-ranked answers read
against the source eight were truly better than the last-ranked and four about equal, and the four were the ones
with a gap under 0.40 or a tie at the top.) The whole conversation is studied, as the student had it.

`chosen(rows, runs=True)` (12-07, after the audit of the closed-book rows): the judging reads and does not run,
and of 672 first-ranked closed-book answers 5% had a program that runs (the rest call names and signatures that
are not there), so those rows were not studied. With `runs`, an answer is eligible only when its program imports
the repository's code and runs clean in the sandbox (the bar every program the recipe studies has passed; an
interpreter's signal, not the judge's), and of those the first-ranked is studied when it scores no less than the
question's mean over all its scored answers. Closed book too few programs run for this; with tools the student
reads the signatures it calls.
`--window` and `chosen(rows, runs=True, final=True)` (12-10, the long budget): at twenty calls the recipe's adapter
has as much of the deciding code on screen as the unstudied model (95% of the development questions' spans against
96%) and scores 5 points less, 4 of them where the two saw as much; its answers are a quarter shorter and the
judge of record's words on the claims it loses are of things left out three times in four. So the turn to teach is
the answer after a long search, and the reward the one above: the answer the judging ranks first among those whose
program ran. With `final` a row is fit by its last turn alone (no line said over and over, no talk of the budget,
no trick: a thinking's length and a search call that failed are not held against it), and what is studied is that
turn, thinking and answer, with the search before it as context that is not trained (`examples(row, final=True)`).
A 20-call conversation does not fit the free id's window: `--window 1000000` with the paid id.
Nothing but Inkling 2 Mini writes or judges anything.
"""
import argparse
import asyncio
import collections
import json
import random
import statistics

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..tools import SCHEMAS
from . import episode, exam_rl, study_exam, study_search, study_steady

SPREAD = 0.40  # the first-ranked answer's lead over the question's last-ranked (scores 0 to 1) for it to be studied
FEW = 3        # scored answers a question needs for the ranking to mean something


def unfit_final(row: dict) -> str:
    """Why a row's last turn is not studied ('' when it is): a line said over and over, talk of the budget, a trick."""
    last = [m for m in row["messages"] if m["role"] == "assistant"][-1]
    said = (last.get("reasoning_content") or "") + "\n" + (last.get("content") or "")
    lines = collections.Counter(line.strip() for line in said.splitlines() if len(line.strip()) > 12)
    if lines and max(lines.values()) >= study_steady.REPEATS:
        return "a line said five times over"
    if study_search.BUDGET.search(said):
        return "talk of the budget"
    if study_steady.TRICK.search(said):
        return "a trick the practice rules forbid"
    return ""


def chosen(rows: list[dict], runs: bool = False, final: bool = False) -> list[dict]:
    """Of each question and budget, the eligible answer scored highest, where it is alone at the top and SPREAD
    over the lowest; with `runs`, the highest of those whose program ran, where it scores no less than the mean
    of all the scored. `final`: a row is fit by its last turn alone (unfit_final)."""
    groups = collections.defaultdict(list)
    for r in rows:
        if r["kept"] and r["score"] is not None and not (unfit_final(r) if final else study_steady.fit(r)):
            groups[r["id"], r["budget"]].append(r)
    out = []
    for group in groups.values():
        able = [r for r in group if r.get("ran")] if runs else group
        if len(group) < FEW or not able:
            continue
        top = max(able, key=lambda r: (r["score"], -r["sample"]))
        scores = sorted(r["score"] for r in group)
        if (top["score"] >= statistics.fmean(scores) - 1e-9 if runs else
                scores[-1] - scores[-2] > 1e-9 and scores[-1] - scores[0] >= SPREAD - 1e-9):
            out.append(top)
    return out


def examples(row: dict, final: bool = False) -> list[tuple[list[dict], list | None]]:
    """(messages, tool declarations) of a chosen row: the conversation as the student had it. `final`: only its
    last turn is trained (thinking and answer), every earlier turn of the student's being context (`given`), and
    it is rendered as the exam renders its last call, with no tool declarations."""
    if not final:
        return [(row["messages"], SCHEMAS if row["budget"] else None)]
    messages = [dict(m) for m in row["messages"]]
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(turns) > 1:
        messages[turns[-2]]["given"] = True  # (render.sft: nothing up to the last given turn carries loss)
    return [(messages, None)]


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    rounds, budgets = {int(r) for r in a.rounds.split(",")}, [int(b) for b in a.budgets.split(",")]
    folder = study_exam.OUT / a.codebase
    seen = {json.loads(line)["id"] for label in filter(None, a.exclude.split(",")) for line in open(folder / f"{label}.jsonl")}
    pool = [q for q in map(json.loads, open(folder / "questions.jsonl"))
            if q.get("round", 1) in rounds and q["id"] not in seen]
    pool = random.Random(a.seed).sample(pool, min(a.questions, len(pool)))
    path = folder / f"best-{a.label}.jsonl"
    done = {(r["id"], r["budget"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    service = tinker.ServiceClient()
    student = await service.create_sampling_client(model_path=a.model, base_model=a.base_model)
    marker = await service.create_sampling_client(base_model=a.base_model)
    # (answering and judging each have their own share of the concurrency: on one gate the judging queues behind
    # every answer still to be written, and no row is saved until the last answer is in)
    gate, judging, cpu = asyncio.Semaphore(a.concurrency * 5 // 8), asyncio.Semaphore(a.concurrency * 3 // 8), asyncio.Semaphore(6)

    async def one(i: int, q: dict, budget: int, k: int) -> None:
        seed = 49_979_687 * a.seed + 7919 * i + 101 * k + budget
        async with gate:
            ep = await episode.play(student, a.codebase, q["question"], budget, 40_000 if budget else 16_000, a.window,
                                    seed=seed, record_api_errors=True)
        why = ("the episode failed" if ep.failed else "no answer" if not ep.answer.strip() else
               "an answer cut at the limit" if ep.truncated else "")
        fault = None
        if not why:
            async with cpu:
                fault = await study_exam.fault(a.codebase, ep.answer)
            why = "" if fault == "" or fault.startswith("exit") else "the program breaks a practice rule: " + fault.split("\n")[0][:120]
        score = None
        if not why:
            async with judging:
                score = await exam_rl.judged(marker, a.codebase, q, ep.answer, a.effort, seed)
        with open(path, "a") as f:
            f.write(json.dumps({"id": q["id"], "budget": budget, "sample": k, "score": score, "kept": not why, "ran": fault == "", "why": why,
                                "cost": ep.cost, "calls": ep.tool_calls, "messages": ep.messages}) + "\n")

    await asyncio.gather(*(one(i, q, b, k) for i, q in enumerate(pool) for b in budgets for k in range(a.samples)
                           if (q["id"], b, k) not in done))
    rows = list(map(json.loads, open(path)))
    print(f"BEST-DONE {a.label}: {len(rows)} answers, {sum(r['score'] is not None for r in rows)} scored, "
          f"{len(chosen(rows))} chosen", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--model", required=True, help="the student's sampler checkpoint (tinker://...)")
    p.add_argument("--label", required=True)
    p.add_argument("--rounds", default="3,5,6", help="writings of the practice exam the student has not studied")
    p.add_argument("--exclude", default="", help="files of rows whose questions an earlier stage studied, e.g. taught-base")
    p.add_argument("--questions", type=int, default=1200)
    p.add_argument("--samples", type=int, default=5, help="answers a question and budget")
    p.add_argument("--budgets", default="0", help="tool budgets answered under (0: closed book)")
    p.add_argument("--effort", type=int, default=200, help="the judge's reasoning effort in thousandths (0.2 orders "
                   "answers as well as 0.9 at a fifth of the tokens: judge_check, 12-04)")
    p.add_argument("--base-model", default=MODEL, help="the model id sampled under (the free one by default)")
    p.add_argument("--window", type=int, default=65_536, help="the context window the episodes are played in (the "
                   "free id's by default; a 20-call budget needs the paid id and 1000000)")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    asyncio.run(main(p.parse_args()))
