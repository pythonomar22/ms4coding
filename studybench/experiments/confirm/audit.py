"""Verify exact test inputs and observed sampler identities before sending any final answer to Terra."""
import argparse
import asyncio
import json
from collections import Counter
from functools import lru_cache

from ... import agent
from ...config import CODEBASES, EXAMS, HARNESS, tool_calls
from ...grade import grade, parse, scored
from ...judges import JudgeError, codex, judge_dirname
from ...notebook import NAME, Notebook
from ...run import write_json
from ...tools import clip
from .evaluate import ARMS, GRID, SHORT_MODES, brief_instruction, folder, model_for, notes, trial_file
from .freeze import WORK, digest, freeze, rows
from .panel import verify
from .status import JUDGE, TRAIN


@lru_cache(maxsize=4)
def index(name, keys):
    return Notebook.of(name, () if keys == "code" else ("notes", "questions"))


@lru_cache(maxsize=1024)
def first(name, keys, question):
    return clip(index(name, keys).search(question=question))


def check_trial(t, split, arm, budget, name, q, i, *, model=None, sheet=None):
    spec = ARMS[arm]
    short = budget in SHORT_MODES
    b = "direct" if short else budget
    cb = CODEBASES[name]
    expected = dict(codebase=name, commit=cb.commit, question_id=q["id"], topic=q["topic"], rollout=i,
                    condition="cheatsheet" if spec.sheet else "nostudy", budget=b, max_tool_calls=tool_calls(b),
                    model=model or model_for(name, arm, budget), exam="dev" if split == "pilot" else split, harness=HARNESS,
                    context=1000000 if b == "k20" else 65536, notebook=spec.keys, opener=None, answerer=None,
                    effort=None, temperature=None, top_p=None, top_k=None, brief=budget if short else None)
    cap = 3000 - (t["input_tokens"] + 5) // 6 if budget in ("cap", "text", "predict") else 65536 if b == "k20" else None
    expected["max_output"] = cap
    messages, calls = t["messages"], t["calls"]
    prompt = agent.answer_prompt(cb, tool_calls(b), sheet if sheet is not None else notes(name, spec), bool(spec.keys))
    if short:
        prompt += brief_instruction(budget)
    errors = [k for k, v in expected.items() if t.get(k) != v]
    if (errors or messages[:2] != [{"role": "system", "content": prompt}, {"role": "user", "content": q["question"]}]
            or messages[-1]["role"] != "assistant" or messages[-1]["content"] != t["answer"]
            or bool(t.get("notebook_scripted")) or (t.get("notebook_first") or 0) != int(bool(spec.keys))
            or not 0 <= t["tool_calls"] <= tool_calls(b) or not len(calls) == t["model_calls"] > 0
            or any(t[k] != sum(c[v] for c in calls) for k, v in
                   (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                    ("cached_tokens", "cached_tokens")))
            or (cap and any(c["completion_tokens"] > cap for c in calls))):
        raise ValueError(f"Bad metadata or transcript {arm}/{budget} {q['id']} r{i} {errors}")
    if spec.keys and (messages[2] != agent.scripted(NAME)
                      or messages[3] != {"role": "tool", "tool_call_id": "scripted_0",
                                         "content": first(name, spec.keys, q["question"])}):
        raise ValueError(f"Wrong first retrieval for {arm} {q['id']}")


def grade_path(path):
    root = path.parents[4]
    return root / "grades" / judge_dirname(JUDGE) / path.relative_to(root / "trials")


def verify_grade(g, q, answer):
    if any(c.get("commands") for c in g["calls"]):
        raise ValueError(f"Unexpected tool use grading {q['id']}")
    if answer.strip():
        if not parse(json.dumps(g), q["rubric"]) or scored(g["claims"], q["rubric"]) != g["score"]:
            raise ValueError(f"Bad grade {q['id']}")
    elif g["score"] != 0 or g["claims"]:
        raise ValueError(f"Invalid empty grade {q['id']}")


def result(path, t, q):
    g = json.loads(grade_path(path).read_text())
    # Only the original calibration files predate per-answer digests.
    if not path.is_relative_to(WORK / "evaluation/pilot") and g.get("answer_hash") != digest(t["answer"]):
        raise ValueError(f"Answer changed after grading {path}")
    if g["judge"] != JUDGE:
        raise ValueError(f"Grade provenance mismatch {path}")
    verify_grade(g, q, t["answer"])
    return g


def trials(split, arm, budget, limit=50, repeats=3, available=False):
    for name in TRAIN:
        root = EXAMS["dev" if split == "pilot" else split]
        questions = list(rows(root / f"{name}.jsonl"))[:limit]
        if len(questions) != limit:
            raise ValueError(f"Missing questions for {name}")
        for q in questions:
            for i in range(repeats):
                path = trial_file(split, arm, budget, name, q["id"], i)
                if available and not path.is_file():
                    continue
                t = json.loads(path.read_text())
                check_trial(t, split, arm, budget, name, q, i)
                yield path, t, q


class Terra:
    """Same subscription grader as the shared harness. Bound timeouts and retry transport failures."""
    def __init__(self, concurrency):
        self.slots = asyncio.Semaphore(concurrency)

    async def ask(self, prompt, schema):
        async with self.slots:
            for attempt in range(3):
                try:
                    return await codex(prompt, schema, JUDGE.split(":")[1], timeout=180)
                except JudgeError as exc:
                    if attempt == 2 or "usage limit" in str(exc).lower():
                        raise
                    await asyncio.sleep(5)


async def mark(pending, concurrency):
    judge = Terra(concurrency)

    async def one(path, name, answer, q):
        g = await grade(judge, CODEBASES[name], q, answer)
        write_json(grade_path(path), {"judge": JUDGE, "answer_hash": digest(answer), **g}, exclusive=True)
        result(path, {"answer": answer, "exam": "confirm"}, q)

    print(len(pending), "new answers to grade", flush=True)
    for i, finished in enumerate(asyncio.as_completed([one(*item) for item in pending]), 1):
        await finished
        if i % 100 == 0 or i == len(pending):
            print(i, "/", len(pending), "graded", flush=True)


async def repeat_marks(concurrency):
    """One independent regrade per question for each arm of the main contrast. Never replace original grades."""
    judge = Terra(concurrency)
    dest = WORK / "repeat.jsonl"
    done = {(r["arm"], r["id"]) for r in rows(dest)}

    async def one(arm, t, q):
        fresh = await grade(judge, CODEBASES[t["codebase"]], q, t["answer"])
        with dest.open("a") as f:
            f.write(json.dumps({"arm": arm, "id": q["id"], "answer_hash": digest(t["answer"]),
                                "judge": JUDGE, **fresh}) + "\n")

    tasks = []
    for arm in ("book", "code"):
        for path, t, q in trials("confirm", arm, "k5", repeats=1):
            result(path, t, q)
            if (arm, q["id"]) not in done:
                tasks.append(one(arm, t, q))
    await asyncio.gather(*tasks)
    print(len(tasks), "repeated checks")


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budgets", nargs="+", choices=GRID)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--grade", action="store_true")
    p.add_argument("--available", action="store_true", help="Audit the completed subset while sampling continues")
    p.add_argument("--concurrency", type=int, default=24)
    args = p.parse_args()
    if args.repeat == bool(args.budgets) or args.repeat and args.pilot:
        p.error("Specify --budgets or --repeat on the locked panel")
    split = "pilot" if args.pilot else "confirm"
    freeze()
    if not args.pilot:
        verify()
    if args.repeat:
        return await repeat_marks(args.concurrency)
    pending = []
    for budget in args.budgets:
        for arm in args.arms or GRID[budget]:
            if arm not in GRID[budget]:
                raise ValueError(f"Unknown cell {arm}/{budget}")
            totals = Counter()
            selected = set()
            for path, t, q in trials(split, arm, budget, args.limit, args.rollouts, args.available):
                selected.add(path)
                if args.grade:
                    if grade_path(path).exists():
                        result(path, t, q)
                    else:
                        pending.append((path, t["codebase"], t["answer"], q))
                totals.update(empty=int(not t["answer"].strip()), length=int(t["calls"][-1]["finish_reason"] == "length"),
                              cost=t["input_tokens"] / 6 + t["output_tokens"])
            print(split, arm, budget, len(selected), "verified", "cost", round(totals["cost"]/max(1, len(selected))),
                  "empty", totals["empty"], "length", totals["length"], flush=True)
            if not args.available:
                run = folder(split, arm, budget)
                target = "direct" if budget in SHORT_MODES else budget
                if selected != set((run / "trials").glob(f"*/*/{target}/*.json")):
                    raise ValueError("Extra trials in grading scope")
    if args.grade:
        await mark(pending, args.concurrency)


if __name__ == "__main__":
    asyncio.run(main())
