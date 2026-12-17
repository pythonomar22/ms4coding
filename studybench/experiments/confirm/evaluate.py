"""Run named cells of the frozen comparison through the shared harness, with local trial provenance."""
import argparse
import asyncio
import json
import time
from contextlib import closing
from dataclasses import dataclass
from types import SimpleNamespace

from ... import agent
from ...config import CODEBASES, CODEBASE_DIR, EXAMS, HARNESS, MODEL, PAID_MODEL, RUNS_DIR
from ...llm import Throttle
from ...notebook import Notebook
from ...run import Run, write_json
from ...tools import Repo
from . import billing, panel
from .freeze import PANEL, WORK, freeze, rows
from .status import TRAIN, checkpoints

EXAMS["confirm"] = PANEL  # This process only.
SHORT = ("\n\nBe concise. You have no tools. Keep reasoning brief and leave space for a complete final "
         "answer. Aim for under 500 tokens of reasoning and 1,000 tokens of answer. Prioritize the "
         "requested checks and code. Skip preambles, repeated context, and optional alternatives.")
PREDICT = ("\n\nTreat the request as a forecasting exercise. Give your best concrete prediction for every "
           "requested case, including exact values, identifiers and the rules you expect. State one result "
           "per case even when uncertain. Label uncertain predictions as guesses. Include the requested "
           "program using your best estimates of the real APIs. Do not claim that you ran it.")


def brief_instruction(budget):
    return SHORT + (PREDICT if budget == "predict" else "")


@dataclass(frozen=True)
class Arm:
    trained: bool = False
    keys: str | None = None
    sheet: bool = False


ARMS = {"base": Arm(), "sheet": Arm(sheet=True), "long": Arm(True), "code": Arm(True, "code"),
        "book": Arm(True, "notes+questions"), "base-code": Arm(keys="code"),
        "base-book": Arm(keys="notes+questions")}
PLAIN = ("base", "sheet", "long")
SHORT_MODES = ("brief", "cap", "text", "predict")
TOOLS = ("base", "sheet", "code", "book", "long", "base-code", "base-book")
GRID = {"direct": PLAIN, **{mode: PLAIN for mode in SHORT_MODES}, "k5": TOOLS, "k20": TOOLS}


def folder(split, arm, budget):
    suffix = f"-{budget}" if budget in SHORT_MODES else ""
    return WORK / "evaluation" / split / f"{split}-{arm}{suffix}"


def notes(cb, spec):
    if spec.sheet:
        return json.loads((RUNS_DIR / f"dev-base-e90/cheatsheets/{cb}.json").read_text())["answer"]


def model_for(name, arm, budget):
    endpoint = PAID_MODEL if budget == "k20" else MODEL
    return endpoint + (";" + checkpoints(name)["sampler"] if ARMS[arm].trained else "")


def trial_file(split, arm, budget, cb, qid, i):
    condition = "cheatsheet" if ARMS[arm].sheet else "nostudy"
    b = "direct" if budget in SHORT_MODES else budget
    return folder(split, arm, budget) / "trials" / cb / condition / b / f"{qid}__r{i}.json"


def make_run(split, arm, budget, name, throttle, db):
    run_name = str(folder(split, arm, budget).relative_to(RUNS_DIR))
    run = configured_run(run_name, "dev" if split == "pilot" else split, ARMS[arm],
                         model_for(name, arm, budget), budget, throttle)
    billing.meter(run.llm, run_name, db, pilot=split == "pilot")
    return run


def configured_run(run_name, exam, spec, model, budget, throttle):
    args = SimpleNamespace(run=run_name, exam=exam,
            model=model, concurrency=1, effort=None, temperature=None, top_p=None,
            top_k=None, context=None, max_output=65536 if budget == "k20" else None, answerer=None,
            answerer_effort=None, opener=None, opener_quiet=False, notebook=spec.keys,
            notebook_first=int(bool(spec.keys)), notebook_scripted=False)
    run = Run(args)
    run.llm.throttle = throttle
    return run


async def text_start(llm, messages, cap=None):
    """Diagnostic only. Start the completion in the visible text channel and charge both prefix tokens."""
    from ...train import render
    prompt, parser = render.conversation(messages)
    start = [render.TOKENIZER.encode_special("message_model"), render.ANSWER]
    prompt += start
    if cap is None:
        cap = 3000 - (len(prompt) + 5) // 6
    if cap <= 0:
        raise ValueError("Prompt alone exceeds short budget")
    response, record = await llm._request(lambda: llm.client.completions.create(
        model=llm.model, prompt=prompt, max_tokens=cap, extra_body={"return_token_ids": True}))
    ids = list(response.choices[0].token_ids)
    if record["prompt_tokens"] != len(prompt) or len(ids) > cap or record["completion_tokens"] > cap:
        raise ValueError("Mismatched text-start budget")
    return render.reply(parser, start + ids), record, cap


async def short(run, cb, spec, q, i, budget, path, *, sheet=None):
    """Use the first uncapped brevity trial's exact prompt count to set the hard generation limit."""
    llm = run.llm
    if sheet is None:
        sheet = notes(cb.name, spec)
    messages = [{"role": "system", "content": agent.answer_prompt(cb, 0, sheet) + brief_instruction(budget)},
                {"role": "user", "content": q["question"]}]
    cap = None
    if budget == "cap":
        ref = path.parents[4].with_name(path.parents[4].name.removesuffix("-cap") + "-brief")
        measured = json.loads((ref / path.relative_to(path.parents[4])).with_name(q["id"] + "__r0.json").read_text())
        if messages != measured["messages"][:2] or measured["model"] != llm.model:
            raise ValueError("Mismatched brevity prompt or model")
        cap = 3000 - (measured["input_tokens"] + 5) // 6
        if cap < 1:
            raise ValueError("Prompt alone exceeds short budget")
    async with llm.throttle:
        start = time.monotonic()
        if budget in ("text", "predict"):
            message, call, cap = await text_start(llm, messages)
        else:
            message, call = await llm.chat(messages, max_tokens=cap)
    if budget == "cap" and (call["prompt_tokens"] != measured["input_tokens"] or call["completion_tokens"] > cap):
        raise ValueError("Short budget not respected by endpoint")
    result = agent._result(message, messages + [message], [call], 0, 0)
    write_json(path, {"codebase": cb.name, "commit": cb.commit, "question_id": q["id"], "topic": q["topic"],
                  "condition": "cheatsheet" if sheet else "nostudy", "budget": "direct", "max_tool_calls": 0,
                  "rollout": i, "model": llm.model, "context": llm.context, "max_output": cap,
                  "exam": run.args.exam, "harness": HARNESS, "brief": budget,
                  "seconds": round(time.monotonic() - start, 1), **result}, exclusive=True)


async def complete(jobs, clients, db, label="evaluation"):
    """Finish the batch even if one request fails. A rerun only fills missing trials."""
    print(label, len(jobs), "new trials", flush=True)
    start = time.monotonic()
    failures = 0
    for i, task in enumerate(asyncio.as_completed(jobs), 1):
        try:
            await task
        except Exception as err:
            failures += 1
            print("failed", type(err).__name__, flush=True)
        if i % 40 == 0 or i == len(jobs):
            print(label, i, "/", len(jobs), "elapsed", round(time.monotonic() - start),
                  "failed", failures + sum(c.failed for c in clients), "USD", billing.usage(db), flush=True)
    if failures or any(c.failed for c in clients):
        raise RuntimeError(f"Trials failed at {label}. Resolve before proceeding.")


async def generate(args, db):
    split = "pilot" if args.pilot else "confirm"
    if not args.pilot:
        panel.verify()
    throttle = Throttle(args.concurrency, floor=1)
    repos, clients = {}, {}
    for budget in args.budgets:
        jobs = []
        for name in TRAIN:
            cb = CODEBASES[name]
            root = EXAMS["dev" if args.pilot else split]
            questions = list(rows(root / f"{name}.jsonl"))[:args.limit]
            for arm in args.arms or GRID[budget]:
                if arm not in GRID[budget]:
                    raise ValueError(f"Unknown cell {arm}/{budget}")
                spec = ARMS[arm]
                key = (name, spec.keys)
                if key not in repos:
                    kinds = () if spec.keys == "code" else ("notes", "questions")
                    repos[key] = Repo(CODEBASE_DIR / name, cb.hidden, Notebook.of(name, kinds) if spec.keys else None)
                repo = repos[key]
                run = clients[name, arm, budget] = make_run(split, arm, budget, name, throttle, db)
                sheet = asyncio.create_task(asyncio.sleep(0, result=notes(name, spec))) if spec.sheet else None
                for i in range(args.rollouts):
                    for q in questions:
                        path = trial_file(split, arm, budget, name, q["id"], i)
                        if path.exists():
                            continue
                        if budget in SHORT_MODES:
                            task = short(run, cb, spec, q, i, budget, path)
                        else:
                            task = run.trial(cb, repo, q, "cheatsheet" if spec.sheet else "nostudy", budget, i, sheet)
                        jobs.append(((i, q["id"], arm), task))
        await complete([t for _, t in sorted(jobs)], clients.values(), db, f"{split} {budget}")
    for c in clients.values():
        await c.llm.client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budgets", nargs="+", choices=GRID, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--pilot", action="store_true", help="old set A, for calibration only")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--rollouts", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--concurrency", type=int, default=48)
    args = p.parse_args()
    if args.pilot and (args.limit > 10 or args.rollouts != 1):
        p.error("Pilot uses at most ten old questions each and one trial")
    if not 1 <= args.concurrency <= 128 or not 1 <= args.limit <= 50:
        p.error("Invalid concurrency or limit")
    freeze()
    with closing(billing.ledger()) as db:
        asyncio.run(generate(args, db))


if __name__ == "__main__":
    main()
