"""Closed-book pretest, then transfer to disjoint inputs on the diagnostic files."""
import argparse
import asyncio
import json
import re

from ...config import MODEL, RUNS_DIR
from ...llm import LLM, Throttle
from ...practice.contracts import canon
from ...practice.corpus import CORPORA
from .exercise import get, misconception
from .freeze import freeze
from .source import ADAPTERS, OUT, append, checkout, context, frame, order, rows
from .validate import checked, identity
from .verify import scalar

ARMS = ("none", "single", "ordinary", "selected", "source")
REPEATS = 3
SYSTEM = ("You are an offline program simulator. The caller passes your entire final answer to a JSON parser. "
          "Return only the requested JSON array. No Markdown or commentary.")
FINAL = ("You are a software engineer predicting exactly what happens when code runs. "
         "You have no tools. Finish with the requested JSON array on its own line.")
FLAT = ("format", "main")
LABEL = re.compile(r"^(?:json(?: array)?|final(?: answer| line)?|answer|predictions|output|results?):\s*", re.I)


def messages(phase, prompt):
    question = {"role": "user", "content": prompt}
    if phase == "smoke":
        return [question]
    return [{"role": "system", "content": FINAL if phase in FLAT else SYSTEM}, question]


def prompt_key(phase, prompt):
    return order(prompt if phase == "smoke" else canon(messages(phase, prompt)))


def sampler(name):
    path = RUNS_DIR / "train" / ADAPTERS[name] / name / "checkpoints.jsonl"
    return MODEL + ";" + list(rows(path))[-1]["sampler"]


def read_answer(text, pretest, phase="main"):
    flat = phase in FLAT
    if flat:
        # Read the last line only. Never look for a better prediction earlier in a response.
        last = text.strip().removesuffix("```").strip().split("\n")[-1].strip()
        text = LABEL.sub("", last)
    try:
        predictions = json.loads(text)
    except (ValueError, TypeError):
        return None
    if flat and pretest and isinstance(predictions, list) and len(predictions) == 4:
        predictions = [predictions[:2], predictions[2:]]
    elif flat and pretest:
        return None
    if not isinstance(predictions, list) or len(predictions) != 2:
        return None
    for pair in predictions if pretest else [predictions]:
        if not isinstance(pair, list) or len(pair) != 2 or not all(map(scalar, pair)):
            return None
    return predictions


def question(name, row, arm, i, source_text=None, phase="main"):
    program = row["program"]
    title = CORPORA[name].title
    if phase in FLAT and arm == "pretest":
        cases = [dict(value=x) for pair in row["practice"] for x in get(row, pair, "values")]
        return f"""I need to predict the return values of four independent calls in {title}.
Use the real repository behavior. Each call to solve starts from fresh state. The code is

{program}

Here are the four arguments in order, one per call.
{chr(10).join(map(canon, cases))}

Give your best predictions even when uncertain. You may briefly explain. End with one line
containing a JSON array of exactly four scalar return values in order. No code fences."""
    if arm == "pretest":
        values = [get(row, p, "values") for p in row["practice"]]
        return f"""Predict the exact runtime results of this program using {title}. You cannot look up
the source or run code. For each value x call solve with {{"value": x}} in fresh state. Use the
repository's real behavior. Guess when uncertain. Reply with JSON only, an array of two arrays,
each containing the two returned scalars in the input order. No prose or code fences.

{program}

The two groups of inputs are {canon(values)}."""

    material = ""
    if arm == "source":
        material = "\n\nRelevant source from the repository\n" + source_text
    elif arm in ("selected", "ordinary", "single"):
        j = row["ordinary"] if arm == "ordinary" else row["selected"]
        pair = row["practice"][j]
        if arm == "single":
            pair = [pair[row["member"]]]
        cases = [dict(value=row["values"][k], result=row["outputs"][k]) for k in pair]
        material = "\n\nPreviously observed calls on other inputs\n" + canon(cases)

    inputs = [dict(value=x) for x in get(row, row["reserved"][i], "values")]
    if phase in FLAT:
        return f"""What will this program in {title} return for these two calls? Use the real implementation.
The two calls start independently in fresh state.

{program}{material}

First call argument  {canon(inputs[0])}
Second call argument  {canon(inputs[1])}

Give your best predictions even when uncertain. You may briefly explain. End with one line
containing a JSON array of exactly two scalar return values in order. No code fences."""
    return f"""A developer runs this program against {title}. Two calls start independently in fresh state.
Work out what solve returns in each case. You have no tools. Give your best prediction even if uncertain.
The entire answer must be one JSON array of exactly two scalar return values in order. Omit explanation
and formatting.

{program}{material}

First call argument  {canon(inputs[0])}
Second call argument  {canon(inputs[1])}"""


def jobs(name, phase, stage):
    root = OUT / name
    model = sampler(name)
    catalog = {r["id"]: r for r in frame(name)}
    decisions = list(checked(name, "pilot" if phase == "format" else phase))
    pretests = {r["id"]: r for r in rows(root / f"{phase}-pretest.jsonl")}
    for row in decisions:
        key = row["id"]
        if stage == "pretest":
            yield row, "pretest", 0, 0, question(name, row, "pretest", 0, phase=phase)
            continue
        test = pretests[key]
        if (test["model"] != model or test["decision"] != identity(row)
                or test["prompt"] != prompt_key(phase, question(name, row, "pretest", 0, phase=phase))):
            raise ValueError("Pretest provenance mismatch")
        guesses = read_answer(test["answer"], True, phase)
        selected = misconception(row, guesses)
        if selected is None or (phase == "main" and row["partition"] != "diagnostic"):
            continue
        enriched = {**row, "selected": selected}
        source_text = context(name, catalog[key])
        for pair in range(2):
            for arm in ARMS:
                prompt = question(name, enriched, arm, pair, source_text, phase)
                for rep in range(REPEATS if phase == "main" else 1):
                    yield enriched, arm, pair, rep, prompt


def key(record):
    return record["id"], record["arm"], record["pair"], record["repeat"]


async def generate(args):
    name, phase, stage = args.name, args.phase, args.stage
    if phase == "main":
        freeze()
    log = OUT / name / f"{phase}-{stage}.jsonl"
    llm = LLM(sampler(name), Throttle(args.concurrency, floor=1))
    done = {key(r) for r in rows(log)}
    effort = .99 if stage == "pretest" else None

    async def one(row, arm, pair, rep, prompt):
        options = {"reasoning_effort": effort} if effort is not None else {}
        async with llm.throttle:
            msg, usage = await llm.chat(messages(phase, prompt), **options)
        append(log, dict(id=row["id"], arm=arm, pair=pair, repeat=rep, prompt=prompt_key(phase, prompt),
                         decision=identity(row), model=llm.model, effort=effort,
                         answer=msg["content"] or "", **usage))

    work = [job for job in jobs(name, phase, stage) if (job[0]["id"], *job[1:4]) not in done]
    work.sort(key=lambda x: order(str((x[0]["id"], *x[1:4]))))
    print(name, phase, stage, len(work), "new predictions", flush=True)
    try:
        for i, future in enumerate(asyncio.as_completed([one(*job) for job in work]), 1):
            await future
            if i % 20 == 0 or i == len(work):
                print(i, "/", len(work), flush=True)
    finally:
        await llm.client.close()
    checkout(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ADAPTERS)
    parser.add_argument("phase", choices=("smoke", "pilot", "format", "main"))
    parser.add_argument("stage", choices=("pretest", "transfer"))
    parser.add_argument("--concurrency", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 96:
        parser.error("Invalid concurrency")
    asyncio.run(generate(args))
