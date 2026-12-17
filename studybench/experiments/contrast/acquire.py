"""Have Inkling turn its own worked setups into one-variable experiments. No paid fallback."""
import argparse
import asyncio
from collections import Counter

from ...config import MODEL
from ...llm import LLM, PromptTooLong, Throttle
from ...practice import contracts, model, mutation
from ...practice.corpus import CORPORA
from .source import ADAPTERS, OUT, append, checkout, context, eligible, frame, order, partition, rows
from .freeze import freeze
from .verify import targets, verify

SCHEMA = {"required": ["program", "line", "values"], "properties": {
    "program": {"type": "string"}, "line": {"type": "integer"}, "values": {"type": "array"}}}


def prompt(name, item):
    c = CORPORA[name]
    field = 'case["value"]' if c.lang == "python" else "input.value"
    return f"""You are studying {c.title} by running tiny controlled experiments on ordinary application data.
You wrote the working example below. Reuse its real imports and initialized objects. Isolate one decision
on a starred line of the source. Change ONE scalar option or input field. All other setup stays identical.
Find a small observable whose value depends on this decision, such as a returned field, item count, selected
name or recorded state. Vary the input across the boundary, including several values on each side.
Use deterministic, offline, public APIs. No network, files, authentication, external services, process calls,
private helpers, patching, real users or system configuration. Do not inspect source from your program.
Use only a self-contained, local scenario. You cannot run commands or use tools before replying.

Return one JSON object with exactly these fields.
- "line" is the integer number of the starred if, comparison or conditional expression which decides the result.
  Choose from these candidate lines: {targets(name, item)}.
- "program" is a complete {c.language} script with imports and {contracts.SIG[c.lang]}. Use {field} as the
  one variable. No other fields. Initialize fresh state inside solve. Return ONE small JSON scalar taken
  directly from the repository result or a public observation. Do not return the input. No assertions,
  hardcoded labels, comments, examples, local replicas, explanation, printing or call to solve.
  Runtime is {c.where}. To use the code, {c.import_hint}.
- "values" is an array of twelve distinct scalar inputs for that variable. Use strings of at most 120 characters,
  small integers, booleans or null. No objects or arrays as values. Choose plausible inputs so at least
  two outcomes each occur several times, with no uncaught errors, without providing any predictions.

Your earlier example follows. Adapt only what you need for the controlled experiment.
{item['program']}

{item['path']} with starred lines
{context(name, item)}

Reply now with JSON only."""


async def propose(llm, name, item, log, tries):
    messages = [{"role": "user", "content": prompt(name, item)}]
    for i in range(tries):
        try:
            async with llm.throttle:
                msg, usage = await llm.chat(messages, reasoning_effort=.99, stop=model.STOP)
        except PromptTooLong:
            return None, "context"
        draft, _, issues = model.parse(msg["content"], SCHEMA)
        if issues or usage["finish_reason"] == "length":
            good, issue = None, "Reply with a single complete JSON object using the requested types."
        else:
            good, issue = await verify(name, item, draft)
        append(log, {"id": item["id"], "try": i, "model": llm.model, "effort": .99, **usage,
                     "content": msg["content"], "issue": issue})
        if good:
            return good, ""
        messages += [{"role": "assistant", "content": msg["content"][:8000]},
                     {"role": "user", "content": f"Revise the experiment. {issue}\nNo tools. Return JSON only."}]
    return None, issue


def accepted(path):
    """Pick one attempt per decision without consulting answers from any student."""
    by_site = {}
    for r in sorted(rows(path), key=lambda x: order(x["id"])):
        if not r["issue"]:
            by_site.setdefault((r["path"], r["line"]), r)
    return list(by_site.values())


async def acquire(args):
    if args.phase == "main":
        if args.limit or args.tries != 3:
            raise ValueError("Use the whole frame and three attempts in the main experiment")
        freeze()
    root = OUT / args.name
    path = root / (args.phase + ".jsonl")
    records = frame(args.name)
    if args.limit:
        records = records[:args.limit]
    done = {x["id"] for x in rows(path)}
    llm = LLM(MODEL, Throttle(args.concurrency, floor=1))
    log = path.with_name(path.stem + "-calls.jsonl")

    async def one(item):
        if not eligible(item):
            result, issue = None, "Outside application scope."
        elif targets(args.name, item):
            result, issue = await propose(llm, args.name, item, log, args.tries)
        else:
            result, issue = None, "No candidate condition on the cited lines."
        append(path, {"id": item["id"], "path": item["path"], "partition": partition(item["path"]),
                      "issue": issue, **(result or {})})

    jobs = [one(item) for item in records if item["id"] not in done]
    print(args.name, len(jobs), "new setups", flush=True)
    try:
        for i, job in enumerate(asyncio.as_completed(jobs), 1):
            await job
            if i % 20 == 0 or i == len(jobs):
                kept = accepted(path)
                print(i, "/", len(jobs), "decisions", len(kept), "files", len({r["path"] for r in kept}),
                      "partitions", dict(Counter(r["partition"] for r in kept)), flush=True)
    finally:
        await llm.client.close()
        mutation.Copies.remove_all()
    checkout(args.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ADAPTERS)
    parser.add_argument("phase", choices=("smoke", "pilot", "main"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tries", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()
    if args.phase != "main" and not 0 < (args.limit or 0) <= 24:
        parser.error("Use a finite smoke or pilot")
    if not 1 <= args.concurrency <= 96:
        parser.error("Concurrency out of range")
    asyncio.run(acquire(args))
