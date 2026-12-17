"""Write and check short source-grounded lessons for the two practice pairs. Free inference only."""
import argparse
import asyncio
import json
from dataclasses import dataclass

from ...config import MODEL
from ...llm import LLM, Throttle
from ...practice import model
from ...practice.contracts import canon
from ...practice.corpus import CORPORA
from .exercise import get, misconception
from .freeze import freeze
from .measure import verified
from .predict import read_answer
from .source import ADAPTERS, DOC, OUT, append, context, frame, order, rows, source
from .validate import checked

TEXT = ("setup", "rule", "first", "second")
FIELDS = (*TEXT, "start", "end")
SCHEMA = {"required": FIELDS, "properties": {k: {"type": "string" if k in TEXT else "integer"} for k in FIELDS}}
REVIEW = {"required": ["verdict", "comment"], "properties": {
    "verdict": {"type": "string"}, "comment": {"type": "string"}}}
ARMS = ("selected", "ordinary")
TRIES = 3


@dataclass
class Lesson:
    name: str
    row: dict
    pair: int
    spans: list

    @property
    def key(self):
        return self.row["id"] + f"-p{self.pair}"

    def cases(self):
        pair = self.row["practice"][self.pair]
        return [dict(value=v, result=y) for v, y in zip(get(self.row, pair, "values"), get(self.row, pair))]

    def evidence(self):
        r = self.row
        return (f"{CORPORA[self.name].title}, {r['path']}, decision on line {r['line']}\n"
                f"{context(self.name, dict(path=r['path'], spans=self.spans))}\n\n"
                f"Calling program\n{r['program']}\n\nObserved in two fresh runs\n{canon(self.cases())}")

    def quote(self, draft):
        start, end = draft["start"], draft["end"]
        line = self.row["line"]
        if (type(start) is not int or type(end) is not int or not 1 <= start <= line <= end < start + 4):
            raise ValueError("Select 1 to 4 consecutive source lines including the decision.")
        code = source(self.name, self.row["path"]).splitlines()
        if end > len(code):
            raise ValueError("Select only lines present in the source.")
        return "\n".join(code[start - 1:end])

    def validate(self, draft):
        quote = self.quote(draft)
        if not quote.strip() or len(quote) > 1200:
            raise ValueError("Choose a shorter quotation around the condition.")
        for k in TEXT:
            v = draft[k]
            if (not isinstance(v, str) or not 8 <= len(v.strip()) <= (650 if k == "setup" else 420)
                    or "```" in v or "\x00" in v or not v.isprintable()):
                raise ValueError(f"Use one concise plain text line for {k}.")


def decisions(name):
    """Return the question-to-pair mapping only for verified mistakes outside the diagnostic split."""
    if not json.loads((DOC / "results.json").read_text())["train"]:
        raise ValueError("The practice criterion for training did not pass")
    tests = {r["id"]: r for r in verified(name, "main", "pretest") if r["split"] == "study" and r["mistake"]}
    answers = {r["id"]: read_answer(r["answer"], True) for r in rows(OUT / name / "main-pretest.jsonl")}
    setups = {q["id"]: q for q in frame(name)}
    for row in checked(name, "main"):
        key = row["id"]
        if key in tests:
            j = misconception(row, answers[key])
            if row["partition"] != "study" or j is None or int(j == row["ordinary"]) != tests[key]["selects_ordinary"]:
                raise ValueError("Incorrect exercise or selection")
            yield {a: Lesson(name, row, k, setups[key]["spans"]) for a, k in zip(ARMS, (j, row["ordinary"]))}


def request(task):
    return f"""Prepare a private study exercise on a real repository decision. You have the source and the
observed outputs below. Reply with one JSON object. You have no tools.
- setup: A standalone developer scenario. Identify the API, concrete fixed setup, what the single
variable represents, and the observable to predict. Refer to the variable as the input value.
A caller will append one or both input values later. Do not mention the results, decision, line numbers,
program listing or another case. Use ordinary developer language without any markdown.
- start, end: Two integer line numbers for a quotation of one to four consecutive lines including the
given decision. The study system will copy these source lines exactly.
- rule: One short sentence explaining the local rule and when it applies. Include the relevant symbol.
- first, second: For each case separately, one sentence explaining how the rule yields that particular
observed result. Each explanation must stand alone, without referring to the other case.
Use only supported facts. Keep the setup under 600 characters and each other field under 400.
Keep each field on one line. Do not invent an API or claim a test was run by you.

{task.evidence()}"""


def review(task, draft):
    return f"""Check this proposed study exercise against the repository and two actual executions.
The setup will be followed by the input value(s), and the target will include the exact outputs.
The setup should identify the scenario, variable and observable without revealing the result.
Check the rule and each explanation for material error, reversed conditions, hidden assumptions
or dependency on the other example. No penalty for concise prose. Return a JSON object with
verdict "pass" or "revise" and a short comment giving any required correction. No tools.

{task.evidence()}

Proposed exercise
{canon(draft)}
Exact quotation
{task.quote(draft)}"""


async def write(task, llm, root):
    async def call(messages, role, schema, attempt):
        async with llm.throttle:
            msg, usage = await llm.chat(messages, reasoning_effort=.99, stop=model.STOP)
        content = msg["content"] or ""
        append(root / "lesson-calls.jsonl", dict(key=task.key, role=role, attempt=attempt,
               model=MODEL, effort=.99, prompt=order(canon(messages)), content=content, **usage))
        obj, _, issues = model.parse(content, schema)
        return content, None if issues or usage["finish_reason"] == "length" else obj

    messages = [{"role": "user", "content": request(task)}]
    for i in range(TRIES):
        text, draft = await call(messages, "writer", SCHEMA, i)
        reason = "Write a complete JSON object with all required fields."
        if draft is not None:
            try:
                task.validate(draft)
            except ValueError as e:
                reason = str(e)
            else:
                _, verdict = await call([{"role": "user", "content": review(task, draft)}], "reader", REVIEW, i)
                if verdict and verdict["verdict"].strip().lower() == "pass":
                    return draft, i, ""
                reason = verdict["comment"] if verdict else "Use checkable factual sentences."
        messages += [{"role": "assistant", "content": text[:5000]},
                     {"role": "user", "content": f"Revise the exercise. {reason[:1400]} Return JSON only."}]
    return None, TRIES - 1, reason


def signature(task):
    return order(request(task))


def saved(name):
    data = list(rows(OUT / name / "lessons.jsonl"))
    found = {r["key"]: r for r in data}
    if len(found) != len(data):
        raise ValueError("Duplicate lesson")
    return found


async def main(args):
    freeze()
    root = OUT / args.name
    pool = {t.key: t for d in decisions(args.name) for t in d.values()}
    pending = sorted(pool, key=order)[:args.take]
    records = saved(args.name)
    if any(r["prompt"] != signature(pool[k]) for k, r in records.items()):
        raise ValueError("Lesson changed")
    llm = LLM(MODEL, Throttle(args.concurrency, floor=1))

    async def one(t):
        draft, attempt, issue = await write(t, llm, root)
        append(root / "lessons.jsonl", dict(key=t.key, prompt=signature(t), attempt=attempt,
                                             draft=draft, issue=issue))
        return int(draft is not None)

    jobs = [one(pool[k]) for k in pending if k not in records]
    print(args.name, len(pool), "distinct pairs,", len(jobs), "outstanding", flush=True)
    kept = 0
    try:
        for i, future in enumerate(asyncio.as_completed(jobs), 1):
            kept += await future
            if i % 10 == 0 or i == len(jobs):
                print("processed", i, "kept", kept, flush=True)
    finally:
        await llm.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ADAPTERS)
    parser.add_argument("--take", type=int)
    parser.add_argument("--concurrency", type=int, default=16, choices=range(1, 49))
    asyncio.run(main(parser.parse_args()))
