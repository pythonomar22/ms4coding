"""A second look, taught on the student's own states: after its own opening move on a practice question, the answer
when its reads show the question's code, or one more move that reads the code its reads point to but do not show,
and then the answer.

usage: python -m studybench.train.study_look <codebase> --model tinker://... --label NAME [--rounds 3,5,6]
           [--concurrency 30] [--limit N]
-> runs/study/<codebase>/look-<label>.jsonl (resumable; `sft --look <label>` studies its "look" rows)

Why (NOTES.md, 2026-11-30): no study example ever made a second move, so the adapters never do (one in 810 k5
trials), stop with two calls unused in nine trials of ten, and answer at k20 as at k5. With every evidence line and
the API in view f2 scores 74% (commerce) and 70% (OpenBot), above the cheatsheet's k5; with its own reads 50% and
55%. In 43% of the misses in files never opened, the missing function's name was in text the adapter had just read.

For each practice question (rounds the student never studied) and exam budget (5 or 20, by hash):
1. the student's own opening move, sampled from the adapter under the exam's prompt, and its real reads;
2. which of the question's evidence spans the reads show (half its lines or more);
3. the label: when they show COVERED of the spans, the answer now. Otherwise, if some missing span sits in a
   definition whose name the reads use (a call, an import, a reference) but do not define (a namesake defined in
   what was read, e.g. the same method of another example application, is no lead) and calls are left, one more move that
   reads those spans (at most LOOK reads), then the answer. A miss nothing in the reads points to is left out:
   teaching a guess from memory there is the search the opening move already does, and the policy-gradient stages
   showed it does not carry to new questions;
4. what is studied is the second move alone: the conversation ends with it, as a search-practice example ends with
   the opening move. When to answer instead is taught by the recipe's own answer examples (complete reads, then the
   answer); here partial reads with a lead are followed by a second look. (A first version also had the teacher
   answer after the second look: with the tools offered it almost always searched on, and told to answer it said it
   could not look further, which is not to be taught; NOTES.md, the tenth reading.)
The student's own move is context (render.sft `given`: no loss on it or anything before it). Nothing but Inkling 2 Mini writes anything; the evidence
spans (the practice question's own, written by the model) decide the label, as they decide the opening move's.
"""
import argparse
import asyncio
import collections
import hashlib
import json
import re

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import ROOT
from ..practice import graph
from ..tools import SCHEMAS
from . import episode, render, study_exam
from .study_set import budget_of

COVERED = 0.75   # share of evidence spans shown at which the right next step is the answer
LOOK = 3         # reads in the second move at most
ROW = re.compile(r"^\s*(\d+)  ", re.M)
# a definition of the name among the reads: then the name points nowhere new (it may be a namesake in a parallel
# example application, as `search_policies` is in all four), so it is not a lead
DEFINES = (r"\b(def|class|function|interface|type|enum|const|let|var)\s+{name}\b|"
           r"^\s*\d+\s+(async\s+|static\s+|public\s+|private\s+|protected\s+)*{name}\s*[(<][^\n]*[)>]\s*(:[^\n]*)?[{{:]\s*$")


def shown_lines(messages: list[dict]) -> dict[str, set[int]]:
    """path -> line numbers the read_file outputs in the conversation really show (cuts included)."""
    asked = {c["id"]: json.loads(c["function"]["arguments"]) for m in messages if m["role"] == "assistant"
             for c in m.get("tool_calls") or [] if c["function"]["name"] == "read_file"}
    out = collections.defaultdict(set)
    for m in messages:
        if m["role"] == "tool" and m.get("tool_call_id") in asked:
            out[str(asked[m["tool_call_id"]].get("path", "")).removeprefix("./")] |= {int(x) for x in ROW.findall(m["content"])}
    return out


def missing(evidence: list[dict], seen: dict[str, set[int]]) -> list[dict]:
    """The evidence spans less than half of whose lines the reads show."""
    return [e for e in evidence if 2 * len(seen.get(e["path"], set()) & set(range(e["start"], e["end"] + 1)))
            < e["end"] - e["start"] + 1]


def pointed(name: str, spans: list[dict], text: str) -> list[tuple[dict, str]]:
    """(span, the name that points to it) for each missing span inside a definition whose name the reads show."""
    nodes = collections.defaultdict(list)
    for n in graph.load(name)["nodes"].values():
        if n["kind"] != "file":
            nodes[n["path"]].append(n)
    out = []
    for s in spans:
        around = [n for n in nodes[s["path"]] if n["start"] <= s["start"] and s["end"] <= n["end"]]
        for n in sorted(around, key=lambda n: n["end"] - n["start"]):  # the innermost named definition first
            if len(n["name"]) > 3 and re.search(rf"(?<!\w){re.escape(n['name'])}\b", text) \
                    and not re.search(DEFINES.format(name=re.escape(n["name"])), text, re.M):
                out.append((s, n["name"]))
                break
    return out


def look(name: str, targets: list[tuple[dict, str]], left: int) -> dict:
    """The second move: which names in the reads lead to code not yet shown, then read it (windows that fit)."""
    spans = [s for s, _ in targets]
    windows = study_exam.reads(name, spans, tidy=True)[:min(LOOK, left)]
    inside = lambda s, w: s["path"] == w["path"] and w["start_line"] <= s["start"] <= w["end_line"]  # noqa: E731
    covered = [s for s in spans if any(inside(s, w) for w in windows)]
    names = list(dict.fromkeys(n for s, n in targets if s in covered))
    places = [text for _, text in study_exam.located(name, covered)]
    lead = (f"The code read uses {', '.join(f'`{n}`' for n in names)}, which this depends on and which is not shown "
            "yet: ")
    return study_exam.turn(lead, places, windows, first_id=10)


async def run(name: str, a) -> None:
    load_dotenv(ROOT / ".env")
    path = study_exam.OUT / name / f"look-{a.label}.jsonl"
    done = {(r["id"], r["budget"]) for r in map(json.loads, open(path))} if path.exists() else set()
    questions = [q for q in map(json.loads, open(study_exam.OUT / name / "questions.jsonl")) if q.get("round", 1) in a.rounds]
    questions = sorted(questions, key=lambda q: hashlib.sha256(q["id"].encode()).hexdigest())[:a.limit or None]
    service = tinker.ServiceClient()
    student = await service.create_sampling_client(model_path=a.model)
    gate, counts = asyncio.Semaphore(a.concurrency), collections.Counter()
    print(f"[{name}] {len(questions)} questions ({len(done)} done)", flush=True)

    async def one(q: dict):
        budget = budget_of(q["id"])
        if (q["id"], budget) in done:
            return
        evidence = q["evidence"]
        record = {"id": q["id"], "budget": budget, "runs": False}
        messages = episode.opening(name, q["question"], budget)
        ids, parser = render.conversation(messages, SCHEMAS)
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|look".encode()).digest()[:4], "big") % 2**30
        async with gate:
            res = await student.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
                max_tokens=4_000, temperature=1.0, stop=render.STOP, seed=seed))
        move = render.reply(parser, list(res.sequences[0].tokens), turn=2)
        calls = (move.get("tool_calls") or [])[:budget]
        if not calls:
            counts["no move"] += 1
            record["label"] = "no move"
        else:
            move = {**move, "tool_calls": calls, "given": True}
            messages += [move] + [{"role": "tool", "tool_call_id": c["id"], "content": await episode.repo(name).call(
                c["function"]["name"], c["function"]["arguments"])} for c in calls]
            seen = shown_lines(messages)
            miss = missing(evidence, seen)
            record["shown"] = round(1 - len(miss) / len(evidence), 3)
            left = budget - len(calls)
            targets = pointed(name, miss, "\n".join(m["content"] for m in messages if m["role"] == "tool")) if left else []
            if record["shown"] >= COVERED or not left:
                record["label"] = "answer"
            elif targets:
                second = look(name, targets, left)
                messages += [second] + [{"role": "tool", "tool_call_id": c["id"], "content": await episode.repo(name).call(
                    "read_file", c["function"]["arguments"])} for c in second["tool_calls"]]
                record["label"] = "look"
                record["after"] = round(1 - len(missing(evidence, shown_lines(messages))) / len(evidence), 3)
            else:
                record["label"] = "unreachable"
            if record["label"] == "look":  # studied: the second move after the student's own (no loss on its move)
                record |= {"runs": True, "messages": messages[:-len(second["tool_calls"])]}
            counts[record["label"]] += 1
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
    await asyncio.gather(*(one(q) for q in questions))
    print(f"[{name}] second look: {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--model", required=True, help="the student adapter whose opening moves are relabelled")
    p.add_argument("--label", required=True)
    p.add_argument("--rounds", type=lambda s: {int(x) for x in s.split(",")}, default={3, 5, 6})
    p.add_argument("--concurrency", type=int, default=30)
    p.add_argument("--limit", type=int, default=0, help="only N questions, a fixed random choice (a pilot)")
    a = p.parse_args()
    asyncio.run(run(a.codebase, a))
