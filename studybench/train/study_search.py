"""Search refined on the student's own tries: of several search phases the adapter samples on a practice question it
has not studied, the one that put the most of the question's deciding code on screen.

usage: python -m studybench.train.study_search <codebase> --model tinker://<sampler> --label NAME [--rounds 3,5,6]
           [--skip taught-base.jsonl] [--questions 600] [--tries 4] [--budget 5] [--concurrency 32] [--seed 0]
-> runs/study/<codebase>/searched-<label>.jsonl (resumable): {"id", "budget", "tries": [{"shown", "first",
   "calls"}, ...], "kept", "why", "messages"} (`sft --searched <label>` studies the kept rows as `exam-searched`)

Why (2026-12-05): within a question an answer's score follows the share of the deciding spans its reads showed
(r = 0.63 for stage 3's adapter, against 0.01 for the length of its thinking), the best of five tries has 71% of
them on screen where all have 60%, and without its follow-up calls the adapter loses 8.5 points. The follow-up
moves it knows were learned from the model without the adapter, of whose moves one in six adds evidence. Here the
adapter's own tries are the teacher, and the reward is exact: the share of the practice question's evidence spans
(half their lines or more) that the reads of a try show. No judge and no answer are needed, so a try is the search
phase alone (the answer turn is cut short and not kept).
A row is kept when its best try shows at least MARGIN more of the spans than the mean of the tries and its
follow-up moves added to what its first move showed. What is studied is the follow-up moves of that try, the first
move as context (`given`): the moves by which the student itself, from what was on its screen, reached the code.
The try is studied as far as its last sound move, by the rules stage 3 has for a teacher's move (`sound`: its
thinking is under study_teach.MOVE characters and speaks of no program, draft or trick) and two of its own: no
talk of the budget (a move must not depend on how many calls are left), and no call that came back an error (a
path that does not exist is not to be learned); the row stays only if what is left still beats the mean by MARGIN
and adds to the first move. From the audit of 12-05 (14 rows read against the source: 21 of 30 calls follow
something on the screen, 5 search for a term, 1 guesses, 3 are waste; 15 of the 16 calls that reached deciding
code did so by following or searching): the reward counts what a read returned (its header), not the window
asked for, since a read is cut at the tool's size limit and a count of windows pays for asking wide; and a try
is studied only as far as its last move that added a deciding span (`gaining`); a move that asks for more
lines than the tool gives, or whose thinking names a path that is neither in the repository nor in the
conversation so far, ends what is studied. Of the first 229 rows chosen, 25 spoke of a program, 27 had a call that failed, 6
named a trick and 3 the budget. `--refilter` applies this to the rows on file.
Nothing but Inkling 2 Mini writes anything; the evidence spans are the practice question's own.
"""
import argparse
import asyncio
import json
import random
import re

import tinker
from dotenv import load_dotenv

from ..config import MAX_READ_LINES, MODEL, ROOT
from ..tools import SCHEMAS
from . import episode, search_probe, study_exam, study_teach

MARGIN = 0.10   # the best try must show this much more of the deciding spans than the tries' mean
MOVE = 2_000    # tokens a turn may take: a move's thinking and calls fit, an answer turn is cut (and not kept)
BUDGET = re.compile(r"\b(calls?|budget|tool uses?|searches|reads?) (left|remain\w*)\b|\b(last|final|one more|remaining) "
                    r"(tool )?(call|search|read)\b|\bused (all|\d+) (of )?(my|the)?\s*(tool )?calls?\b", re.I)


def shown(evidence: list[dict], messages: list[dict]) -> tuple[float, float, int]:
    """(share of the evidence spans the conversation's reads returned, the share its first move's did, tool calls)."""
    spans = [search_probe.span(e) for e in evidence]
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant" and m.get("tool_calls")]
    after_first = turns[1] if len(turns) > 1 else len(messages)
    # what the reads returned, not the windows asked for: a read is cut at the tool's size limit
    reads, first = search_probe.returned(messages), search_probe.returned(messages[:after_first])
    return (search_probe.shown(spans, reads)[1] / len(spans), search_probe.shown(spans, first)[1] / len(spans),
            sum(m["role"] == "tool" for m in messages))


def moves_of(messages: list[dict]) -> list[dict]:
    """The conversation as far as its last executed tool result (the search phase), the first move marked given."""
    last = max((i for i, m in enumerate(messages) if m["role"] == "tool"), default=-1)
    out = [dict(m) for m in messages[:last + 1]]
    first = next((i for i, m in enumerate(out) if m["role"] == "assistant"), None)
    if first is not None:
        out[first]["given"] = True
    return out


PATH = re.compile(r"[\w.-]+(?:/[\w.-]+)+\.\w+")


def unseen_paths(said: str, before: list[dict], files) -> list[str]:
    """Paths a move's thinking names that are neither files of the repository nor anywhere in the conversation so
    far (the question, the calls made, what came back): made up."""
    text = "\n".join((m.get("content") or "") + (m.get("reasoning_content") or "") + "".join(
        c["function"]["arguments"] for c in m.get("tool_calls") or ()) for m in before)
    return [p for p in PATH.findall(said) if p not in files and p not in text]


def too_wide(message: dict) -> bool:
    """Whether a move asks read_file for more lines than the tool gives (it would be learned as asked)."""
    for c in message.get("tool_calls") or ():
        if c["function"]["name"] == "read_file":
            try:
                a = json.loads(c["function"]["arguments"])
                if a.get("end_line") is not None and int(a["end_line"]) - int(a.get("start_line") or 1) + 1 > MAX_READ_LINES:
                    return True
            except (ValueError, TypeError, AttributeError):
                return True
    return False


def sound(messages: list[dict], budget: int, files=()) -> list[dict]:
    """The search phase as far as its last sound follow-up move (with that move's results): see the module's text.
    The first move is context and is not judged. `files`: the repository's paths (a path named in a move's thinking
    must be one of them or have been seen in the conversation)."""
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    end, used = (turns[1] if len(turns) > 1 else len(messages)), sum(m["role"] == "tool" for m in messages[:turns[1]]) if len(turns) > 1 else 0
    for n, i in enumerate(turns[1:], 1):
        nxt = turns[n + 1] if n + 1 < len(turns) else len(messages)
        said, results = messages[i].get("reasoning_content") or "", [m for m in messages[i + 1:nxt] if m["role"] == "tool"]
        used += len(results)
        if (len(said) > study_teach.MOVE or study_teach.PROGRAM.search(said) or study_teach.DRAFT.search(said)
                or study_teach.TRICK.search(said) or BUDGET.search(said) or used > budget
                or too_wide(messages[i]) or unseen_paths(said, messages[:i], files)
                or any(m["content"].startswith(("Error", "Not executed")) for m in results)):
            break
        end = nxt
    return messages[:end]


def gaining(evidence: list[dict], messages: list[dict]) -> list[dict]:
    """The search phase as far as its last follow-up move whose reads added a deciding span (with its results): a
    move after that found nothing and is not studied."""
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    end = turns[1] if len(turns) > 1 else len(messages)
    for n, i in enumerate(turns[1:], 1):
        nxt = turns[n + 1] if n + 1 < len(turns) else len(messages)
        if shown(evidence, messages[:nxt])[0] > shown(evidence, messages[:i])[0]:
            end = nxt
    return messages[:end]


def chosen(evidence: list[dict], tries: list[dict], messages: list[dict], budget: int, files=()) -> tuple[list[dict], str]:
    """(the best try's search phase as it is studied, why it is not kept or '')."""
    kept = gaining(evidence, sound(messages, budget, files))
    best, first, calls = shown(evidence, kept)
    mean = sum(t["shown"] for t in tries) / len(tries)
    return kept, ("no try showed more than the others" if best < mean + MARGIN else
                  "the best try's sound follow-up moves added nothing" if best <= first else "")


def refilter(name: str, label: str) -> None:
    """Apply `chosen` to the rows on file (every row that has a best try is judged again)."""
    path = study_exam.OUT / name / f"searched-{label}.jsonl"
    questions = {q["id"]: q for q in map(json.loads, open(study_exam.OUT / name / "questions.jsonl"))}
    rows = []
    for r in map(json.loads, path.read_text().splitlines()):
        if r.get("messages") and r["tries"]:
            r["messages"], r["why"] = chosen(questions[r["id"]]["evidence"], r["tries"], r["messages"], r["budget"],
                                             episode.repo(name).files)
            r["kept"] = not r["why"]
        rows.append(r)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[{name}] searched-{label}: {len(rows)} rows, {sum(r['kept'] for r in rows)} kept", flush=True)


def examples(row: dict) -> list[tuple[list[dict], list]]:
    """(messages, tool declarations) of a kept row: the follow-up moves are studied, the first move is context and
    the conversation ends with the last move (its results are not needed to study it)."""
    messages = row["messages"]
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    return [(messages[:last + 1], SCHEMAS)]


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    rounds = {int(r) for r in a.rounds.split(",")}
    folder = study_exam.OUT / a.codebase
    skip = {json.loads(line)["id"] for f in filter(None, a.skip.split(",")) for line in open(folder / f)}
    pool = [q for q in map(json.loads, open(folder / "questions.jsonl")) if q.get("round", 1) in rounds and q["id"] not in skip]
    pool = random.Random(a.seed).sample(pool, min(a.questions, len(pool)))
    path = folder / f"searched-{a.label}.jsonl"
    done = {r["id"] for r in map(json.loads, open(path))} if path.exists() else set()
    student = await tinker.ServiceClient().create_sampling_client(model_path=a.model, base_model=MODEL)
    gate = asyncio.Semaphore(a.concurrency)

    async def one(i: int, q: dict) -> None:
        seed = 15_485_863 * a.seed + 7919 * i
        async with gate:
            tries = await asyncio.gather(*(episode.play(student, a.codebase, q["question"], a.budget, MOVE, 65_536,
                                                        seed=seed + 101 * k, record_api_errors=True) for k in range(a.tries)))
        scored = [(shown(q["evidence"], moves_of(ep.messages)), ep) for ep in tries if not ep.failed]
        if not scored:
            row = {"id": q["id"], "budget": a.budget, "tries": [], "kept": False, "why": "no try finished its search"}
        else:
            _, ep = max(scored, key=lambda x: (x[0][0], -x[0][2]))
            tries = [{"shown": round(s[0], 3), "first": round(s[1], 3), "calls": s[2]} for s, _ in scored]
            messages, why = chosen(q["evidence"], tries, moves_of(ep.messages), a.budget, episode.repo(a.codebase).files)
            row = {"id": q["id"], "budget": a.budget, "kept": not why, "why": why, "tries": tries, "messages": messages}
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")

    await asyncio.gather(*(one(i, q) for i, q in enumerate(pool) if q["id"] not in done))
    rows = list(map(json.loads, open(path)))
    tries = [t for r in rows for t in r["tries"]]
    print(f"SEARCHED-DONE {a.label}: {len(rows)} questions, {sum(r['kept'] for r in rows)} kept; a try shows "
          f"{sum(t['shown'] for t in tries) / max(1, len(tries)):.0%} of the deciding spans (its first move "
          f"{sum(t['first'] for t in tries) / max(1, len(tries)):.0%}), a question's best "
          f"{sum(max(t['shown'] for t in r['tries']) for r in rows if r['tries']) / max(1, sum(bool(r['tries']) for r in rows)):.0%}",
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--model", default="", help="the student's sampler checkpoint (tinker://...)")
    p.add_argument("--label", required=True)
    p.add_argument("--rounds", default="3,5,6", help="writings of the practice exam the student has not studied")
    p.add_argument("--skip", default="taught-base.jsonl", help="files of the study folder whose questions are left out "
                   "(those an earlier stage of this student already studied)")
    p.add_argument("--questions", type=int, default=600)
    p.add_argument("--tries", type=int, default=4)
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--refilter", action="store_true", help="only judge the rows on file again")
    a = p.parse_args()
    refilter(a.codebase, a.label) if a.refilter else asyncio.run(main(a))
