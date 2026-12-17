"""Stage 3 of the staged plan (2026-12-04): what follows the student's own opening move, taught by the same model
without its adapter.

usage: python -m studybench.train.study_teach <codebase> --model tinker://<the student's sampler> --label NAME
           [--rounds 3,5,6] [--questions 260] [--budget 5] [--window 65536] [--exclude LABEL] [--effort 990]
           [--concurrency 32] [--seed 0]
-> runs/study/<codebase>/taught-<label>.jsonl (one row a question; `sft --taught <label>` studies the kept ones)

Why (NOTES.md, the swap test of 12-04): from the studied adapter's own reads the unstudied model answers 10.8
points better than the adapter does on the development sets (61.5% against 50.7%), most of it by reasoning the
adapter was trained out of, and when it is told its calls are spent its thinking says it wanted to read more. So
the student's reads are good and what it does after them is not. This is the textbook use of on-policy
distillation: supervised study took a behaviour of the base model away, and the base model, on the student's own
states, gives it back. No privileged context is involved and no other model: the teacher is the same weights
without the adapter.

A row: the student sits a practice question it never studied as the exam is sat and makes its opening move. From
that state the teacher has the calls that are left of the budget, uses them as it sees fit, and answers, at the
effort study material is written at. The row keeps the whole exam conversation (the student's move marked `given`:
context, never trained), the student's own answer from the same move, and for both answers the stage-2 marker's
mark and what the sandbox says of the program. `kept`: the teacher answered whole, at a mark of KEEP or more and
not below the student's own; only such rows are studied (a teacher that did worse than the student from the
student's state teaches nothing there).

What of a kept row is studied (`examples`), and why not all of it. The unstudied model does not know the
repository's packages are installed: of its first 95 answers here 30 edited the import path, others read source or
discovered the interface by introspection, and 10 programs kept the practice rules where 79 of the student's did;
78% of its final thinking drafts such a program. The user's rules for study material forbid those tricks, and a
note on how programs run here (`--note`: study_exam.howto, the study pipeline's own) did not cure them (0 of 16
answers clean, 4 quoting the note). So the teacher's answer and program are never studied. Two things are:
its moves after the student's (what to read next, in its own words: no program is involved), and its final
thinking as far as it reasons about the code, before the first line of code it drafts (`analysis`), studied as
thinking only: the student goes on from there and writes the answer and the program as it already does.
After two readers' audit of 24 rows (12-04; each said: train after a filter): a move that asks for more calls than
are left, or whose thinking cites a search never made, is not studied, nor any after it; the analysis also stops at
the first paragraph that turns to planning the program, and is left out when it names a trick the practice rules
forbid (introspection, a faked object) or an examination the student is never told of ("the grader", "prior
tasks"), when it is wrong about its own situation (a count of calls other than the transcript's, another call
still to make, code it would run), when little is left of it once its quotes of the question are taken out, and
when it runs past RUNAWAY characters without reaching a program (the readers' loops of doubt).
After a reader's audit of twelve OpenBot rows (12-05), where the teacher plans in prose long before any code: the
analysis stops at the first paragraph after its opening one that speaks of the program or script at all; a move
whose thinking does, or drafts code, names a trick, or runs past MOVE characters, is not studied, nor any after it;
mocking a module, patching one, spying and "internals" count as tricks.
At a twenty-call budget (12-10) the teacher now and then calls a tool that is not offered (`bash`, 4 of the first
2,011 trained calls on commerce; none in the five-call rows): such a move is not studied, nor any after it.

With `--notebook` (12-10, the exam as run.py --notebook --notebook-first sits it): there is no opening move of the
student's. Every conversation opens with the scripted search of the notebook on the question, the question's own
text left out of the keys (asked back with itself among them a practice question finds 90% of its code in one
result; left out, 54%, a development question's 53%), and the teacher goes on from that result. The student's
own answer from the same result is still taken, for the same rule of what is kept.
With `--aimed` as well: the notebook's first result shows about half of a question's deciding lines, and what a
model does next decides the rest (the unstudied model ends five calls with 79% of them on screen). For a practice
question the missing lines are known, so the row's second move is built to read exactly those, in the words the
first stage's opening moves use ("... Still to read: `name` in path (lines a-b); ..."), and it is studied as the
student's own move: where to look next once the search has shown its part. The teacher answers from there.
"""
import argparse
import asyncio
import json
import random
import re

import tinker
from dotenv import load_dotenv

from .. import notebook
from ..agent import scripted
from ..config import MODEL, ROOT
from ..tools import SCHEMAS
from . import episode, exam_rl, reward, search_probe, study_exam

KEEP = 0.5  # the least mark a teacher's answer is studied at
STILL_TO_READ = "The search shows part of it. Still to read: "  # how an aimed move after the notebook's result begins
NOT_SHOWN = "The search does not show the code that decides this. To read: "  # ... when the result held none of it
PLACE = re.compile(r"(\S+) \(lines (\d+)-(\d+)\)")  # a place as a constructed move names it
RARE = 0.02  # a word in fewer than this share of the notebook's windows can tie a place to a question
EVERYTHING = re.compile(r"(?:\*\*/)?\*(?:\.\w+)?|\*\*/\*\.\w+|\*\*")  # a glob that lists the repository
MANY = 100  # matching lines over which a grep was no look-up
MISREAD = re.compile(r"notebook[^.\n]{0,60}line numbers?|line numbers? (?:were|are) approximate", re.I)
LEAST = 600  # characters of reasoning before the first draft of code, under which a final turn is not studied
MOST = 8000  # ... and over which it is cut back to a paragraph's end: past this the readers found loops of doubt
# where the teacher's thinking turns from reasoning about the code to drafting its program
DRAFT = re.compile(r"```|^[ \t]*(?:from\s+[\w.]+\s+import\b|import\s+[\w.{*]+|(?:async\s+)?def\s+\w+\s*\(|class\s+\w+|"
                   r"export\s+\w+|(?:const|let|var)\s+\w+\s*[:=]|(?:async\s+)?function\s+\w+)|sys\.path|PYTHONPATH", re.M)
# ... or, in prose, to planning it: a paragraph that opens on the program to be written
PLAN = re.compile(r"(?:^|\n\n)[ \t]*(?:(?:Now|Next|So|OK|Okay|Then|Finally)[,:]? +)?(?:(?:the|a|my|our) +(?:offline +)?"
                  r"(?:program|script)\b|(?:let me|let's|I(?:'ll| will| should| need to| can)) +(?:now +)?(?:write|draft|design|"
                  r"plan|build|construct|sketch|outline)\b|program(?: plan| design| structure)?:|plan(?: for the program)?:|"
                  r"need (?:the )?(?:exact )?constructor)", re.I)
# ... or, past its opening paragraph, says in the first person that it will write one
WRITES = re.compile(r"\b(?:I|we)(?:'ll| will| should| could| can| need to| must| have to)?\s+(?:just\s+|then\s+|now\s+)?"
                    r"(?:write|draft|build|construct|design)\s+(?:a|an|the|my|this)\s+(?:[\w-]+\s+){0,3}(?:program|script)\b", re.I)
# what the practice rules forbid a program, named in reasoning: such reasoning is not studied either
TRICK = re.compile(r"sys\.path|PYTHONPATH|importlib|inspect\.|getsource|ast\.parse|__new__|monkeypatch|read_text\(|"
                   r"\bexec\(|\beval\(|introspect|\bhasattr\(|\bgetattr\(|__dict__|SimpleNamespace|MagicMock|"
                   r"mock\.patch|\bfake (?:class|module|object|backend|store)|readFileSync|Bun\.file|jest\.mock|"
                   r"vi\.mock|mock\.module|new Proxy|setPrototypeOf|import\.meta|monkey-?patch|module mock|"
                   r"mock(?:ing)? the module|fake \S+ module|--preload|\binternals\b|\bspy on\b|inline a copy", re.I)
# a paragraph that speaks of the program to be written: from there on the thinking is about writing it
PROGRAM = re.compile(r"\b(?:program|script)s?\b", re.I)
# (a move that calls a tool the exam does not offer is not studied: the unstudied model with twenty calls now and
# then tries a shell)
MOVE = 1500  # characters of thinking before a move, over which it is planning and not a look-up
# talk of an examination the student is never told of
META = re.compile(r"\bgrader|\bgraded\b|\bgrading\b|(?:prior|previous|earlier) tasks?|synthetic (?:codebase|repo)|"
                  r"\bbenchmark\b|the tests? expects?|test harness", re.I)
UNSPENT = "Not executed: the tool-call budget is exhausted."  # the exam's reply to a call past the budget
RUNAWAY = 12_000  # characters of reasoning with no draft and no plan in it: the readers' loops of doubt, not studied
QUOTE = 30  # a stretch of the question this long, said again, is not reasoning (it does not count toward LEAST)
NUMBER = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
# what a final thinking says of its own situation: a count of calls (checked against the transcript), a call still
# to make (there is none: the exam has said so), code it would run (it has no such tool)
COUNTED = re.compile(r"\b(?:used|made|spent|have|had|with)\s+(?:only\s+|just\s+|all\s+)?(\d+|one|two|three|four|five|six)\s+"
                     r"(?:tool[- ])?calls?\b|\bcall\s+(?:number|#)\s*(\d+)", re.I)
STILL = re.compile(r"\bone more (?:read|call|grep|search|tool)|\banother (?:read|call|grep|search)\b[^.\n]{0,40}\ballowed|"
                   r"\b(?:I|we) (?:can|could|may) still (?:read|grep|call|search|glob|check)|"
                   r"\b(?:can(?:'t|not)|could(?:n't| not)|unable to|if (?:I|we) could)\s+(?:run|execute)\b", re.I)
# thinking that speaks of the privileged note: the student, who never sees one, must not learn to
NOTE = re.compile(r"how to run this code offline|\bkit\b|the (?:note|notes|guide|instructions?) (?:above|says?|shows?|given)|"
                  r"examples? (?:above|given|provided|in the (?:system|prompt|note))|system prompt|"
                  r"the prompt (?:says|shows|gives|includes)", re.I)


def analysis(thinking: str, question: str = "", calls: int | None = None) -> str | None:
    """The reasoning the teacher does before it turns to its program: its thinking up to the first line of code it
    drafts or the first paragraph that plans the program, cut back to the end of a paragraph (a sentence, if there
    is no paragraph that far in) and to MOST characters. None when there is no such reasoning to study: under
    LEAST characters once what it quotes of `question` is taken out, or over RUNAWAY; it names something the
    practice rules forbid or an examination the student is never told of; or it is wrong about its own situation
    (it counts other than the `calls` made, means to make another, or would run code)."""
    found = DRAFT.search(thinking)
    head = thinking.rstrip()
    if found:  # drop the paragraph the draft begins in (its lead-in: "Let me write the program:")
        head = thinking[:found.start()].rstrip()
        stop = head.rfind("\n\n")
        if stop < LEAST:
            stop = max(head.rfind(". "), head.rfind(".\n")) + 1
        head = head[:stop].rstrip()
    planned = PLAN.search(head, 1)  # (a thinking may open on what the user's program is to do: that is the question)
    if planned:
        head = head[:planned.start()].rstrip()
    writes = WRITES.search(head, max(0, head.find("\n\n")))
    if writes:  # the paragraph it says so in, and what follows, are about the program
        head = head[:head.rfind("\n\n", 0, writes.start())].rstrip()
    first = head.find("\n\n")  # the opening paragraph may name the program: the question asks for one
    spoken = PROGRAM.search(head, first) if first >= 0 else None
    if spoken:
        head = head[:head.rfind("\n\n", 0, spoken.start())].rstrip()
    if len(head) > RUNAWAY:
        return None
    if len(head) > MOST:
        stop = head.rfind("\n\n", 0, MOST)
        head = head[:stop if stop >= LEAST else max(head.rfind(". ", 0, MOST), head.rfind(".\n", 0, MOST)) + 1].rstrip()
    said = {question[i:i + QUOTE] for i in range(max(0, len(question) - QUOTE + 1))} if question else set()
    quoted, i = 0, 0
    while i <= len(head) - QUOTE:  # characters of the head inside a stretch the question also has
        if head[i:i + QUOTE] in said:
            j = i + QUOTE
            while j < len(head) and head[j - QUOTE + 1:j + 1] in said:
                j += 1
            quoted, i = quoted + j - i, j
        else:
            i += 1
    counts = [int(NUMBER.get((m.group(1) or m.group(2)).lower(), m.group(1) or m.group(2))) for m in COUNTED.finditer(head)]
    wrong = STILL.search(head) or (calls is not None and any(n != calls for n in counts))
    return head if len(head) - quoted >= LEAST and not (TRICK.search(head) or META.search(head) or wrong) else None


def fit(row: dict, q: dict, book, name: str) -> dict | None:
    """A kept notebook row as it is studied, or None when it is not (two readers' audits of 30 rows, 12-11: a
    fifth of the places a constructed move names have nothing to do with the question, because a practice
    question's evidence lists such lines; and a move that spends every call left leaves nothing to recover with).
    A row whose constructed move names a place sharing no rare word with the question or the search's result, or
    makes four reads of a five-call budget, is dropped. Where the search showed none of the question's evidence
    the move says so (NOT_SHOWN) instead of "shows part of it"."""
    if not row.get("aimed"):
        return row
    messages = row["messages"]
    move, result = messages[4], messages[3]["content"]
    rare = lambda t: len(t) >= 4 and book.frequency(t) < RARE * len(book.chunks)  # noqa: E731
    known = {t for t in notebook.tokens(messages[1]["content"] + "\n" + result) if rare(t)}
    for path, lo, hi in PLACE.findall(move["reasoning_content"]):
        code = "\n".join(study_exam.units.lines_of(name, path)[int(lo) - 1:int(hi)])
        if not known & {t for t in notebook.tokens(code) if rare(t)}:
            return None
    if len(move["tool_calls"]) >= min(row["budget"], study_exam.MOVE) - 1 and row["budget"] <= study_exam.MOVE:
        return None
    shown = search_probe.returned(messages[2:4])
    if not any(search_probe.shown([search_probe.span(e)], shown)[1] for e in q["evidence"]):
        said = NOT_SHOWN + move["reasoning_content"].removeprefix(STILL_TO_READ)
        return {**row, "messages": messages[:4] + [{**move, "reasoning_content": said}] + messages[5:]}
    return row


def wasteful(message: dict, results: dict[str, str]) -> bool:
    """A teacher's move in a notebook row that is not studied, nor any after it: a call that fails, a glob that
    lists the repository, a grep of MANY lines or more, or thinking that takes read lines for the notebook's."""
    for c in message.get("tool_calls") or []:
        name, out = c["function"]["name"], results.get(c["id"], "")
        try:
            asked = json.loads(c["function"]["arguments"] or "{}")
        except ValueError:
            return True
        found = re.match(r"(\d+) matching lines", out)
        if out.startswith("Error") or (name == "glob" and EVERYTHING.fullmatch(str(asked.get("pattern", "")))) \
                or (name == "grep" and found and int(found.group(1)) >= MANY):
            return True
    return bool(MISREAD.search(message.get("reasoning_content") or ""))


def examples(row: dict, verified: str | None = None) -> list[tuple[list[dict], list | None, bool]]:
    """(messages, tool declarations, thinking only) for each supervised conversation a kept row makes: the teacher's
    own moves after the student's (tools offered), and its final turn as far as `analysis` goes, studied as
    thinking only (render.sft: nothing is taught about what follows, so the answer and its program stay the
    student's own). A final turn with tools still offered, or with no analysis to study, is not studied.
    `verified`: the teacher's answer made to run under the practice rules (study_verify.py); the final turn is
    then studied whole, the analysis as its thinking and that answer as its text."""
    messages = row["messages"]
    schemas = [*SCHEMAS, notebook.SCHEMA] if row.get("notebook") else SCHEMAS  # (the tools the row was played with)
    offered = {s["function"]["name"] for s in schemas}
    asked = [i for i, m in enumerate(messages) if m["role"] == "user"]
    cut = asked[1] if len(asked) > 1 else len(messages) - 1  # where the tool-free final turn begins, if there is one
    last_move = max(i for i, m in enumerate(messages[:cut]) if m["role"] == "assistant")
    out = []
    # the teacher's own moves, as far as the last one that asks for no more calls than were left and whose thinking
    # speaks of no search that was never made
    sound = [i for i, m in enumerate(messages[:cut]) if m["role"] == "assistant" and not m.get("given")]
    for n, i in enumerate(sound):
        made = {c["function"]["name"] for m in messages[:i] for c in m.get("tool_calls") or []}
        said = messages[i].get("reasoning_content") or ""
        named = {tool for tool in ("grep", "glob") if re.search(rf"\b(?:my|the|earlier|previous) {tool}\b|\b{tool} "
                 r"(?:earlier|showed|shows|output|results?|found)", said, re.I)}
        built = row.get("aimed") and i == 4  # (a constructed move names places, some under scripts/: fit() judges it)
        planning = not built and (len(said) > MOVE or PROGRAM.search(said) or DRAFT.search(said) or TRICK.search(said))
        unknown = any(c["function"]["name"] not in offered for c in messages[i].get("tool_calls") or [])
        if row.get("notebook") and not built:
            unknown = unknown or wasteful(messages[i], {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"})
        if named - made or planning or unknown or any(m["role"] == "tool" and m["content"] == UNSPENT
                                           for m in messages[i + 1:sound[n + 1] if n + 1 < len(sound) else cut]):
            sound = sound[:n]
            break
    if sound:
        out.append((messages[:sound[-1] + 1], schemas, False))
    made = sum(m["role"] == "tool" and m["content"] != UNSPENT for m in messages)
    reasoned = (analysis(messages[-1].get("reasoning_content") or "", messages[1]["content"], made)
                if len(asked) > 1 else None)
    if reasoned:
        final = [{k: v for k, v in m.items() if k != "given"} for m in messages]
        final[last_move]["given"] = True
        final[-1]["reasoning_content"] = reasoned
        if verified:
            final[-1]["content"] = verified
        out.append((final, None, not verified))  # rendered as the exam renders its last call: no tool declarations
    return out


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    rounds = {int(r) for r in a.rounds.split(",")}
    folder = study_exam.OUT / a.codebase
    seen = {json.loads(line)["id"] for label in filter(None, a.exclude.split(",")) for line in open(folder / f"taught-{label}.jsonl")}
    pool = [q for q in map(json.loads, open(folder / "questions.jsonl"))
            if q.get("round", 1) in rounds and q["id"] not in seen]
    pool = random.Random(a.seed).sample(pool, min(a.questions, len(pool)))
    path = study_exam.OUT / a.codebase / f"taught-{a.label}.jsonl"
    done = {r["id"] for r in map(json.loads, open(path))} if path.exists() else set()
    service = tinker.ServiceClient()
    student = await service.create_sampling_client(model_path=a.model, base_model=a.base_model)
    teacher = await service.create_sampling_client(base_model=a.base_model)
    gate = asyncio.Semaphore(a.concurrency)

    privileged = study_exam.howto(a.codebase) if a.note else ""
    book = notebook.Notebook.of(a.codebase) if a.notebook else None
    first = scripted(notebook.NAME) if a.notebook else None

    def aimed(q: dict) -> dict | None:
        """--aimed: the move after the scripted search that reads what of the question's own evidence the search
        did not show (None: it showed all of it, or the budget has no call left)."""
        result = book.search(question=q["question"], without=(q["id"],))
        shown = search_probe.returned([first, {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"], "content": result}])
        missing = [e for e in q["evidence"] if not search_probe.shown([search_probe.span(e)], shown)[1]]
        if not missing or a.budget < 2:
            return None
        move = study_exam.first_turn(a.codebase, missing, most=min(a.budget - 1, study_exam.MOVE - 1), tidy=True)
        return {**move, "reasoning_content": STILL_TO_READ + move["reasoning_content"].removeprefix(study_exam.LEAD)}

    async def judged(q: dict, ep: episode.Episode, seed: int) -> dict:
        whole = bool(ep.answer.strip()) and not ep.failed and not ep.truncated
        mark, got, fault = None, dict.fromkeys(reward.RUNGS, False), "no answer"
        if whole:
            mark, got, fault = await asyncio.gather(
                exam_rl.marked(teacher, a.codebase, q, ep.answer, 200, seed),
                reward.checks(a.codebase, ep.answer, q["evidence"]), study_exam.fault(a.codebase, ep.answer))
        return {"whole": whole, "mark": mark, "rungs": got, "cost": ep.cost, "calls": ep.tool_calls,
                "output_tokens": ep.output_tokens, "turns": len(ep.calls),
                "fault": fault.split("\n")[0][:200],  # "": runs clean; "exit ...": keeps the rules, fails when run
                "rules": fault == "" or fault.startswith("exit")}

    async def one(i: int, q: dict) -> None:
        seed = 104_729 * a.seed + 7919 * i
        # with the notebook: both open on the scripted search, and the question's own text is not among the keys
        seen = dict(notebook=book, without=(q["id"],)) if book is not None else {}
        async with gate:
            own = await episode.play(student, a.codebase, q["question"], a.budget, 16_000, a.window, seed=seed,
                                     record_api_errors=True, first_turn=first, **seen)
            move = first or next((m for m in own.messages if m["role"] == "assistant"), None)
            follow = aimed(q) if a.aimed else None
            if follow is not None:
                move = [first, follow]
            if follow is None and not (move or {}).get("tool_calls"):
                row = {"id": q["id"], "budget": a.budget, "kept": False, "why": "the student's opening move reads nothing"}
            elif follow is None and len(move["tool_calls"]) > a.budget:
                row = {"id": q["id"], "budget": a.budget, "kept": False,
                       "why": "the student's opening move asks for more calls than the budget"}
            else:
                taught = await episode.play(teacher, a.codebase, q["question"], a.budget, 56_000, a.window,
                                            system_extra=privileged, first_turn=move, seed=seed + 1,
                                            record_api_errors=True, effort=a.effort, final_effort=a.effort, **seen)
                s, t = await asyncio.gather(judged(q, own, seed), judged(q, taught, seed + 1))
                said = " ".join(m.get("reasoning_content") or "" for m in taught.messages[3:] if m["role"] == "assistant")
                why = ("the teacher did not answer whole" if not t["whole"] else
                       "the teacher's answer could not be marked" if t["mark"] is None else
                       f"the teacher's mark is under {KEEP}" if t["mark"] < KEEP else
                       "the teacher's mark is under the student's" if s["mark"] is not None and t["mark"] < s["mark"] else
                       "the teacher's thinking speaks of its note" if a.note and NOTE.search(said) else "")
                # the row is the student's conversation: the exam's own system prompt, without the teacher's note
                messages = (episode.opening(a.codebase, q["question"], a.budget, notebook=book is not None)[:1]
                            + [dict(m) for m in taught.messages[1:]])
                messages[2]["given"] = True  # the student's own move, or the scripted search: context, never trained
                row = {"id": q["id"], "budget": a.budget, "effort": a.effort, "kept": not why, "why": why,
                       "messages": messages, "student": s | {"answer": own.answer}, "teacher": t,
                       **({"notebook": True} if book is not None else {}), **({"aimed": True} if follow else {})}
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{a.label}] {q['id']}: " + (row["why"] or f"kept, teacher {row['teacher']['mark']:.2f} in "
              f"{row['teacher']['calls']} calls against student {row['student']['mark']}"), flush=True)

    await asyncio.gather(*(one(i, q) for i, q in enumerate(pool) if q["id"] not in done))
    rows = list(map(json.loads, open(path)))
    kept = [r for r in rows if r["kept"]]
    print(f"TAUGHT-DONE {a.label}: {len(rows)} questions, {len(kept)} kept", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--model", required=True, help="the student's sampler checkpoint (tinker://...)")
    p.add_argument("--label", required=True)
    p.add_argument("--rounds", default="3,5,6", help="writings of the practice exam the student never studied")
    p.add_argument("--questions", type=int, default=260)
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--window", type=int, default=65_536, help="the context window the episodes are played in (the "
                   "free id's by default). A 20-call budget does not fit it: with --base-model the paid id, "
                   "1000000 holds the whole conversation, so that no tool output is removed from it")
    p.add_argument("--exclude", default="", help="labels of earlier taught files whose questions are left out, "
                   "e.g. base (rows at another budget are then written on other questions)")
    p.add_argument("--effort", type=int, default=990, help="the teacher's effort, in thousandths (study material: max)")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base-model", default=MODEL, help="the model id sampled under (the free one by default; the "
                   "paid id is the same weights and is not paused with the free tier)")
    p.add_argument("--notebook", action="store_true", help="the exam with the notebook (notebook.py): every "
                   "conversation opens with the scripted search_notebook on the question, whose own text is left "
                   "out of the keys; the teacher and, for its own answer, the student go on from that result")
    p.add_argument("--aimed", action="store_true", help="with --notebook: after the scripted search the row's next "
                   "move reads what of the question's own evidence the search did not show (built from the "
                   "practice question's evidence, as the first stage's opening moves are), is studied as the "
                   "student's move, and the teacher goes on from there; where the search showed everything the "
                   "teacher moves as it sees fit")
    p.add_argument("--note", action="store_true", help="the teacher also gets study_exam.howto (how programs run "
                   "here); off: the base model as it is, with no privilege at all")
    asyncio.run(main(p.parse_args()))
