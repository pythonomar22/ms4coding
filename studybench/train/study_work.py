"""Worked answers: practice questions answered with the right code in view, checked by running, written up from
what ran.

usage: python -m studybench.train.study_work <codebase> [--answered 3] [--wide 4] [--samples 2] [--repairs 2]
           [--spare 3] [--effort 200] [--concurrency 48]
-> runs/study/<codebase>/worked.jsonl (resumable)

The answers of study-f2 (study_exam answer) were kept when their program exited 0. Read closely (NOTES.md, the
audits of 2026-11-28) two thirds of those programs assert nothing, half the write-ups state something the code does
not do, the thinking is the teacher's worries about what it could not see, and the teacher was always stopped at the
last scripted read, so the student stops there too and says it has no calls left when it has. Here:

1. The teacher may look things up. After the scripted opening move (the windows around the evidence) the base
   model has --spare more tool calls for what its program needs (a constructor, a signature) before it answers.
   The student is not shown that exploration: the definitions the teacher went on to read are folded into the
   opening move (five reads at most, the evidence first), so what is taught is one move that reads the evidence
   and what a program needs, and no sentence about a spent budget is ever studied.
2. The program must check the real code: the repository's code imported and used as a user uses it (rules.py), no
   copy of its logic, at least two asserts that check something (`x is not None` and `... or True` do not), every
   assert must run (contracts' coverage run), and it must not pass whatever the code in question does: it is run
   against mutants of the question's evidence lines (mutation.py) and has to stop passing on one. A failure goes
   back with the error, up to --repairs times. (Of study-f2's kept commerce programs 47% pass every such mutant
   and 14% catch one at an assert; of these, 3% and 78%.)
   A program that defines its own function or class of a name the question's evidence defines is turned away
   too: where the code is not exported the teacher re-implements it, and a sixth of OpenBot's programs did.
3. The write-up is written after the run, in the student's own conversation (that one move and its reads), with
   the program and what it printed in view. The answer is the write-up and the program that passed: no line
   numbers, no claim of having read or run anything, and no printed output (half of it was values no reader of
   the code could predict). (A comparison of the write-up with the question's points was tried and dropped: of
   seven write-ups it turned away, six were right and the point was wrong.)
   For closed book a second write-up is made from the studied facts about the evidence alone (--annotate).
4. The thinking the student studies is a short working written for that answer (the rule, the user's expectation
   checked, each case and its value), not the teacher's own.
Nothing but Inkling 2 Mini writes anything; the sandbox decides what is kept.
"""
import argparse
import ast
import asyncio
import collections
import hashlib
import json
import re

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import contracts, graph, mutation, rules
from ..practice.corpus import CORPORA
from . import episode, grade, search_probe, study_derive, study_set
from .study_exam import MOVE, OUT, REPAIR, first_turn, howto, located, say, turn, wide

TEACHER = ("\n\nThe code that decides this question has been read for you. Before you write the program, make sure you "
           "have seen the definition of everything it constructs or calls (a constructor's parameters, a function's "
           "signature, a fixture's fields): read it if you have not, and read nothing else. The program checks what "
           "the real code returns with at least two assert statements, and every one of them must run.")
NO_MORE = " You cannot read more code now: correct the program from what you have read."
WRITE_UP = ("A program for this question was run against the real code and passes:\n\n```\n{program}\n```\n\nIt printed:"
            "\n\n```\n{output}\n```\n\nWrite the explanation part of the answer; this program will follow it. Begin "
            "with the behaviour itself: what happens in the user's scenario and the rule in the code that produces it "
            "(name the function and its file, no line numbers), then each thing the question asks, with the exact "
            "values and messages. At most {words} words. State only what the code you read and that output show. Do "
            "not narrate the program or refer to a run or to printed output; do not hedge; say nothing of this "
            "message, a correction, an earlier attempt, tools or reads. No tools are available now: reply with the "
            "explanation only.")
WORKING = ("The answer to the question is:\n\n{answer}\n\nWrite the working an expert has in mind between reading the "
           "code and writing that answer: the rule in the code that decides it (name the function), whether what the "
           "user expected holds, and for each case the question asks about, the value the code gives. At most "
           "{words} words, present tense, plain sentences, no heading. Do not mention this message, the answer, a "
           "printed output, tools, reads or budgets. No tools are available now: reply with the working only.")
CLOSED = ("From studying this repository you know this about the code the question concerns:\n{facts}\n\nA program "
          "for this question that was run against the real code and passes:\n\n```\n{program}\n```\n\nWrite the "
          "explanation part of a closed-book answer; that program will follow it. Begin with the behaviour itself and "
          "the rule that produces it (name the function and its file), then each thing the question asks that you "
          "know. Use only what bears on the question; where you know nothing, say nothing. At most {words} words. "
          "Write as someone who simply knows this much: never mention facts, recalling, guessing or what is not "
          "known, never describe the program or what it checks, no line numbers, nothing about this message or "
          "tools. No tools are available now: reply with the explanation only.")
RECALLED = 6  # facts a closed-book write-up is written from: what `sft --recite` has the student recall
TOO_LONG = "\n\nYour last draft had {n} words: this one must have at most {words}."
WORDS = {"write-up": (200, 330), "working": (110, 190)}  # words asked for, and the most accepted
# process talk: what a write-up or working may not say (the student would say it without its cause). Narrow on
# purpose: in these codebases "tool call", "the message" and "was wrong" are ordinary words about the code.
TALK = (r"\bI (have not|haven't|could not|couldn't|cannot|can't|did not|didn't|was not able to) (run|verif\w+|see|read|"
        r"check|confirm|inspect)|\bnot (shown|visible) (to me|here|in (the|my) (reads?|excerpts?|view))|\bin the file view\b|"
        r"\b(the|my) (two|three|four|five|\d+)? ?(reads|excerpts)\b|\badjust the names\b|\bif your (build|version|checkout) "
        r"differs\b|\bactual import path\b|\bread-only checkout\b|\b(no|out of) (more )?(tool calls?|tools|reads|calls) (left|"
        r"remaining|available)\b|\bused all (\w+ )?(tool calls?|calls|reads)\b|\b(tool|call) budget\b|\bthe note above\b|"
        r"\blines? \d+|\.(ts|tsx|js|py):\d+|\byou(['’]re| were| are) right\b|\bapolog\w+|\bmy mistake\b|"
        r"\bcorrect(ed|ion) (program|version|answer|code)\b|\b(previous|earlier|original) (answer|program|attempt|version|reply)\b")
COMMENT = re.compile(r"(?:^|(?<=\s))(#|//)[^\n]*|/\*.*?\*/", re.S | re.M)  # not the // of a URL
PROGRAM_TALK = re.compile(TALK, re.I)  # looked for in a program's comments only (`example.com:8080` is not a line number)
PROCESS = re.compile(
    TALK + r"|\bthis (message|note)\b|\bfirst (answer|attempt|reply)\b|\bas printed\b|\bnotes? to self\b|\b\d+ words\b|"
    r"^\W*(working|notes)\b[^.\n]{0,40}:|\b(printed|program|expected) output\b|\b(in|from|matching) the run\b|"
    r"\bthe run (above|below|output)\b|\boutput (shows|showed|confirms)\b|\bobserved:|\? No\b|"
    r"\b(the|this) (program|harness|script) (above|below|builds?|constructs?|creates?|exercises?|runs?|checks?|prints?|printed|"
    r"asserts?|drives?|sets up|shows?|demonstrates?|covers?|verif\w+)\b", re.I)
# what the patterns above let through (found reading the kept rows): second thoughts left in the text, talk of a
# draft or of what was shown, a note about the run
RESIDUE = re.compile(r"\b(the )?draft('s| program| answer| version)\b|\b(the|an) expert\b|\b(printed|observed) run\b|"
                     r"\bat least two assert\w*|(—|–|-|\.{3})\s*wait\b|\.{3}\s*actually\b|"
                     r"\bquestion-specific\b|\b(shown|visible|read) code\b|\b(the )?sample('s)? (run|program|output|call)\b|"
                     r"\bworth flagging\b|\bshould be dropped\b|\bbeyond the shown lines\b", re.I)
CODE_LINE = re.compile(r"^\s*(import |from [\w.]+ import |(async )?def |const |let )", re.M)  # a working is prose
VACUOUS = re.compile(r"\bor True\b|\bif False else\b|\|\|\s*true\b")  # an assert that cannot fail
NARRATES = re.compile(r"^\W*(the|this) (program|script|check|harness|demo\w*)\b", re.I)  # a write-up opens with the behaviour
# what a closed-book write-up may not say besides: anything about a program, or about the limits of what it knows
LIMITS = re.compile(r"\b(program|harness|script)\b|\b(supplied|stated|known|shown|recalled|studied|the|those|these) facts?\b|"
                    r"\bis silent\b|\brather than guess\w*|\bdoes not (prove|claim|assume|invent)\b|\bfrom memory\b|"
                    r"\bnot (exercised|asserted|established|stated|given|told|specified|known)\b|\bout of scope\b|\bI recall\b|"
                    r"\bas recalled\b|\bevidence trail\b", re.I)
EXITS = re.compile(r"\b(process\.exit|sys\.exit|os\._exit|exit)\(\s*0?\s*\)")
COPY = re.compile(r"(?<!not a )(?<!no )\b(copy of|copied from|mirrors? (of|the)|exact body of|same (logic|predicate) as|"
                  r"re-?implement\w*|reproduces the|replica of|verbatim from)\b", re.I)
COMMON = {"main", "run", "handler", "constructor", "__init__", "setup", "test", "check", "init", "start", "render"}
MUTANTS = 6  # mutants of a question's evidence lines a program is run against (it stops at the first one caught)
TS_TRIVIAL = re.compile(r"\|\|\s*true\b|[!=]==?\s*(undefined|null)\s*[,)]|,\s*(undefined|null)\s*\)|typeof\s+[\w.$]+\s*[!=]==?")


def program_of(name: str, text: str) -> str | None:
    """The answer's program: its last code block that imports the repository (an answer may end with a block of
    expected output, which is not the program); failing that, its last code block."""
    blocks = grade.FENCE.findall(text)
    using = [b for b in blocks if re.search(CORPORA[name].imports, b, re.M)]
    return (using or blocks or [None])[-1]


def checks(lang: str, program: str) -> int:
    """How many of the program's asserts check something. Not counted: `x is not None`, isinstance or hasattr
    alone, an expression compared with itself, a constant, anything `or True`, `x is None or x is not None`."""
    if lang != "python":
        lines = [ln for ln in program.splitlines() if re.search(contracts.ASSERTS[lang], ln)]
        return sum(not TS_TRIVIAL.search(ln) for ln in lines)
    try:
        tests = [n.test for n in ast.walk(ast.parse(program)) if isinstance(n, ast.Assert)]
    except SyntaxError:
        return 0

    def empty(t: ast.expr) -> bool:
        if isinstance(t, ast.BoolOp):
            parts = [ast.unparse(v) for v in t.values]
            either = isinstance(t.op, ast.Or) and ("True" in parts or any(
                p.replace(" is not ", " is ") in parts for p in parts if " is not " in p))
            return either or all(empty(v) for v in t.values)
        if isinstance(t, ast.Compare) and len(t.ops) == 1:
            left, right = ast.unparse(t.left), ast.unparse(t.comparators[0])
            return left == right or (isinstance(t.ops[0], (ast.IsNot, ast.NotEq)) and right == "None")
        return isinstance(t, ast.Constant) or (isinstance(t, ast.Call)
                                               and ast.unparse(t.func) in ("isinstance", "hasattr", "callable"))
    return sum(not empty(t) for t in tests)


def replica(name: str, program: str, evidence: list[dict]) -> str:
    """The name of a function or class the program defines for itself that the question's evidence defines ('' when
    none): a local copy of the code under test, which then is not tested."""
    names = {n["name"] for n in graph.load(name)["nodes"].values() if n["kind"] != "file" and any(
        n["path"] == e["path"] and n["start"] <= e["end"] and e["start"] <= n["end"] for e in evidence)}
    for w in sorted(names - COMMON):
        if len(w) > 3 and re.search(rf"^\s*(export\s+)?(async\s+)?(def|class|function)\s+{re.escape(w)}\b|"
                                    rf"^\s*(const|let|var)\s+{re.escape(w)}\s*=\s*(async\s*)?(\(|function\b)", program, re.M):
            return w
    return ""


_kills: dict[tuple, str] = {}


async def kills(name: str, program: str, evidence: list[dict]) -> str:
    """What mutants of the question's evidence lines do to the program: 'caught' (it fails at one of its own checks),
    'changed' (it stops passing some other way), 'unaffected' (it passes them all: it does not test that code), or
    'none' (no mutant could be made of those lines)."""
    key = (name, program, json.dumps(evidence, sort_keys=True))
    if key not in _kills:
        nodes = [{"path": e["path"], "start": e["start"], "end": e["end"], "qual": ""} for e in evidence]
        seed = hashlib.sha256(program.encode()).hexdigest()[:12]
        v = await mutation.verify(name, program, nodes, seed, 5.0, MUTANTS, stop_first=True)
        _kills[key] = "caught" if v["verified"] else "changed" if any(mutation.changed(t) for t in v["tried"]) \
            else "unaffected" if v["tried"] else "none"
    return _kills[key]


def primary(evidence: list[dict]) -> list[dict]:
    """The evidence in the file that holds most of its lines: the code the question mainly rests on."""
    lines = collections.Counter()
    for e in evidence:
        lines[e["path"]] += e["end"] - e["start"] + 1
    return [e for e in evidence if e["path"] == lines.most_common(1)[0][0]]


async def checked(name: str, text: str, evidence: list[dict] | None = None) -> tuple[str, str]:
    """(why the answer's program does not count, what it printed): '' when it imports and uses the repository's code
    within the practice rules, copies none of it, has two asserts that check something, ends by itself, every
    assert ran and passed, and (given the question's `evidence`) it stops passing on some mutant of those lines and
    on some mutant of the file that holds most of them."""
    program, corpus = program_of(name, text), CORPORA[name]
    if program is None:
        return "the answer has no program in a code block", ""
    if not re.search(corpus.imports, program, re.M):
        return f"the program does not import the repository's code ({corpus.import_hint})", ""
    if broken := rules.problems(name, program):
        return broken[0], ""
    if checks(corpus.lang, program) < 2:
        return ("the program needs at least two assert statements that check a value the real code returned "
                "(`is not None`, isinstance and `or True` check nothing)"), ""
    if EXITS.search(program):
        return "the program ends itself with an exit call: let it run to its end", ""
    if VACUOUS.search(program):
        return "the program has a check that cannot fail (`or True`, `if False else`): remove it or make it check", ""
    if COPY.search(program) or (own := replica(name, program, evidence or [])):
        return ("the program tests a copy of the repository's logic" + (f" (its own `{own}`)" if not COPY.search(program) else "")
                + ": call the repository's own code"), ""
    if talk := PROGRAM_TALK.search(" ".join(m.group(0) for m in COMMENT.finditer(program))):
        return (f"the program's comments talk about reading or guessing the code (\"{talk.group(0)}\"): state only "
                "what it does"), ""
    code, output = await contracts.run_checked(name, program, coverage=True, stdout_only=True)
    if code == 0 and evidence and (tier := await kills(name, program, evidence)) in ("unaffected", "none"):
        return ("the program still passes when the code the question is about is changed: its checks must depend on "
                "what that code does" if tier == "unaffected" else
                "nothing in the lines the question rests on can be tested by running"), output
    if code == 0 and evidence and len({e["path"] for e in evidence}) > 1 and \
            await kills(name, program, primary(evidence)) == "unaffected":
        return (f"the program still passes when the main code the question is about ({primary(evidence)[0]['path']}) "
                "is changed: its checks must depend on what that code does"), output
    return ("" if code == 0 else f"exit {code}:\n{output[-1200:]}"), output


def assembled(name: str, explanation: str, program: str) -> str:
    """The answer: the explanation, then the program that passed."""
    return f"{explanation.strip()}\n\n```{CORPORA[name].language.lower()}\n{program.strip()}\n```"


def folded(name: str, opening: dict, later: list[dict]) -> dict:
    """The opening move with the reads the teacher made afterwards folded in: the same windows, then each later
    read_file window that mostly shows lines no earlier one does, up to MOVE reads; the thinking says where each is."""
    windows = [json.loads(c["function"]["arguments"]) for c in opening["tool_calls"]]
    extra = []
    for message in later:
        for path, lo, hi in search_probe.requested(message):
            if hi < lo:
                continue  # a window the teacher asked for backwards: the read failed
            seen = set().union(*(range(w["start_line"], w["end_line"] + 1) for w in windows + extra if w["path"] == path))
            if len(windows) + len(extra) < MOVE and 2 * len(set(range(lo, hi + 1)) - seen) > hi - lo + 1:
                extra.append({"path": path, "start_line": lo, "end_line": hi})
    if not extra:
        return opening
    places = [text for _, text in located(name, [{"path": w["path"], "start": w["start_line"], "end": w["end_line"]}
                                                  for w in extra])]
    return turn(opening["reasoning_content"].rstrip(".") + "; ", places, windows + extra)


def clean(text: str | None, most: int) -> str:
    """Why a write-up or working is not usable ('' when it is): too long, a code block, or talk of the process."""
    if not text or not text.strip():
        return "empty"
    if len(text.split()) > most:
        return f"{len(text.split())} words"
    return "a code block" if "```" in text else "process talk" if PROCESS.search(text) or RESIDUE.search(text) else ""


def sound(row: dict) -> bool:
    """Whether a kept row is fit to study as it is. Rows written before a check existed are not rewritten; this
    turns away what the checks now would: a read in the move that failed, a working that is code or carries
    process residue, a write-up that does, a program with a check that cannot fail or one that passes every mutant
    of the file its question mainly rests on (`main`, from --annotate)."""
    final = row["messages"][-1]
    prose = final["content"].split("```")[0] + "\n" + (final.get("reasoning_content") or "")
    return not (RESIDUE.search(prose) or CODE_LINE.search(final.get("reasoning_content") or "")
                or VACUOUS.search(row.get("program") or "") or row.get("main") == "unaffected"
                or any(m["role"] == "tool" and m["content"].startswith("Error:") for m in row["messages"]))


async def written(sampler, read: list[dict], ask: str, kind: str, seed: int, a, accept=None,
                  limits: tuple[int, int] | None = None) -> tuple[str | None, str]:
    """(a clean reply to `ask` in the conversation `read`, the last draft turned away): three tries, the word limit
    restated after a draft that was too long. `accept(text)` may turn a clean draft away with a reason; `limits`:
    the words asked for and the most accepted, when not the kind's own."""
    words, most = limits or WORDS[kind]
    note, rejected = "", ""
    for attempt in range(3):
        reply = await say(sampler, read + [{"role": "user", "content": ask + note}], seed + attempt, a.effort, a.max_tokens)
        text = (reply or {}).get("content", "").strip()
        why = clean(text, most) or (await accept(text) if accept else "")
        if not why:
            return text, rejected
        rejected = f"[{why}] {text[:500]}"
        note = TOO_LONG.format(n=len(text.split()), words=words) if why.endswith("words") else ""
    return None, rejected


async def work(name: str, a) -> None:
    load_dotenv(ROOT / ".env")
    out = OUT / name
    path = out / a.out
    done = {(r["id"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    questions = [q for q in map(json.loads, open(out / "questions.jsonl")) if q.get("round", 1) == 1
                 and int(q["id"].rsplit("#", 1)[1]) < (a.wide if wide(q) else a.answered)]
    questions = questions[:a.limit or None]
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=a.base_model)
    extra, private = howto(name) + TEACHER + (study_derive.DERIVE if a.real else ""), str(ROOT.parent)
    counts, gate = collections.Counter(), asyncio.Semaphore(a.concurrency)
    print(f"[{name}] {len(questions)} questions x {a.samples} answers ({len(done)} done)", flush=True)

    async def one(q: dict, k: int):
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|{k}|work".encode()).digest()[:4], "big") % 2**30
        budget = 5 if seed % 2 else 20  # the student's: neither budget is learned as a habit
        opening = first_turn(name, q["evidence"], tidy=True)
        row = {"id": q["id"], "sample": k, "budget": budget, "runs": False, "repairs": 0, "problem": ""}
        async with gate:
            ep = await episode.play(sampler, name, q["question"], len(opening["tool_calls"]) + a.spare, a.max_tokens,
                                    65_536, system_extra=extra, first_turn=opening, effort=a.effort,
                                    final_effort=a.effort, seed=seed, record_api_errors=True)
            first = ep.messages[-1]
            if ep.failed or ep.truncated or first.get("tool_calls") or not (first.get("content") or "").strip():
                counts["no answer"] += 1
                return
            messages, final = list(ep.messages), first
            problem, output = await checked(name, final["content"], q["evidence"])
            while problem and row["repairs"] < a.repairs:
                row["repairs"] += 1
                messages.append({"role": "user", "content": REPAIR.format(problem=problem) + NO_MORE})
                reply = await say(sampler, messages, seed + row["repairs"], a.effort, a.max_tokens)
                if reply is None:  # no answer (it asked for a tool): the next round asks again
                    messages.pop()
                    continue
                messages.append(reply)
                final, (problem, output) = reply, await checked(name, reply["content"], q["evidence"])
            explanation = working = None
            program = program_of(name, final["content"])
            if problem and program:
                row["failed_program"] = program  # kept to see what the checks turn away
            if not problem:
                # a library's warning names this machine's paths: such a line (and its source line) is not the program's
                lines = output.splitlines()
                output = "\n".join(ln for i, ln in enumerate(lines) if private not in ln
                                   and not (i and private in lines[i - 1] and ln.startswith(" ")))
                row |= {"program": program, "output": output[-3000:],  # kept even if no write-up comes of it
                        "mutants": await kills(name, program, q["evidence"])}
                # the student's conversation: one move (the evidence and what the teacher looked up), its real reads
                move = folded(name, opening, [m for m in ep.messages[3:] if m["role"] == "assistant"])
                shown = [{"role": "tool", "tool_call_id": c["id"], "content":
                          await episode.repo(name).call(c["function"]["name"], c["function"]["arguments"])}
                         for c in move["tool_calls"]]
                read = ep.messages[:2] + [move] + shown
                row |= {"explored": ep.tool_calls - len(opening["tool_calls"]),
                        "folded": len(move["tool_calls"]) - len(opening["tool_calls"])}

                async def opens(text: str) -> str:
                    return "opens with the program" if NARRATES.search(text) else ""
                ask = WRITE_UP.format(program=program, output=output[-3000:], words=WORDS["write-up"][0])
                explanation, rejected = await written(sampler, read, ask, "write-up", seed + 50, a, opens)
                if explanation and a.real:  # the teacher's own reasoning, whole, if it is fit to study
                    answer = assembled(name, explanation, program)
                    thinking = (first.get("reasoning_content") or "").strip()
                    reads = "\n".join(m["content"] for m in shown)
                    unfit = study_derive.problem(thinking, "```\n```", reads)
                    working, rejected = (None, f"[{unfit}] {thinking[:300]}") if unfit else (thinking, "")
                    if unfit:
                        problem = f"reasoning not fit: {unfit}"
                elif explanation:
                    answer = assembled(name, explanation, program)
                    ask = WORKING.format(answer=answer, words=WORDS["working"][0])
                    working, rejected = await written(sampler, read, ask, "working", seed + 60, a)
                if not working:
                    problem, row["rejected"] = (problem or ("no clean working" if explanation else "no clean write-up")), rejected
        counts["runs" if not problem else "fails"] += 1
        counts["repaired"] += bool(row["repairs"] and not problem)
        row |= {"runs": not problem, "problem": problem[:300]}
        if not problem:  # the exam's prompt, the one move, its reads, the working, the answer
            row["messages"] = episode.opening(name, q["question"], budget) + [move] + shown + [
                {"role": "assistant", "reasoning_content": working, "content": answer}]
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    await asyncio.gather(*(one(q, k) for q in questions for k in range(a.samples) if (q["id"], k) not in done))
    print(f"[{name}] worked answers: {dict(counts)}", flush=True)


async def annotate(name: str, a) -> None:
    """Complete rows written by an earlier version of this stage: the mutation result (a program that passes every
    mutant no longer counts), and for each question's first answer the closed-book write-up."""
    load_dotenv(ROOT / ".env")
    path = OUT / name / a.out
    rows = [json.loads(line) for line in open(path)]
    questions = {q["id"]: q for q in map(json.loads, open(OUT / name / "questions.jsonl"))}
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=a.base_model)
    known = study_set.studied_facts(name, a.units, a.per_unit)
    gate, cpu = asyncio.Semaphore(a.concurrency), asyncio.Semaphore(6)

    async def one(row: dict):
        q = questions[row["id"]]
        if "mutants" not in row:
            async with cpu:
                row["mutants"] = await kills(name, row["program"], q["evidence"])
            if row["mutants"] == "unaffected":
                row |= {"runs": False, "problem": "the program still passes when the code the question is about is changed"}
                row.pop("messages", None)
        if row["runs"] and "main" not in row and len({e["path"] for e in q["evidence"]}) > 1:
            async with cpu:  # evidence in several files: does the program depend on the main one?
                row["main"] = await kills(name, row["program"], primary(q["evidence"]))
        if row["runs"] and row["sample"] == 0 and "closed" not in row:
            async with gate:
                row["closed"] = await closed_book(sampler, name, q, row, known, a)
    await asyncio.gather(*(one(r) for r in rows if r.get("program")))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[{name}] mutants of the evidence: {dict(collections.Counter(r.get('mutants') for r in rows if r.get('program')))}; "
          f"of its main file, where there are several: {dict(collections.Counter(r['main'] for r in rows if 'main' in r))}; "
          f"closed-book write-ups: {sum(bool(r.get('closed')) for r in rows)}; "
          f"sound: {sum(sound(r) for r in rows if r['runs'])} of {sum(r['runs'] for r in rows)}", flush=True)


async def closed_book(sampler, name: str, q: dict, row: dict, known: dict, a) -> str:
    """The answer as it can be given closed book: an explanation written from the studied facts about the evidence
    and the program alone ('' when no fact is about it or no clean one came)."""
    facts = study_set.recited("", q["evidence"], known, RECALLED).strip()
    if not facts:
        return ""
    seed = int.from_bytes(hashlib.sha256(f"{q['id']}|closed".encode()).digest()[:4], "big") % 2**30
    words = min(WORDS["write-up"][0], 60 + 35 * facts.count("\n- ") + 35)  # a few facts make a short explanation
    ask = CLOSED.format(facts=facts, program=row["program"], words=words)

    async def knows(text: str) -> str:
        said = LIMITS.search(text)
        return f"talks of the program or of what it does not know (\"{said.group(0)}\")" if said else ""
    text, _ = await written(sampler, episode.opening(name, q["question"], 0), ask, "write-up", seed, a, knows,
                            (words, int(1.6 * words)))
    return assembled(name, text, row["program"]) if text else ""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("--answered", type=int, default=3, help="answer each narrow group's first N questions")
    p.add_argument("--wide", type=int, default=4, help="answer each wide group's first N questions")
    p.add_argument("--samples", type=int, default=2, help="answers per question")
    p.add_argument("--repairs", type=int, default=2, help="corrections of an answer whose program fails")
    p.add_argument("--spare", type=int, default=3, help="tool calls the teacher has after the opening move")
    p.add_argument("--effort", type=int, default=200, help="the teacher's reasoning effort, in thousandths")
    p.add_argument("--max-tokens", type=int, default=12_000, help="per call")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (a trial run)")
    p.add_argument("--base-model", default=MODEL, help="the model id sampled under (the free one by default; the "
                   "paid id is the same weights and is not paused with the free tier)")
    p.add_argument("--annotate", action="store_true", help="only complete rows: mutation result, closed-book write-up")
    p.add_argument("--real", action="store_true",
                   help="the thinking studied is the teacher's own final reasoning (told to derive the answer from the "
                        "code read: study_derive.DERIVE), kept whole if fit, instead of a working written after the "
                        "answer; only first-try answers (use --repairs 0)")
    p.add_argument("--out", default="worked.jsonl", help="file written under runs/study/<codebase>/")
    p.add_argument("--units", type=int, default=0, help="--annotate: the facts studied, as sft --units (a large codebase)")
    p.add_argument("--per-unit", type=int, default=0, help="--annotate: as sft --per-unit")
    a = p.parse_args()
    asyncio.run(annotate(a.codebase, a) if a.annotate else work(a.codebase, a))
