"""Forward answers: the worked answers rewritten so that the thinking derives the answer before it is written and the
program asserts each thing the question asks (step 2 of the plan of record, docs/plan-2026-11-30.md).

usage: python -m studybench.train.study_forward <codebase> [--limit N] [--skip N] [--effort 990] [--repairs 3]
           [--tries 6] [--concurrency 24] [--out forward.jsonl] [--start earlier.jsonl] [--salt forward]
-> runs/study/<codebase>/forward.jsonl (resumable; `sft --worked --derived forward` studies its rows as the with-tools
   answers in place of the worked ones; every other example is unchanged). `--start`: an earlier run's file; each
   of its rows is taken up from the last step that stands under today's checks (its program, a derivation draft, the
   whole row) instead of being written again. With `--standing` nothing is written again: the output is the kept
   rows of `--start` that stand whole (the set to study after a change of the checks).

Why (NOTES.md, 2026-11-30 and 12-02): with the evidence on screen the recitation adapters earn 0.63-0.70 of a claim's
credit where the unstudied model earns 0.85-0.88. Their answers' thinking is a working written after the answer that
restates a rule (6 of 7 read trace no input through the code) and never lists what was asked (0% of trials; the
unstudied model 85-87%); a requested check left out and a program that contradicts its prose are the two largest
losses read in their rollouts. Swapping in study-f2's long free thinking (arm A) raised k5 and cost alike. Two earlier
attempts at this step had the teacher answer the question again and failed (derived-v1 taught stopping and leaked the
teacher's context; the second kept 0 of 30 rows). Here nothing is answered again: an answer that already passed is
rewritten, and the interpreter checks the rewrite.

From a worked row (study_work: a program that ran against the real code and stops passing on a mutant of the
question's evidence, in the student's own conversation of one move and its reads), the same base model at maximum
effort writes the final turn again in four steps:

1. Asked and checked (COVER), with the program and what it printed in view. The behaviours the question asks about,
   as 2-6 short numbered lines that name what is asked (not its answer), and the program again with every numbered
   thing checked by an assert labelled with its number. Kept if the program passes the worked answers' checks again
   (study_work.checked: the repository's own code, asserts that run and check something, a mutant caught) and the
   rewrite changed nothing but asserts: every set-up line stays in order (imports may gain names), at most GROWTH new
   lines a thing (old asserts may be numbered, joined, made stronger or dropped: one on the program's own values
   checks nothing); every list line is a question (opens with a question word); no labelled assert compares against
   a value only the output shows (a number or an id in neither the code read nor the program's own inputs), reads a
   docstring, or appears in its own list line unless the question gives it. A failure goes back with the reason, up
   to --repairs times.
2. The derivation (TRACE), with the program in view but neither what it printed nor any explanation. One line a
   numbered thing: the function in the code read that decides it, the program's input traced through it, the value
   that results; then a `Program:` line with what the program imports, constructs and calls. Each line must state
   a value its own asserts expect (what stands beside ==, `in` or `is`: those asserts passed, so that value is what
   the real code gives) or leave it to the program where the deciding code was not read; code names must be in the
   conversation or the program; numbers, ids and quoted messages must be in the question, the code read or the
   program; every sum written out must be right; the Program line's modules must be the program's imports; nothing
   of a run, printed output, a budget, tools or the request. Up to --tries drafts.
3. The explanation, written after the run with what the program printed and the derivation in view: it follows the
   derivation into the answer, so it states what the derivation establishes and no value the derivation left to
   the program or that only the output shows (checked as the derivation's values are); no second thoughts, no talk
   of a run.
4. The model's own check (VERIFY), with the program's output in view: a list line not asked or stating an answer, a
   derivation line the code, the program or its output contradicts or that rests on what was not read, an assert
   that checks only what the program itself set, an explanation that disagrees with the derivation or states what
   it left open. What it finds goes back to the step it concerns (the list or an assert: COVER afresh from the
   program as it now is; a derivation line: TRACE again; the explanation: written again), and the steps after it
   run again, up to ROUNDS rounds.

The studied final turn is then: thinking = "Asked: ..." (the list), the numbered lines, the Program line; content =
the explanation and the program. Nothing but Inkling 2 Mini writes or checks anything; the sandbox and the model's own
check decide what is kept. A worked row that only a rule made after it was written turns away (a failed read,
residue, a copy of the code under test, a check that cannot fail) is not rewritten: changing asserts cannot mend it.

The pilots (2026-12-02; NOTES.md) set the limits. Without them the rewritten programs grew by a median of 28 lines
(one by 107) with 2.5 labelled asserts a thing, 4 of 17 asserted fixture figures no reader of the code could derive,
the lists named the steps of building a program, and the derivations ran to 320 words (first pilot). An independent
review of the second (15 kept): 8 good, 5 weak, 2 bad; lists stated conclusions in 12, two of them false; a rewrite
swapped the question's stand-in backend for the repository's mock; one dropped checks its explanation describes; one
asserted a docstring; two derivations stated wrong values (a sum, a note the code clips) beside right asserted ones.
The fourth pilot (checks after that review, a dropped row on any list or assert problem) kept 2 of 20: the model's own
check found real faults, some in the worked explanations themselves (a write called atomic that is not), and 9 calls
were lost to tool calls; hence the rounds, the calls asked again, and the explanation written again. The fifth kept
5 of 20 (tool calls again; template strings and paraphrased messages taken for faults: the writer now sees the code
as text, and those checks were loosened). The sixth kept 6 of 20, all sound on reading, but keeping every old assert
contradicted the model's check, which turns away asserts on the program's own values, and lists still stated
answers; hence old asserts may go, list lines must be questions, and COVER rounds restart from the current program.

The first full set (commerce, 12-03: 254 of 613 kept) was read by two independent reviewers (NOTES.md, "Inventory and
an eleventh reading"). The kept rows were sound (21 good, 5 weak, 0 bad of 26; 1 derivation line wrong of 142), and
the checks were at fault twice over. They turned away sound derivations (49 of 92 rejections read were the check's
mistake, 30 a cosmetic slip): a line was held to every constant in its asserts (call arguments, thresholds,
`is not None`), 0.80 was not 0.8, the code's own words ("this request") were taken for talk of the process. And they
let figures through: the reads were searched with the read tool's line numbers in them, so any number up to a
file's length counted as read. The explanation, written from the output before the derivation, stated values the
derivation had honestly left to the program, and fed the derivation figures only the output shows. Hence: `shown`
(the code read without the tool's own text), `expected` (what a line is held to), numbers compared by value, the
derivation written before the explanation and the explanation held to it, and `--start`.
"""
import argparse
import ast
import asyncio
import builtins
import collections
import difflib
import functools
import hashlib
import json
import re

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import CODEBASES, MODEL, ROOT
from ..practice import rules
from ..practice.corpus import CORPORA
from . import render, study_derive, study_work
from .study_exam import OUT

ASKED = (2, 6)        # numbered things a question's list may have
ITEM_WORDS = 12       # most words in one of them (8 are asked for; 11-13 turned away 10 rows of the first 40)
GROWTH = 3            # lines the program may grow by for each numbered thing
SLACK = 2             # old set-up lines or imported names a rewrite may change or drop (a `try:` turned into a check
                      # of the raise, a variable only a removed print used): the program is run and checked again
WORDS = (200, 300)    # the derivation: words asked for, and the most accepted (260 turned away 50 sound drafts)
PROGRAM_WORDS = 55    # most words in its Program line (40 are asked for)
SMALL = 20            # a whole number up to this needs no source: a count anyone can make
ASKS = 3              # times a call is made again when the reply calls a tool or ends in thinking (not a draft)
ROUNDS = 4            # rounds of COVER / TRACE / explanation / VERIFY a row may take
DRAFTS = 4            # drafts of the explanation in one round, each told why the last was turned away
LONG = 30             # characters past which an expected message may be stated in part
NUMBERS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
           "seventeen eighteen nineteen twenty").split()  # a small count may be written as a word
TEACHER = ("You know the {title} codebase well. The code shown in the conversation was read from it for the question. "
           "No tools are available in this conversation: answer in text only.")
COVER = ("A program for this question was run against the real code and passes:\n\n```\n{program}\n```\n\nIt printed:"
         "\n\n```\n{output}\n```\n\nFirst list the behaviours the question asks about (what it wants shown, checked "
         "or decided, not the steps of building a program): {lo} to {hi} numbered lines in the question's order, at "
         "most 8 words each; put closely related things on one line. Each line is a question that names what is "
         "asked, not its answer, and begins with a question word: write \"which read does a mixed message pin\", not "
         "\"a mixed message pins search_policies\". "
         "Then give the program again, changed only so "
         "that every numbered thing has one assert (two at most) that checks the exact value the real code returns "
         "for it, with a message that starts with the thing's number in parentheses, like this: {example}\nWhere the "
         "program already checks a thing, give that assert its number; where it only prints the thing or leaves it "
         "out, add an assert. An assert checks what the code does, never its documentation (no docstrings). An "
         "assert may compare only against a value that the code you read states or that "
         "follows from the program's own inputs: where the expected value is a figure from the repository's own "
         "data, compute it in the program from that data or assert the relation instead (equal, unchanged, "
         "smaller), never the figure as printed. An assert that only checks a value the program itself set (a "
         "constant it chose, a variable it assigned) checks nothing: make it check what the code returned, or remove "
         "it. Change nothing else: keep every line that is not an assert exactly as it is (set-up, calls, loops; "
         "imports may gain names); no new scenarios; at most {growth} added lines for each numbered thing besides the "
         "asserts.\n\nNo tools are available now: reply "
         "with the numbered list, then the whole program in one code block, and nothing else.")
EXAMPLE = {"python": '`assert total == 3, "(2) the total counts every match"`',
           "ts": '`assert.equal(total, 3, "(2) the total counts every match")`'}
AGAIN = ("That cannot be used: {problem}\n\nGive the numbered list and the whole program again, corrected. The program "
         "must use the repository's real code, run offline exactly as written, every assert must run, and every "
         "numbered thing needs an assert whose message starts with its number.")
TRACE = ("The question asks about these things:\n{asked}\n\nThis program for it was run against the real code and "
         "passes; the assert numbered for each thing holds the value the real code gives:\n\n```\n{program}\n```\n\n"
         "Write the derivation an expert works out after reading the code and before writing any program; it must "
         "arrive where those asserts do. One line "
         "for each numbered thing, starting with its number: the function in the code read that decides it, the "
         "input the program will give it, traced through that code to the exact value, state or message that "
         "results. State only values the code read or the program's own inputs give; write any arithmetic out as a "
         "sum (500 - 204 = 296); only where the code that decides something was not read (a read cut at its size "
         "limit shows nothing past the cut), name the function that decides it and leave its value to the program, "
         "as in \"the order comes from build_tools; the program will show it\": what the code read does decide, "
         "work out. "
         "Then one last line that starts with `Program:` and names what the program will import (with the "
         "module), construct and call, in at most 40 words. At most {words} words in all: short lines, present or "
         "future tense. It is reasoning done before anything is written or run: never mention a run, printed "
         "output, an existing program or assert, this message, tools, reads or budgets; no line numbers; no code "
         "block. No tools are available now: reply with the numbered lines and the Program line only.")
CLOSE = "Then the program, with an assert for each of these."
# the explanation follows the derivation into the answer (study_work's WRITE_UP, with the derivation in view and
# held to it: the first full set's explanations stated values their derivations had left to the program)
WRITE_UP = ("A program for this question was run against the real code and passes:\n\n```\n{program}\n```\n\nIt printed:"
            "\n\n```\n{output}\n```\n\nThe reasoning worked out from the code read, before the program was written:\n\n"
            "{derivation}\n\nWrite the explanation part of the answer; it follows that reasoning, and this program "
            "will follow it. Begin with the behaviour itself: what happens in the user's scenario and the rule in the "
            "code that produces it (name the function and its file, no line numbers), then each thing the question "
            "asks, with the exact values and messages the reasoning arrives at. State only what the reasoning "
            "establishes and that output bears out. Where the reasoning leaves a value to the program (the code that "
            "decides it was not read), name the function that decides it and say no more of it; do not state a "
            "figure that only the output shows either (the repository's data, an id or a date made when the program "
            "ran). Never remark on what is left out, unknown or not established: leave it out. At most {words} "
            "words. Do not narrate the program or say what it checks, and do not refer to a run or to printed "
            "output; do not hedge; say nothing of this message, of the reasoning as a text, a correction, an earlier "
            "attempt, tools or reads. No tools are available now: reply with the explanation only.")
# what an explanation may not say of how the answer came about (the pilots of 12-03: "an unread helper", "outside
# the read window; the reasoning establishes the rules, not their numbers"; the review of the first 30 rows: "decided
# by the program", "Output bears this out", "not defined in the read", "in the constructed run", and a derivation's
# own "left to the program"): it names what decides a value and stops
ASIDE = re.compile(r"\bthe (reasoning|derivation)\b|\bunread\b|\bread window\b|\b(not|never) (been )?read (here|above|so)\b|"
                   r"\b(outside|beyond) the established\b|\bnot established\b|\bdecided by the program\b|"
                   r"\bnothing (further|more|else) (is|was) established\b|\bpart of the read\b|\bnot merely\b|"
                   r"\bthe read (shows?|showed|covers?|covered|ends?|ended|stops?|stopped)\b|"
                   r"\b(is|are|was|were) not stated (here|by|in)\b|\bno (other |more |further )?\w+ (is|are) (stated|reported)\b|"
                   r"\bso none (is|are) (stated|reported)\b|\bno \w+ claim is made\b|\(not read\)|\bwhich (was|were) not read\b|"
                   r"\b(the|these|those) excerpts?\b|\bCorrection:|\bthat is all the \w+ establish\w*\b|"
                   r"\boutput bears\b|\bbears? (this|that|it|them) out\b|\bin the (read|reads)\b|\bin the \w+ run\b|"
                   r"\bnot (defined|shown|visible|included) in the (read|reads|code read|excerpt)\b|"
                   r"\b(code|helper|function|file|data) (that )?(was|is|were|are)(n't| not) read\b|"
                   r"\b(outside|past|beyond) the (read|reads|window|cut)\b", re.I)
# a derivation line that leaves its value to the program, as TRACE asks where the deciding code was not read
DEFERS = re.compile(r"\bthe program will (show|give|tell|settle|reveal|confirm|decide)\b|\b(left|leave|leaves|leaving) "
                    r"((it|that|this|them|those|(its|the|their) \w+) )?to the program\b|\bto the program\b|"
                    r"\b(the )?program (shows|supplies|gives)\b", re.I)  # "unread, program shows items"
# the read tool's own text in a read: its header, its line-number column, the note at a cut (tools.read_file)
TOOL_TEXT = re.compile(r" \(lines \d+-\d+ of \d+\)$|^\.\.\. \[cut at the size limit: continue from line \d+\]$", re.M)
GUTTER = re.compile(r"^ *\d+  ", re.M)
NUMBER = re.compile(r"(?<![\w.])(0[oO][0-7]+|0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?)(?![\w]|\.\d)")
DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")
TOKEN = re.compile(r"(?<![\w.])[\w-]*\d[\w-]*(?!\.\d)")  # a word with a number in it; not the halves of a decimal
COUNTED = {0: "zero|no|none|nothing|empty|never", 1: "one|once|single", 2: "two|twice|both"}  # a small count in words
ITEM = re.compile(r"^\s*(\d+)[.)]\s+(.+?)\s*$", re.M)
META = re.compile(r"\b(print|prints|printed|program|script|harness)\b", re.I)  # not "run" or "output": "does the
# guard run before the backend is built" and "which routes emit the same output" ask about the code
IMPORT_BLOCK = re.compile(r"^[ \t]*(?:from\s+[\w.]+\s+import\s*\([^)]*\)|import\s+(?:type\s+)?\{[^}]*\})", re.M)
QUESTION = re.compile(r"\W*(which|what|whether|how|when|where|why|who|whose|does|do|did|is|are|can|could|will|would|"
                      r"should|has|have)\b", re.I)
PART = re.compile(r"^\s*(?:(\d+)[.):]|\((\d+)\)[.:]?|(Program:))\s*", re.M)  # "1.", "1)", "1:", "(1)"
LABEL = re.compile(r"\((\d+)\)")
TS_ASSERT = re.compile(r"(?<![\w.])assert(?:\.\w+)*\s*\(")
TS_LITERAL = re.compile(r"""(?P<q>["'`])(?P<s>(?:\\.|(?!(?P=q)).)*)(?P=q)|(?<![\w.$])(?P<n>-?\d+(?:\.\d+)?)(?![\w.])|"""
                        r"""\b(?P<nil>null|undefined)\b""", re.S)
# what a derivation may not say besides study_work's process talk and study_derive's UNFIT: it is written with the
# program in view, and the student will not have one
HINDSIGHT = re.compile(r"\bprinted\b|\b(the|its|program'?s?) output\b|\boutput (is|shows|showed|confirms)\b|"
                       r"\bthe run\b|\b(was|were|been|when|once) run\b|\b(I|we|it) ran\b|\b(existing|given|above|"
                       r"earlier|verified|passing) program\b|\bprogram (above|given|shown)\b|\bthis (message|request)\b|"
                       r"\bas (asked|requested) (above|here)\b|\bat most \d+ words\b|\bassert (checks|holds)\b|"
                       r"\? No\b", re.I)
# a second thought left in an explanation that is kept as it is ("falls back to the capped list's... no, to ...")
# not "X — rather than Y" or "returns 404 — no fallback": prose (it turned away 3 of the first 15 explanations)
SECOND_THOUGHT = re.compile(r"(\.{3}|…|—|–)\s*(no\s*[,;:]|(wait|actually|sorry|hmm)\b)", re.I)
# arithmetic written out in a derivation: "4 - 2 - 2 = 1", "1200+800+400=2400", "round(21/280×100, 2) = 7.5",
# "(75 - 1)/(40 - 1) = 74/39 ≈ 1.9": the characters either side of an = or ≈ that can be arithmetic
ARITH = r"(?:round\(|[\d\s.,+\-−×*/()])+"
OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
MODULE = {"python": re.compile(r"(?<![\w.])([a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+)(?![\w(])"),
          "ts": re.compile(r"\./[\w./-]+")}
# the model's own check of a derivation before it is kept (the same model: valid machine studying). It sees what the
# program printed; the student never does, and nothing of this reply is studied.
VERIFY = ("Check the following before it is used to teach. Here is the program for this question that was run "
          "against the real code and passed:\n\n```\n{program}\n```\n\nIt printed:\n\n```\n{output}\n```\n\nThe answer "
          "explains it so:\n\n{explanation}\n\nThe asked list and the derivation written for it:\n\n{thinking}\n\nFind "
          "every problem of these kinds, using the code read above, the program and what it printed:\n"
          "LIST k: line k of the asked list is not something the question asks, or states an answer instead of "
          "naming what is asked.\n"
          "LINE k: derivation line k states a value, rule or step that the code read, the program or what it printed "
          "contradicts (arithmetic included), or states as known a value that comes from code or data that was not "
          "read.\n"
          "ASSERT k: the assert numbered k checks a value the program itself set, a constant it chose, or text, "
          "rather than what the repository's code returned for the program's input.\n"
          "EXPLAIN: the explanation disagrees with the derivation, the program or what it printed, or states a "
          "value that the derivation leaves to the program.\n"
          "Reply with one problem a line, each starting with its tag and saying what is wrong in a few words, or with "
          "exactly OK if there is none. No tools are available now.")
BUILTINS = {name.lower() for name in dir(builtins)} | {"builtins"}  # "builtins.ValueError" needs no source
# a program that guesses at the code: an import or a call tried again another way (the student would learn to guess)
GUESSES = re.compile(r"except\s*\(?[^:\n]*\b(ImportError|ModuleNotFoundError)\b|"
                     r"except\s*\(?[^:\n]*\bTypeError\b[^:\n]*:\s*(#[^\n]*)?\n\s*(continue|pass)\b")
# a verdict line may come as a list item or in bold ("- LINE 4: ...", "**ASSERT 1**: ..."): unread, it cost a round
VERDICT = re.compile(r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?\**(LIST|LINE|ASSERT|EXPLAIN)\b\s*(\d*)\**\s*[:.-]?\s*(.*)$", re.M)


def asked(text: str) -> tuple[list[str], str]:
    """(the numbered list a COVER reply opens with, why it cannot be used): numbers 1..n in order, ASKED[0] to
    ASKED[1] of them, each a short line."""
    items = ITEM.findall(text.split("```")[0])
    if [int(n) for n, _ in items] != list(range(1, len(items) + 1)) or not ASKED[0] <= len(items) <= ASKED[1]:
        return [], f"the reply must open with {ASKED[0]} to {ASKED[1]} lines numbered from 1"
    long = [t for _, t in items if len(t.split()) > ITEM_WORDS]
    if long:
        return [t for _, t in items], f"a numbered line has {len(long[0].split())} words: at most 8"
    if meta := [t for _, t in items if META.search(t)]:
        return [t for _, t in items], (f"the line \"{meta[0]}\" asks about the program, not the code: ask what the code "
                                       "does")
    if stated := [t for _, t in items if not QUESTION.match(t)]:
        return [t for _, t in items], (f"the line \"{stated[0]}\" does not ask: begin each line with a question word "
                                       "(which, what, whether, how, when, where, does, is ...)")
    return [t for _, t in items], ""


def calls(program: str) -> list[str]:
    """The source text of each assert call of a TypeScript program (to its closing parenthesis)."""
    out = []
    for m in TS_ASSERT.finditer(program):
        depth, quote, i = 1, "", m.end()
        while i < len(program) and depth:
            c = program[i]
            if quote:
                i += c == "\\"
                quote = "" if c == quote else quote
            elif c in "\"'`":
                quote = c
            else:
                depth += (c == "(") - (c == ")")
            i += 1
        out.append(program[m.start():i])
    return out


def literal(v) -> bool:
    """A value a derivation's line can be held to: a string of two characters or more, a number, None."""
    return v is None or (isinstance(v, str) and len(v) >= 2) or (isinstance(v, int | float) and not isinstance(v, bool))


def compared(test: ast.expr) -> list:
    """The literals an assert's test compares against: its constants, but not a key it only subscripts by."""
    keys = {id(c) for n in ast.walk(test) if isinstance(n, ast.Subscript) for c in ast.walk(n.slice)}
    return [c.value for c in ast.walk(test) if isinstance(c, ast.Constant) and id(c) not in keys and literal(c.value)]


def expected(test: ast.expr) -> list:
    """The literals an assert's test expects the code to give: what stands on either side of ==, `in` or `is` (a
    constant, or those a literal list, tuple, set or dict there holds). Not a call's arguments (`round(x, 1)`), a
    threshold (`> 0`), `is not None`, what must be absent (`!=`, `not in`) or a key: a derivation's line cannot be
    held to those (they turned away 37 sound drafts of 92 read in the first full set)."""
    def constants(node) -> list:
        if isinstance(node, ast.Constant):
            return [node.value]
        if isinstance(node, ast.JoinedStr):  # f"{pid} is out of stock": the words of the template
            return [part.value.strip() for part in node.values if isinstance(part, ast.Constant)]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            return [-node.operand.value] if isinstance(node.operand.value, int | float) else []
        parts = node.elts if isinstance(node, ast.List | ast.Tuple | ast.Set) else node.values if isinstance(node, ast.Dict) \
            else [node.body, node.orelse] if isinstance(node, ast.IfExp) else []
        return [v for part in parts for v in constants(part)]
    out = []
    conditions = {id(n) for c in ast.walk(test) for part in ([c.test] if isinstance(c, ast.IfExp) else c.ifs if isinstance(
        c, ast.comprehension) else []) for n in ast.walk(part)}  # `x if n == 0 else y`: a condition, not an expectation
    for node in ast.walk(test):
        if isinstance(node, ast.Compare) and id(node) not in conditions:
            sides = [node.left, *node.comparators]
            out += [v for i, op in enumerate(node.ops) if isinstance(op, ast.Eq | ast.In | ast.Is)
                    for side in sides[i:i + 2] for v in constants(side)]
    return [v for v in out if literal(v)]


def asserted(lang: str, program: str, take=compared) -> tuple[dict[int, list[list]], str]:
    """(number -> for each assert labelled with it (a message that starts "(n)"), its literals, and 0 -> for each
    assert without a number; the program without its assert statements: its inputs and calls). `take` (Python):
    which literals of an assert's test, `compared` (every one: what needs a source) or `expected`."""
    by, rest = collections.defaultdict(list), program
    if lang == "python":
        lines = program.splitlines()
        for node in ast.walk(ast.parse(program)):
            if not isinstance(node, ast.Assert):
                continue
            lines[node.lineno - 1:node.end_lineno] = [""] * (node.end_lineno - node.lineno + 1)
            msg = node.msg.values[0] if isinstance(node.msg, ast.JoinedStr) and node.msg.values else node.msg
            m = LABEL.match(msg.value) if isinstance(msg, ast.Constant) and isinstance(msg.value, str) else None
            by[int(m.group(1)) if m else 0].append(take(node.test))
        return dict(by), "\n".join(lines)
    for call in calls(program):
        rest = rest.replace(call, "")
        found = [f for f in TS_LITERAL.finditer(call) if not (f.group("q") and call[:f.start()].rstrip().endswith("["))]
        label = next((m for m in map(LABEL.match, (f.group("s") for f in found if f.group("q"))) if m), None)
        if not label and found and found[-1].group("q") and call[found[-1].end():].strip() == ")":
            found = found[:-1]  # an unnumbered assert's message, its last argument, is not a value it compares against
        values = [f.group("s") if f.group("q") else None if f.group("nil") else float(f.group("n")) for f in found
                  if not (f.group("q") and LABEL.match(f.group("s")))]
        by[int(label.group(1)) if label else 0].append([v for v in values if literal(v)])
    return dict(by), rest


def held(lang: str, program: str) -> dict[int, list[list]]:
    """What each numbered thing's derivation line is held to: for each of its asserts, the values the assert expects
    (expected()), or none when the program itself supplies them all. An id or a title the program set up comes back
    as given, and a line that states the rule need not repeat it (a third of the first full set's kept lines did
    not)."""
    by, rest = labelled(lang, program, expected)
    own = lambda v: v is not None and (v in rest if isinstance(v, str) else stands(v, rest))  # noqa: E731
    return {k: [lits if not all(map(own, lits)) else [] for lits in asserts] for k, asserts in by.items()}


def passed_in(lang: str, program: str) -> str:
    """The literals a Python program's asserts pass to the calls they make: its own inputs as much as a set-up
    line's are (`assert parse("camping tent").query == "camping tent"`)."""
    if lang != "python":
        return ""
    return "\n".join(repr(c.value) for node in ast.walk(ast.parse(program)) if isinstance(node, ast.Assert)
                     for call in ast.walk(node.test) if isinstance(call, ast.Call)
                     for arg in [*call.args, *(k.value for k in call.keywords)]
                     for c in ast.walk(arg) if isinstance(c, ast.Constant) and literal(c.value))


def labelled(lang: str, program: str, take=compared) -> tuple[dict[int, list[list]], str]:
    """asserted(), without the asserts that carry no number: those check something the list does not name (a setup
    step)."""
    by, rest = asserted(lang, program, take)
    return {k: v for k, v in by.items() if k}, rest


@functools.lru_cache(maxsize=256)
def numbers(text: str) -> frozenset[float]:
    """Every number that stands in `text` as a token of its own, by value: 0.80 is 0.8, 17,338.41 and 17_338.41 are
    17338.41, 0o600 is 384."""
    plain = re.sub(r"(?<=\d)[,_](?=\d{3}(?!\d))", "", text)
    return frozenset(float(int(t, 0)) if t[:2].lower() in ("0o", "0x") else float(t) for t in NUMBER.findall(plain))


def stands(v, text: str) -> bool:
    """Whether a number stands in `text` as a token of its own, whatever its sign and however it is written."""
    return abs(float(v)) in numbers(text)


def shown(student: list[dict]) -> str:
    """What the student has for a value: the question and the code its reads returned under each file's path,
    without the read tool's own numbers (the line range in each read's header, the line-number column, the note at
    a cut) and without the move's line ranges. The first full set's checks searched the raw conversation, so any
    number up to a file's length passed as read."""
    return student[1]["content"] + "\n" + "\n".join(
        GUTTER.sub("", TOOL_TEXT.sub("", m["content"])) for m in student if m["role"] == "tool")


def tokened(token: str, seen: str) -> bool:
    """Whether a token with a number in it has a source in `seen`: itself; with one number in it ("30-day"), that
    number; a run of numbers that is not a date ("800-100"), each of them. A token whose numbers are all small
    counts needs none ("step-2"), but for an id in capitals ("AN-1"), whose prefix must have been read."""
    found = re.findall(r"\d+", token)
    if token in seen:
        return True
    if re.fullmatch(r"\d+(?:-\d+)+", token) and not DATE.fullmatch(token):
        return all(int(d) <= SMALL or stands(int(d), seen) for d in found)
    if all(int(d) <= SMALL for d in found):
        prefix = re.match(r"[A-Z]{2,}-", token)
        return not prefix or prefix.group(0).lower() in seen.lower()
    return len(found) == 1 and stands(int(found[0]), seen)


def phrased(phrase: str, seen_words: str) -> bool:
    """Whether a message of three words or more has three of its words in a row in `seen_words` (plain()): the words
    of a template in the code, around the values filled in."""
    words = plain(phrase).split()
    return len(words) < 3 or not re.search(r"[A-Za-z]+\W+[A-Za-z]+\W+[A-Za-z]+", phrase) or any(
        " ".join(words[i:i + 3]) in seen_words for i in range(len(words) - 2))


def unsourced(by: dict[int, list[list]], seen: str) -> str:
    """Why a labelled assert's expected value could not be derived by the student ('' when all can): a number that is
    not a small count, a token of a string that holds a number (an id, a date, an amount: "AR-2102", "2026-06-08"), or
    a message of three words or more none of whose three-word runs is there, a shorter string with a word of four
    letters or more that is not (a tag "<merchant_data>" from a fence that was not read), or a link to a host that is not (a
    library's rendered error ends "For further information visit https://errors.pydantic.dev/2.13/..."), found
    neither in `seen` (the code read and the program's lines other than its asserts). A message filled in from a template in the code passes on the
    template's words; one from code past a read's cut, or from the output alone, does not."""
    known = set(plain(seen).split())
    for k, asserts in sorted(by.items()):
        for v in (v for lits in asserts for v in lits):
            words = plain(v).split() if isinstance(v, str) else []
            read = lambda w: w in known or w in BUILTINS or ("__" in w and all(q in known for q in w.split("__") if q))  # noqa: E731
            short = len(words) < 3 and not all(read(w) for w in words if len(w) >= 4 and not w.isdigit())
            number = isinstance(v, int | float) and not (v == int(v) and abs(v) <= SMALL) and abs(v) >= 1e-3  # not a
            tokens = TOKEN.findall(v) if isinstance(v, str) else []                              # tolerance (1e-09)
            links = [h for h in re.findall(r"https?://([^\s/:\"')]+)", v) if h not in seen] if isinstance(v, str) else []
            if (number and not stands(abs(v), seen)) or not all(tokened(t, seen) for t in tokens) or links or short or (
                    isinstance(v, str) and not phrased(v, plain(seen))):
                which = f"the assert for ({k})" if k else "an assert without a number"
                return (f"{which} compares against {v!r}, which is neither in the code read nor in the "
                        "program's own inputs: compute the expected value in the program from its inputs or from the "
                        "repository's data, or assert the relation instead")
    return ""


def covered(lang: str, program: str, n: int, before: str, context: str) -> str:
    """Why the program does not check the n numbered things as it should ('' when each number has a labelled assert,
    no label is outside 1..n, the program grew by at most GROWTH lines a thing over `before`, and every labelled
    assert's expected value, numbered or not, has a source in `context` (the question and the code read: shown()),
    the program's other lines or what its asserts pass to the calls they make)."""
    try:
        by, rest = asserted(lang, program)
    except SyntaxError:
        return "the program does not parse"
    unnumbered = by.pop(0, [])
    if stray := sorted(set(by) - set(range(1, n + 1))):
        return f"an assert is numbered ({stray[0]}), which is not in the list"
    if missing := [k for k in range(1, n + 1) if k not in by]:
        return "no assert checks thing " + ", ".join(f"({k})" for k in missing)
    if (grown := len(program.splitlines()) - len(before.splitlines())) > GROWTH * n:
        return (f"the program grew by {grown} lines: change only the asserts, at most {GROWTH} added lines for each "
                "numbered thing, no new scenarios")
    if "__doc__" in program:
        return "the program reads a docstring: check what the code does, not what its documentation says"
    if GUESSES.search(program):
        return "the program guesses at an import or a call and tries again another way: use the names the code read shows"
    return rewritten(lang, before, program, n) or unsourced(
        by | {0: unnumbered}, "\n".join((context, rest, passed_in(lang, program))))


def answered(items: list[str], by: dict[int, list[list]], question: str) -> str:
    """Why the asked list states answers ('' when it does not): a numbered line that holds a value its own asserts
    compare against (a string of three characters or more, or a number that is not a small count) which the question
    itself does not mention. The list opens the studied thinking, before anything is derived."""
    for k, item in enumerate(items, 1):
        for v in (v for lits in by.get(k, ()) for v in lits):
            said = (isinstance(v, str) and len(v) >= 3 and v.lower() in item.lower() and v.lower() not in question.lower()) \
                or (isinstance(v, int | float) and not (v == int(v) and abs(v) <= SMALL) and stands(abs(v), item)
                    and not stands(abs(v), question))
            if said:
                return (f"line ({k}) of the list gives the answer ({v!r}): each line names what is asked, not what "
                        "the code gives")
    return ""


def body(lang: str, program: str) -> list[str]:
    """The program's lines other than its asserts, prints, comments and blank lines, each with its spaces taken out:
    what the program sets up and calls."""
    _, rest = labelled(lang, program)
    rest = IMPORT_BLOCK.sub(lambda m: " ".join(m.group(0).split()), rest)  # an import over several lines is one
    skip = re.compile(r"^(print\(|console\.log\(|#|//|$)")
    return [re.sub(r"\s+", "", ln) for ln in rest.splitlines() if not skip.match(ln.strip())]


def checks_of(lang: str, program: str) -> list[str]:
    """What each assert of the program tests, spaces taken out (Python: each conjunct of a test; TypeScript: an assert
    call without its message), to find again in a rewrite."""
    if lang == "python":
        out = []
        for node in ast.walk(ast.parse(program)):
            if isinstance(node, ast.Assert):
                parts = node.test.values if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And) else [node.test]
                out += [re.sub(r"\s+", "", ast.unparse(p)) for p in parts]
        return out
    out = []
    for call in calls(program):
        found = [f for f in TS_LITERAL.finditer(call) if f.group("q")]
        last = found[-1] if found and call[found[-1].end():].strip() == ")" else None  # a message as the last argument
        core = call[:last.start()].rstrip().rstrip(",") if last else call[:-1]
        out.append(re.sub(r"\s+", "", core))
    return out


def rewritten(lang: str, before: str, after: str, n: int) -> str:
    """Why the rewrite changed more than its asserts ('' when it did not): the lines the old program set up or
    called stay, in order (import lines aside, compared by the names they import), but for SLACK of them or of those
    names changed or dropped; at most one new set-up line a numbered thing, besides one for each line changed. Old
    asserts may be renumbered, joined, made stronger or dropped: the model's own check turns away an assert on the
    program's own values, and the explanation is written from the new program."""
    imports = re.compile(r"^(from\S+import|import)")
    names = lambda lines: {w for ln in lines if imports.match(ln) for w in re.findall(r"\w+", ln.split("import", 1)[1])}  # noqa: E731
    old, new = body(lang, before), body(lang, after)
    gone = sorted(names(old) - names(new))
    old, new = [ln for ln in old if not imports.match(ln)], [ln for ln in new if not imports.match(ln)]
    blocks = difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
    kept = {b.a + j for b in blocks for j in range(b.size)}
    lost = [ln for i, ln in enumerate(old) if i not in kept]
    if len(lost) + len(gone) > SLACK:
        what = f"changed a line that is not an assert (`{lost[0][:80]}`)" if lost else f"no longer imports `{gone[0]}`"
        return (f"the program {what}: keep every other line exactly as it was, only number the asserts and add the "
                f"missing ones (at most {SLACK} lines may change)")
    if (added := len(new) - len(kept)) > n + len(lost):
        return (f"the program added {added} lines besides asserts: at most one for each numbered thing "
                "(compute an expected value inside its assert); no new scenarios")
    return ""


def plain(text: str) -> str:
    """Words only, lower case: for finding a phrase again whatever its punctuation."""
    return " ".join(re.findall(r"[\w$]+", text.lower()))


def value(expression: str) -> tuple[float, set[float], set[float]] | None:
    """(what a piece of arithmetic comes to, the numbers written in it, every value on the way), or None when it is
    not one: digits, + - × /, parentheses and round() only, no date and no number with a leading zero."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expression.replace("−", "-").replace("×", "*")).strip()
    if not cleaned or DATE.search(cleaned) or re.search(r"(?<![\d.])0\d", cleaned):
        return None
    written, on_the_way = set(), set()

    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            written.add(abs(float(node.value)))
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            v = OPS[type(node.op)](walk(node.left), walk(node.right))
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "round" and 1 <= len(node.args) <= 2 and not node.keywords:
            v = round(*map(walk, node.args))
        else:
            raise ValueError(node)
        on_the_way.add(abs(float(v)))
        return v
    try:
        return walk(ast.parse(cleaned, mode="eval").body), written, on_the_way
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None


def worked(text: str) -> tuple[list[tuple[set[float], set[float]]], str]:
    """(for each piece of arithmetic written out right in `text`, the numbers written in it and every value it
    passes through, its result among them; the first piece written out wrong, '' when none). A piece is what stands
    either side of an = or ≈ where the left side, at least, has an operation; a result is right to the decimals
    it is given with."""
    pieces, wrong = [], ""
    for sign in re.finditer(r"=|≈", text):
        left, right = re.search(ARITH + "$", text[:sign.start()]), re.match(r"\s*-?" + ARITH, text[sign.end():])
        if not left or not right:
            continue
        span = left.group(0)
        lhs = next((v for i in range(len(span)) if span[i] in "0123456789(r-" and (i == 0 or span[i - 1] in " (=,;:")
                    and (v := value(span[i:])) and v[2]), None)  # the longest tail that is arithmetic with an operation
        tail = right.group(0)
        rhs = next((v for j in range(len(tail), 0, -1) if (v := value(tail[:j].rstrip(" ,.;:)")))), None)
        if lhs is None or rhs is None:
            continue
        stated = tail.strip().split()[0].rstrip(",.;:)") if not rhs[2] else ""  # a plain number: its decimals count
        places = len(stated.split(".")[1]) if "." in stated else 0
        if abs(lhs[0] - rhs[0]) > (0.5 * 10 ** -places + 1e-9 if stated else 1e-6 * max(1.0, abs(lhs[0]))):
            expression = re.sub(r"\s+", "", span.strip().replace("−", "-").replace("×", "*"))
            wrong = wrong or f"`{span.strip()} {sign.group(0)} {tail.strip().split()[0].rstrip(',.;:')}` is wrong ({expression} is {lhs[0]:g})"
            continue
        pieces.append((lhs[1] | rhs[1], lhs[1] | lhs[2] | rhs[1] | rhs[2] | {abs(float(rhs[0]))}))
    return pieces, wrong


def unread(text: str, seen: str, strict: bool = True) -> str:
    """The first value the text states that the student could not have: a number that is not a small count, a
    token with a number in it ("AR-2102", "2026-06-08"), or a quoted message of three words or more, found neither in
    `seen` (the question, the code read and the program) nor in arithmetic written out right in the text. ('' when
    none.) The numbers written in a piece of arithmetic need a source themselves, but for one (299 in "299 + 1 =
    300" follows from the 300 read). Not `strict`: numbers are not looked at. That is for a derivation written
    with neither the output nor an explanation in view: a figure in it is worked out from the program's inputs
    (seven rows of 100 + i summed, an index range to 38) or made up, never read off a run; its arithmetic is
    checked (sums) and the model's own check, which sees the output, judges its values."""
    derived: set[float] = set()
    near = lambda v, places=0: any(abs(v - d) <= 0.5 * 10 ** -places + 1e-9 for d in derived)  # noqa: E731
    given = lambda v: (v == int(v) and v <= SMALL) or stands(v, seen) or near(v, 6)  # noqa: E731
    for written, passed in worked(text)[0]:
        if sum(not given(v) for v in written) <= 1:
            derived |= written | passed
    for m in re.finditer(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w]|\.\d)", text) if strict else ():
        v, places = abs(float(m.group(0))), len(m.group(0).split(".")[1]) if "." in m.group(0) else 0
        if not given(v) and not near(v, places):
            return m.group(0)
    for token in TOKEN.findall(text):
        if not strict and re.fullmatch(r"[\d-]+", token):
            continue
        date = DATE.match(token)  # "2026-06-01-anchored": the date counts; so does a day in a month that was read
        if not tokened(token, seen) and not any(near(abs(float(n))) for n in re.findall(r"\d+(?:\.\d+)?", token)) \
                and not (date and (date.group(0) in seen or date.group(0)[:7] in seen)):
            return token
    seen_words = plain(seen)
    for quoted in re.findall(r'"([^"\n]+)"|“([^”\n]+)”|`([^`\n]+)`', text):
        phrase = next(q for q in quoted if q)
        if phrase[0] in " ,.;:)}]" or phrase[-1] in "({[" or re.search(r"\b[A-Z]\b|<\w+>|\{\w*\}", phrase):
            continue  # a fragment between two quotes (`{"k":""} fails, {"k":"x"}` pairs them wrongly), or a template
            # written with a placeholder ("from session X")
        if quoted[2] and re.search(r"[(\[{=×*/+<>−]", phrase) and not re.search(r"[A-Za-z]+ [A-Za-z]+ [A-Za-z]+", phrase):
            continue  # code or a formula written out in backticks (`get_order(session, order_id)`, `base × days / 30`),
            # not a message: its names count
        if not phrased(phrase, seen_words):
            return f'"{phrase}"'
    return ""


def sums(text: str) -> str:
    """The first piece of arithmetic written out wrong in `text` ('' when every one is right)."""
    return worked(text)[1]


def named(lang: str, line: str, program: str) -> str:
    """The first module the Program line names that the program does not import ('' when there is none)."""
    if lang == "python":
        nodes = [n for n in ast.walk(ast.parse(program)) if isinstance(n, ast.Import | ast.ImportFrom)]
        froms = {n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module}
        # what a dotted name may start with: `import x` reaches x.y.z by attribute; `from x import Y` gives x.Y
        reach = {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names} | {
            f"{n.module}.{a.name}" for n in nodes if isinstance(n, ast.ImportFrom) and n.module for a in n.names}
        firsts = {m.split(".")[0] for m in froms | reach}
        for module in MODULE[lang].findall(line):
            if module.split(".")[0] in firsts and module not in froms \
                    and not any(module == m or module.startswith(m + ".") for m in reach):
                return module
        return ""
    return next((path for path in MODULE[lang].findall(line) if path.rstrip(".") not in program), "")


def states(line: str, literals: list) -> bool:
    """Whether a derivation's line states one of the values its asserts expect. True when they expect none, and
    when the line leaves its value to the program, as TRACE asks where the deciding code was not read. A string over
    LONG characters counts as stated when four of its words in a row are; a small count may be in words ("runs
    once", "no host events"), None may be "nothing" or "no"."""
    plain = lambda text: " ".join(re.findall(r"[\w$-]+", text.lower()))  # noqa: E731
    for v in literals:
        if v is None and re.search(r"\b(none|null|undefined|nothing|no|unset|absent|missing)\b", line, re.I):
            return True
        if isinstance(v, str) and v.lower() in line.lower():
            return True
        words = plain(v).split() if isinstance(v, str) and len(v) > LONG else []
        if any(" ".join(words[i:i + 4]) in plain(line) for i in range(len(words) - 3)):
            return True
        if isinstance(v, int | float) and (stands(v, line) or (v == int(v) and 0 <= v < len(NUMBERS) and re.search(
                rf"\b({COUNTED.get(int(v), NUMBERS[int(v)])})\b", line, re.I))):
            return True
    return not literals or bool(DEFERS.search(line))


def parts(text: str, n: int) -> tuple[list[str], str] | None:
    """(the n numbered lines of a TRACE reply, its Program line), or None when it is not exactly that, in order."""
    marks = list(PART.finditer(text))
    if [m.group(1) or m.group(2) or "P" for m in marks] != [str(k) for k in range(1, n + 1)] + ["P"] \
            or text[:marks[0].start()].strip():
        return None
    body = [" ".join(text[a.end():b.start()].split()) for a, b in zip(marks, marks[1:])]
    return body, " ".join(text[marks[-1].end():].split())


def talk(text: str, seen: str, also: tuple = ()) -> str:
    """The first words of `text` that talk of the process (a run, printed output, the request, a budget, tools; and
    what the patterns in `also` find) and are not the code's own: "this request" where the code read says "tool
    refused this request", "the run" of a `run-analysis` subagent, a plan's "Step 1" are about the code ('' when
    there are none)."""
    code = plain(seen)
    for pattern in (HINDSIGHT, study_work.PROGRAM_TALK, study_derive.UNFIT, study_work.RESIDUE, *also):
        for m in pattern.finditer(text):
            name = m.group(0).split()[-1] + re.match(r"[-\w]*", text[m.end():]).group(0)  # "run" + "-analysis"
            if re.fullmatch(r"lines? \d+", m.group(0), re.I):
                continue  # "caveat lines 300": as often a count as a place, and the reads do show line numbers
            if plain(m.group(0)) not in code and not (name != m.group(0).split()[-1] and name in seen):
                return m.group(0)
    return ""


def unnamed(text: str, seen: str) -> str:
    """The first code name in `text` (six characters or more, with an underscore or a capital inside) that is not in
    `seen`, the conversation and the program ('' when every one is)."""
    bare = re.sub(r"\\[nrt]", " ", text)  # 'From t:\nNORMAL' quotes a line break, not a name `nNORMAL`
    names = {p for name in study_derive.NAME.findall(bare) for p in name.split(".")
             if len(p) >= 6 and ("_" in p or p[1:] != p[1:].lower())}
    joined = lambda p: "__" in p and all(q in seen for q in p.split("__") if q)  # noqa: E731  mcp__ + server + __
    return next(iter(sorted(p for p in names if p not in seen and p.removesuffix("s") not in seen and not joined(p))), "")


def loose(text: str, values: str, seen: str = "", code: str = "") -> str:
    """Why an explanation cannot follow its derivation into the answer ('' when it can): it opens with the program,
    holds a second thought, talks of a run or of printed output (the student has neither), names code that is not
    in `seen` (the conversation and the program; `values` when not given), or states a number, an id or a quoted
    message with no source in `values` (the question, the code read and the program): a figure only the output
    shows. `code`: the question and the code read alone (`values` when not given), whose own words are not talk of
    the process; the program's are no excuse (one printed "so none is reported", and its explanation said so)."""
    if study_work.NARRATES.search(text):
        return "opens with the program"
    if m := SECOND_THOUGHT.search(text):
        return f"a second thought ({m.group(0)!r})"
    if said := talk(text, code or values, (ASIDE, study_work.PROCESS, DEFERS)):
        return (f"it says \"{said}\": the answer is written before anything is run, by someone who knows the code; "
                "name what decides a value and say nothing of what was read or reasoned")
    if name := unnamed(text, seen or values):
        return f"it names `{name}`, which is neither in the code read nor in the program: leave it out"
    if stated := unread(text, values):
        return (f"it states {stated}, which is neither in the code read, the program nor the reasoning: name what "
                "decides it and leave the value out")
    return ""


def unfit(text: str, n: int, by: dict[int, list], seen: str, lang: str = "python", program: str = "",
          values: str = "", strict: bool = True, code: str = "") -> str:
    """Why a TRACE reply is not fit to study ('' when it is). `by`: what each line is held to (held(): a line passes
    on any one of its asserts); `seen`: the conversation and the program, where every code name must
    be found; `values`: where every number, id and quoted message must be found (shown() and the program; `seen`
    when not given), `strict` as unread() takes it; `code`: the question and the code read alone, as loose()
    takes it; `program`: the program, whose imports the Program line must name."""
    values = values or seen
    if "```" in text:
        return "a code block"
    if len(text.split()) > WORDS[1]:
        return f"{len(text.split())} words: at most {WORDS[0]}"
    if (got := parts(text, n)) is None:
        return f"not the {n} numbered lines in order and then one Program: line"
    if said := talk(text, code or values):
        return f"it says \"{said}\": it is reasoning done before any program is written or run"
    if name := unnamed(text, seen):
        return f"it names `{name}`, which is not in the code read or the program"
    for k, line in enumerate(got[0], 1):
        if not line:
            return f"line {k} is empty"
        if not any(states(line, lits) for lits in by[k]):
            return (f"line {k} does not arrive at the value the real code gives ("
                    + ", ".join(sorted({repr(v) for lits in by[k] for v in lits}))[:160] + "): state it, or name the "
                    "function that decides it and leave the value to the program")
    if wrong := sums(text):
        return f"a sum is wrong: {wrong}"
    if stated := unread(text, values, strict):
        return (f"it states {stated}, which is not in the code read or the program: state the rule that gives it, or "
                "write out in digits the sum that gives it (500 - 204 = 296)")
    if program and (module := named(lang, got[1], program)):
        return f"the Program line names `{module}`, which the program does not import"
    if len(got[1].split()) > PROGRAM_WORDS:
        return f"the Program line has {len(got[1].split())} words: at most 40"
    return "" if got[1] else "the Program line is empty"


def thinking(items: list[str], lines: list[str], program_line: str) -> str:
    """The studied thinking: what is asked, each thing derived, the calls settled, then the answer's shape."""
    return ("Asked: " + "; ".join(f"({k}) {t.rstrip('.;')}" for k, t in enumerate(items, 1)) + ".\n"
            + "\n".join(f"{k}. {line}" for k, line in enumerate(lines, 1)) + f"\nProgram: {program_line}\n{CLOSE}")


def public(output: str) -> str:
    """What a program printed without the lines that name this machine's paths (a library's warning and its source
    line), as study_work keeps it."""
    private, lines = str(ROOT.parent), output.splitlines()
    return "\n".join(ln for i, ln in enumerate(lines) if private not in ln
                     and not (i and private in lines[i - 1] and ln.startswith(" ")))[-3000:]


def teacher(name: str, student: list[dict]) -> list[dict]:
    """The writer's conversation: the student's question and the code its move read, given as text rather than as
    tool calls (with the student's tool calls in view the model calls tools again when none are offered)."""
    calls = {c["id"]: json.loads(c["function"]["arguments"]) for m in student if m["role"] == "assistant"
             for c in m.get("tool_calls") or []}
    reads = "\n\n".join(f"`{calls[m['tool_call_id']]['path']}`, lines {calls[m['tool_call_id']].get('start_line', 1)}-"
                         f"{calls[m['tool_call_id']].get('end_line', '')}:\n```\n{m['content']}\n```"
                         for m in student if m["role"] == "tool")
    return [{"role": "system", "content": TEACHER.format(title=CODEBASES[name].title)},
            {"role": "user", "content": f"{student[1]['content']}\n\nThe code read for this question:\n\n{reads}"}]


def text_of(messages: list[dict]) -> str:
    return "\n".join((m.get("content") or "") + (m.get("reasoning_content") or "") for m in messages)


async def say(sampler, messages: list[dict], seed: int, a) -> tuple[dict | None, str]:
    """(the model's reply to a conversation without tools, why there is none): study_exam.say, with the reason. A
    reply that calls a tool anyway (the conversation has the student's tool calls in it) or ends in thinking is asked
    for again with another seed, up to ASKS times: it is not a draft."""
    ids, parser = render.conversation(messages, None, effort=a.effort)
    if len(ids) + 2_000 > 65_536:
        return None, f"no reply: the conversation is {len(ids):,} tokens"
    room, why = min(a.max_tokens, 65_536 - len(ids)), ""
    for k in range(ASKS):
        res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
            max_tokens=room, temperature=1.0, stop=render.STOP, seed=seed + 7919 * k))
        tokens = list(res.sequences[0].tokens)
        reply = render.reply(parser, tokens, turn=len(messages))
        if not reply.get("tool_calls") and reply["content"].strip():
            return reply, ""
        why = ("no reply: it called a tool" if reply.get("tool_calls") else f"no reply: {len(tokens):,} tokens of "
               "thinking and no answer" + (" (the window ended)" if len(tokens) >= room - 1 else ""))
    return None, f"{why} ({ASKS} times)"


async def verify(sampler, context: list[dict], got: dict, explanation: str, derived: str, seed: int, a,
                 gate) -> tuple[str, set[str]]:
    """The model's own check of the whole final turn (VERIFY): ('' when it finds nothing, else the problems it names;
    their tags). With no verdict the problems say so and carry no tag: the derivation is drafted again."""
    ask = VERIFY.format(program=got["program"], output=got["output"], explanation=explanation.strip(), thinking=derived)
    async with gate:
        reply, why = await say(sampler, context + [{"role": "user", "content": ask}], seed, a)
    if reply is None:
        return f"no verdict ({why})", set()
    text = reply["content"].strip()
    found = VERDICT.findall(text)
    if not found:
        return ("", set()) if re.match(r"\W*OK\b", text) else (f"no verdict ({text[:120]})", set())
    return "; ".join(" ".join(filter(None, f)) for f in found)[:600], {t for t, _, _ in found}


def unusable(name: str, row: dict, evidence: list[dict]) -> str:
    """Why a worked row cannot be rewritten by changing asserts alone ('' when it can): a failed read in its move, an
    explanation with residue, or a program that breaks a rule made after it was written (it reads source, copies
    the code under test, has a check that cannot fail, ends itself, or tries an import or a call again another way
    on ImportError or TypeError)."""
    program, prose = row.get("program") or "", row["messages"][-1]["content"].split("```")[0]
    if any(m["role"] == "tool" and m["content"].startswith("Error:") for m in row["messages"]):
        return "a read failed"
    if study_work.RESIDUE.search(prose):
        return "the explanation carries residue"
    if broken := rules.problems(name, program):
        return broken[0]
    if study_work.COPY.search(program) or study_work.replica(name, program, evidence):
        return "the program copies the code under test"
    if study_work.VACUOUS.search(program) or study_work.EXITS.search(program):
        return "a check that cannot fail, or an exit call"
    return "the program guesses at an import or a call" if GUESSES.search(program) else ""


async def cover(sampler, name: str, messages: list[dict], row: dict, evidence: list[dict], seed: int, a, gate,
                cpu) -> tuple[dict | None, list[str]]:
    """Step 1, in `messages` (the student's conversation and the COVER request, or an earlier round of it ending in a
    request to correct): ({asked, program, output, messages: the conversation with the accepted reply}, why each
    reply before it was turned away), or None with the reasons."""
    lang = CORPORA[name].lang
    student, reasons = row["messages"][:-1], []  # the student's conversation: what the checks hold the rewrite to
    for k in range(a.repairs + 1):
        async with gate:
            reply, why = await say(sampler, messages, seed + k, a)
        if reply is None:
            reasons.append(why)
            continue  # the same request again, another seed
        items, problem = asked(reply["content"])
        program = study_work.program_of(name, reply["content"])
        if not problem and (reply["content"].count("```") != 2 or program is None):
            problem = "the reply must have exactly one code block: the whole program"
        problem = problem or covered(lang, program, len(items), row["program"], shown(student)) \
            or answered(items, labelled(lang, program)[0], student[1]["content"])
        output = ""
        if not problem:
            async with cpu:
                problem, output = await study_work.checked(name, reply["content"], evidence)
        messages = messages + [{"role": "assistant", "content": reply["content"]}]  # not its thinking: at max effort
        if not problem:                                                              # that alone can fill the window
            return {"asked": items, "program": program, "output": public(output), "messages": messages}, reasons
        reasons.append(problem.splitlines()[0][:240])
        messages = messages + [{"role": "user", "content": AGAIN.format(problem=problem)}]
    return None, reasons


async def trace(sampler, context: list[dict], student: list[dict], got: dict, lang: str, note: str, seed: int, a,
                gate) -> tuple[str | None, list[str], list[dict]]:
    """Step 2, in the writer's conversation `context`: (the studied thinking, why each draft before it was turned
    away, those drafts with their reasons, for an audit of the checks), or None with the reasons and drafts. Code
    names are checked against the `student`'s conversation, values against what it was shown. `note`: what the
    model's own check found wrong in the last derivation, if anything. A draft is written with neither the output
    nor an explanation in view, so its numbers are not held to a source (unread(), not strict)."""
    ask = TRACE.format(asked="\n".join(f"{k}. {t}" for k, t in enumerate(got["asked"], 1)), program=got["program"],
                       words=WORDS[0])
    by, n = held(lang, got["program"]), len(got["asked"])
    seen, values = text_of(student) + "\n" + got["program"], shown(student) + "\n" + got["program"]
    reasons, drafts = [], []
    for k in range(a.tries):
        async with gate:
            reply, why = await say(sampler, context + [{"role": "user", "content": ask + note}], seed + 100 + k, a)
        why = why or unfit(reply["content"].strip(), n, by, seen, lang, got["program"], values, strict=False,
                           code=shown(student))
        if not why:
            return thinking(got["asked"], *parts(reply["content"].strip(), n)), reasons, drafts
        reasons.append(why[:240])
        if reply is not None:
            drafts.append({"why": why, "text": reply["content"].strip()})
        note = "" if reply is None else f"\n\nYour last draft was turned away: {why}."
    return None, reasons, drafts


async def explain(sampler, context: list[dict], student: list[dict], got: dict, derived: str, note: str, seed: int, a,
                  gate) -> tuple[str | None, str]:
    """Step 3: the answer's explanation, written after the run with what the rewritten program printed and the
    derivation in view, and held to what the student was shown (loose()): up to DRAFTS drafts, each told why the last
    was turned away. `note`: what the model's own check found wrong in the last one kept. (the explanation, why
    there is none)"""
    words, most = study_work.WORDS["write-up"]  # words asked for, and the most accepted
    ask = WRITE_UP.format(program=got["program"], output=got["output"], derivation=derived.removesuffix(CLOSE).strip(),
                          words=words) + note
    seen = text_of(student) + "\n" + got["program"]
    values = shown(student) + "\n" + got["program"] + "\n" + derived  # what the derivation worked out, it may state
    again = why = ""
    for k in range(DRAFTS):
        async with gate:
            reply, why = await say(sampler, context + [{"role": "user", "content": ask + again}], seed + k, a)
        if reply is None:
            continue  # the same request again, another seed
        text = reply["content"].strip()
        why = (f"{len(text.split())} words: at most {words}" if len(text.split()) > most else
               "a code block: prose only" if "```" in text else loose(text, values, seen, shown(student)))
        if not why:
            return text, ""
        again = f"\n\nYour last draft was turned away: {why}."
    return None, f"no clean explanation ({why[:200]})"


def standing(lang: str, row: dict, old: dict | None) -> tuple[dict | None, str | None, bool]:
    """What of an earlier run's record for a worked row still stands under today's checks: (its list, program and
    output, when the program does; the studied thinking made of its first derivation draft that does, a kept one
    first, then the latest; whether the whole kept row stands as it is: that derivation its own and leaving nothing
    to the program unless its explanation was written after it, its explanation stating nothing without a source)."""
    student = row["messages"][:-1]
    if not old or not old.get("program") or covered(lang, old["program"], len(old["asked"]), row["program"], shown(student)) \
            or answered(old["asked"], labelled(lang, old["program"])[0], student[1]["content"]):
        return None, None, False
    got = {k: old[k] for k in ("asked", "program", "output")}
    n, by = len(got["asked"]), held(lang, got["program"])
    values, seen = shown(student) + "\n" + got["program"], text_of(student) + "\n" + got["program"]
    kept = "\n".join(old["messages"][-1]["reasoning_content"].splitlines()[1:-1]) if old.get("runs") else ""
    drafts = (kept,) * bool(kept) + tuple(d["text"] for d in reversed(old.get("drafts") or []))
    # a kept derivation that was drafted without the output in view (`fresh`; before that field, a row not taken up
    # from an old draft) is held as a fresh draft is; any other draft saw an explanation made from the output
    closed = lambda d: d == kept and bool(old.get("fresh", old.get("start") in ("program", "")))  # noqa: E731
    code = shown(student)
    draft = next((d for d in drafts if not unfit(d, n, by, seen, lang, got["program"], values, not closed(d), code)), None)
    if draft is None:
        return got, None, False
    # a row of the first set (no `start`) that leaves a value to the program had its explanation written before
    # the derivation, from the output: it is written again whatever it says
    whole = draft == kept and ("start" in old or not DEFERS.search(kept)) \
        and not loose(old["explanation"], values + "\n" + kept, seen, code)
    return got, thinking(got["asked"], *parts(draft, n)), whole


async def rewrite(sampler, name: str, row: dict, evidence: list[dict], seed: int, a, gate, cpu,
                  old: dict | None = None) -> dict:
    """One worked row through COVER, TRACE, the explanation and VERIFY, in up to ROUNDS rounds: what the model's own
    check finds goes back to the step it concerns (the list or an assert: COVER afresh; a derivation line: TRACE
    again; the explanation: written again), and that step and the ones after it run again. `old`: an earlier run's
    record for the row; what of it still stands (standing()) is not written again, and `start` says what was taken."""
    lang, student = CORPORA[name].lang, row["messages"][:-1]  # the exam's prompt, the question, the one move, its reads
    record = {"id": row["id"], "sample": row["sample"], "runs": False, "derived": True, "budget": row["budget"],
              "rejected": [], "rounds": 0, "start": ""}
    writer = teacher(name, student)
    request = lambda program, output: writer + [{"role": "user", "content": COVER.format(  # noqa: E731
        program=program, output=output, lo=ASKED[0], hi=ASKED[1], example=EXAMPLE[lang], growth=GROWTH)}]
    messages = request(row["program"], row["output"])
    got, derived, whole = standing(lang, row, old)
    # whether a derivation taken over was drafted without the output in view (as standing() reads it)
    fresh = bool(derived) and old.get("runs", False) and bool(old.get("fresh", old.get("start") in ("program", "")))
    if whole:
        return {**old, "start": "row", "fresh": fresh}
    if got:
        record |= got | {"start": "derivation" if derived else "program"}
    explanation, explain_note, trace_note = None, "", ""
    for r in range(ROUNDS):
        record["rounds"] = r + 1
        if got is None:
            got, reasons = await cover(sampler, name, messages, row, evidence, seed + 1000 * r, a, gate, cpu)
            record["rejected"] += reasons
            if got is None:
                return record
            record |= {"asked": got["asked"], "program": got["program"], "output": got["output"]}
            derived = None
        if derived is None:
            derived, reasons, drafts = await trace(sampler, writer, student, got, lang, trace_note, seed + 1000 * r, a, gate)
            record["rejected"] += reasons
            record["drafts"] = record.get("drafts", []) + drafts
            if derived is None:
                return record
            explanation, fresh = None, True
        if explanation is None:
            explanation, why = await explain(sampler, writer, student, got, derived, explain_note, seed + 1000 * r + 50,
                                             a, gate)
            if explanation is None:
                record["rejected"].append(why)
                return record
        problems, tags = await verify(sampler, writer, got, explanation, derived, seed + 1000 * r + 300, a, gate)
        if not problems:
            record |= {"runs": True, "mutants": "caught", "closed": row.get("closed", ""), "explanation": explanation,
                       "fresh": fresh,  # the derivation was drafted with neither output nor explanation in view
                       "messages": student + [{"role": "assistant", "reasoning_content": derived,
                                               "content": study_work.assembled(name, explanation, got["program"])}]}
            return record
        record["rejected"].append(f"verify: {problems}")
        # written afresh, not argued with: explanations repaired under "Correct that." answered the check ("not
        # merely capacity − sold", "nothing further is established"; the second review of 12-03)
        note = (f"\n\nA check of an earlier version found: {problems}. Write this afresh so that the fault is gone; "
                "do not answer, argue with or mention the check.")
        if tags & {"LIST", "ASSERT"}:  # afresh, from the program as it now is: a long conversation outgrew the window
            messages, got = request(got["program"], got["output"]), None
            messages[-1]["content"] += f"\n\nA check of the last version found: {problems}. Correct that."
        elif "LINE" in tags:
            derived, trace_note = None, note
        elif "EXPLAIN" in tags:
            explanation, explain_note = None, note
        # no verdict: the check is asked again in the next round, nothing is written again
    return record


async def forward(name: str, a) -> None:
    load_dotenv(ROOT / ".env")
    out = OUT / name
    path = out / a.out
    done = {(r["id"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    questions = {q["id"]: q for q in map(json.loads, open(out / "questions.jsonl"))}
    rows = [r for r in map(json.loads, open(out / "worked.jsonl")) if r["runs"] and r["id"] in questions]
    usable = [r for r in rows if not unusable(name, r, questions[r["id"]]["evidence"])]
    usable = sorted(usable, key=lambda r: hashlib.sha256(f"{r['id']}|{r['sample']}".encode()).hexdigest())[a.skip:]
    usable = usable[:a.limit or None]
    earlier = {(r["id"], r["sample"]): r for r in map(json.loads, open(out / a.start))} if a.start else {}
    if a.standing:  # no model: the kept rows of --start that stand whole under today's checks, as they are
        whole = [old for r in usable if (old := earlier.get((r["id"], r["sample"]))) and old.get("runs")
                 and standing(CORPORA[name].lang, r, old)[2]]
        path.write_text("".join(json.dumps(old) + "\n" for old in whole))
        print(f"[{name}] {len(whole)} of {sum(bool(r.get('runs')) for r in earlier.values())} kept rows of {a.start} stand", flush=True)
        return
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    counts, gate, cpu = collections.Counter(), asyncio.Semaphore(a.concurrency), asyncio.Semaphore(a.cpu)
    print(f"[{name}] {len(usable)} of {len(rows)} worked rows, effort {a.effort} ({len(done)} done)", flush=True)

    async def one(row: dict):
        seed = int.from_bytes(hashlib.sha256(f"{row['id']}|{row['sample']}|{a.salt}".encode()).digest()[:4], "big") % 2**30
        try:
            record = await rewrite(sampler, name, row, questions[row["id"]]["evidence"], seed, a, gate, cpu,
                                   earlier.get((row["id"], row["sample"])))
        except Exception as e:  # one row's fault must not end the run (12-03: a date read as a sum did); not written,
            counts["error"] += 1  # so the next start runs it again
            print(f"[{name}] error on {row['id']}#{row['sample']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return
        counts["kept" if record["runs"] else "no derivation" if record.get("program") else "no program"] += 1
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[{name}] {sum(counts.values())}/{len(usable) - len(done)}: {dict(counts)}", flush=True)
    await asyncio.gather(*(one(r) for r in usable if (r["id"], r["sample"]) not in done))
    print(f"[{name}] forward answers: {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--limit", type=int, default=0, help="only N worked rows, a fixed random choice (a pilot)")
    p.add_argument("--skip", type=int, default=0, help="leave out the first N rows of that order (rows a pilot used)")
    p.add_argument("--effort", type=int, default=990, help="the writer's reasoning effort, in thousandths (990: the "
                   "maximum; study material is always written at it: user, 2026-12-02)")
    p.add_argument("--repairs", type=int, default=3, help="step 1: corrections of a list and program turned away")
    p.add_argument("--tries", type=int, default=6, help="step 3: drafts of the derivation")
    p.add_argument("--max-tokens", type=int, default=48_000, help="per call (what is left of the 64K window, if less)")
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--cpu", type=int, default=6, help="programs checked at once")
    p.add_argument("--out", default="forward.jsonl", help="file written under runs/study/<codebase>/")
    p.add_argument("--start", default="", help="an earlier run's file under runs/study/<codebase>/: its rows are "
                   "taken up from the last step that stands under today's checks")
    p.add_argument("--salt", default="forward", help="what a row's seed is made with: another gives new samples")
    p.add_argument("--standing", action="store_true", help="with --start: write only its kept rows that stand whole "
                   "under today's checks, as they are, and ask the model nothing")
    a = p.parse_args()
    asyncio.run(forward(a.codebase, a))
