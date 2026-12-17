"""The teacher's answer after its search, corrected by the interpreter until its program runs: the answer turn of
the distillation stage.

usage: python -m studybench.train.study_verify <codebase> --label LABEL [--repairs 4] [--window 65536]
           [--base-model ID] [--effort 990] [--concurrency 32] [--limit N] [--seed 0]
-> runs/study/<codebase>/verified-<label>.jsonl (resumable), one row for each kept row of taught-<label>.jsonl
   that ends in a final turn: {"id", "budget", "first", "repairs", "copied", "problem", "mark", "answer"}
   (`sft --taught LABEL --taught-verified` studies the `kept` ones' answers after the taught reasoning)

Why (2026-12-10): with twenty calls the recipe's adapter has as much of the deciding code on screen as the
unstudied model (95% of the development questions' spans against 96%) and scores five points less, four of them
where the two saw as much: it is the answer. The unstudied model writing the answer from the adapter's own search
wins back half of the gap, and going on from the adapter's opening move, all of it (88%): so the behaviour to put
into the adapter is the teacher's of study_teach, and the stage teaches all of it but the answer. It could not:
the unstudied model does not know how programs run here, and of its answers after twenty calls 2 in 24 keep the
practice rules (18 edit the import path or do not import the repository). So the student has studied the
teacher's reasoning as far as the first plan of a program and then written the answer as recitation taught it,
terse (6,500 characters against the unstudied model's 8,600; the judge of record's words on the claims it loses
are of things left out three times in four), with nothing ever studied of how a long reasoning ends in an answer.

Here the teacher's own answer is made fit to study the way the worked answers of the practice exam are
(study_work.checked): the sandbox runs its program under the practice rules (the repository's real code imported
as a user imports it, no path edited, no source read, nothing faked, no copy of the repository's logic tested in
its place, two asserts that check a value the real code returned, exit 0) and against mutants of the question's
deciding lines, which it must stop passing on: a program that passes whatever that code does shows nothing. (The
first bar was that the program ran, study_exam.fault. A reader's audit of eight such answers against the source,
12-10: "not fit". Four programs built the behaviour asked about by hand or faked the step, so their exit code
proved nothing, and the same four explanations were wrong about the deciding code.) Where the program does not
pass, the teacher is told what the interpreter said and gives its whole answer again, up to `--repairs` times,
now with the note on how programs run here in its prompt (study_exam.RUNS: privileged context, and only that part
of the note: the word on answering compactly is left out, the teacher's answer keeps its own length); a corrected
answer is written once more as a first answer on the program that passed (study_exam.VERIFIED), so that nothing
studied speaks of a correction, and that copy must pass the same bar; and the result is marked as every teacher's
answer is (exam_rl.marked). The unstudied model often ends its answer with a fenced listing of what the program
prints, and the practice pipeline takes an answer's last block as its program: so the block that is checked is
the teacher's program (study_work.program_of: the last block that imports the repository), and an answer whose
program passes but is not its last block is written again as a first answer too, like a corrected one. `kept`:
its program passes, its mark is KEEP or more and not below the student's own, its text says nothing of the
import path or of how the packages come to be importable (26 of commerce's first kept answers did: "No sys.path
edits: the packages import as installed", or "run with PYTHONPATH=..." beside a program that needs none), nothing
of its calls and nothing of code it did not read, the reasoning studied before it owns to no unread code either,
its program assigns nothing of the repository's, and, where it was corrected, it was written again as a first
answer (the second audits, under the raised bar: commerce six of eight sound, one whose reasoning said "I don't
have the actual content of registry.py" before an answer that made it up, one that set
`merchant_mod.build_merchant_router = capture_builder`; OpenBot six of eight programs on the real code, and the
three corrected answers that no copy had replaced all told of their correction: "Corrections applied: every assert
now checks..."). What is studied of it
(study_teach.examples with `verified`): the final turn whole, the taught reasoning as its thinking and this answer
as its text. The teacher is the same weights without the adapter; the corrections are an interpreter's.
"""
import argparse
import ast
import asyncio
import collections
import json
import re

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice.corpus import CORPORA
from . import exam_rl, grade, study_exam, study_teach, study_work


def last(name: str, answer: str) -> bool:
    """Whether the answer's program is its last fenced block, as the practice pipeline reads an answer."""
    code = study_work.program_of(name, answer)
    return code is not None and code == grade.program(answer)


# an answer that edits the import path does not pass; one that speaks of not editing it, or of the packages being
# importable or installed, or of copying nothing (the interpreter's words coming back), is not studied either
PATHS = re.compile(r"sys\.path|PYTHONPATH|import[- ]path|importable|(packages?|modules?) (are|is|import|come) (already )?(as )?installed|"
                   r"cop(y|ies|ied) (nothing|none)\b|\b(logic|code) is copied|proven[- ]pass|\btidied (program|version)", re.I)
# ... nor one that owns to not having read or checked the code it explains, or that speaks of its calls (the
# readers' audits of 12-10: the turns with such words, in the answer or in the reasoning before it, held most of
# the errors and the programs that tested nothing)
ADMITS = re.compile(r"\b(I|we) (could ?n[o']t|did ?n[o']t|was ?n[o']t able to|were ?n[o']t able to|have ?n[o']t|am unable to|"
                    r"was unable to|can(no|')t|do ?n[o']t) (actually |directly |fully )?(read|verif\w+|check\w*|inspect\w*|confirm\w*|"
                    r"trace\w*|see|open|have the (actual |full )?(content|source|code|text|file))\b|"
                    r"could ?n[o']t be (read|verified|confirmed|checked)|not fully traceable|in this pass\b|"
                    r"insufficient (specific )?(knowledge|information)", re.I)
CALLS = re.compile(r"tool (calls?|budget)|\b(calls?|budget) (left|remain\w*|exhausted|spent)", re.I)


def patched(name: str, program: str) -> str:
    """The first name imported from the repository that a Python program assigns an attribute of ('' when none):
    `module.build = stand_in` puts the program's own code in the repository's place, which the practice rules catch
    when it is done by a call (mock.patch, setattr) and not when it is done by assignment."""
    corpus = CORPORA[name]
    if corpus.lang != "python":
        return ""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return ""
    ours = set()
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom) and re.search(corpus.imports, ast.get_source_segment(program, node) or "", re.M):
            ours |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AugAssign | ast.AnnAssign) else []
        for target in targets:
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id in ours:
                return f"{target.value.id}.{target.attr}"
    return ""


def kept(verified: dict, row: dict, name: str) -> bool:
    """A verified answer is studied when its program passes, its mark is KEEP or more and not below the student's,
    its text says nothing of the import path, of its calls, or of code it did not read, the reasoning studied
    before it owns to no unread code either, and its program assigns nothing of the repository's."""
    mark, own, text = verified.get("mark"), (row.get("student") or {}).get("mark"), verified.get("answer") or ""
    if not text or mark is None or mark < study_teach.KEEP or (own is not None and mark < float(own)):
        return False
    if verified.get("repairs") and not verified.get("copied"):
        return False  # a corrected answer that was never written again as a first answer tells of its correction
    prose = study_exam.prose(text)
    if PATHS.search(text) or ADMITS.search(prose) or CALLS.search(prose) or patched(name, study_work.program_of(name, text) or ""):
        return False
    thinking = " ".join(e[0][-1].get("reasoning_content") or "" for e in study_teach.examples(row) if e[1] is None)
    return not ADMITS.search(thinking)


def final_turn(row: dict) -> tuple[list[dict], dict] | None:
    """(the teacher's conversation up to the request for a final answer, its answer), for a row that ends in one
    made without tools after the budget was spent; None otherwise."""
    messages = [{k: v for k, v in m.items() if k != "given"} for m in row["messages"]]
    if sum(m["role"] == "user" for m in messages) < 2 or messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
        return None
    return messages[:-1], messages[-1]


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    folder = study_exam.OUT / a.codebase
    questions = {q["id"]: q for q in map(json.loads, open(folder / "questions.jsonl"))}
    rows = [r for r in map(json.loads, open(folder / f"taught-{a.label}.jsonl")) if r["kept"] and final_turn(r)]
    rows = rows[:a.limit or None]
    path = folder / f"verified-{a.label}.jsonl"
    done = {r["id"] for r in map(json.loads, open(path))} if path.exists() else set()
    teacher = await tinker.ServiceClient().create_sampling_client(base_model=a.base_model)
    note = study_exam.howto(a.codebase, study_exam.RUNS)
    gate, cpu, counts = asyncio.Semaphore(a.concurrency), asyncio.Semaphore(6), collections.Counter()

    async def fault(text: str, q: dict) -> str:
        """What the practice rules, the interpreter and the mutants say of the answer's program ('' when it passes)."""
        async with cpu:
            return (await study_work.checked(a.codebase, text, q["evidence"]))[0]

    async def copy(asked: list[dict], passed: str, q: dict, seed: int) -> dict | None:
        """The answer written again as a first answer on the program that passed (two tries): it must pass the same
        bar, end on its program and say nothing of a correction."""
        system = {**asked[0], "content": asked[0]["content"] + study_exam.VERIFIED.format(
            program=study_work.program_of(a.codebase, passed))}
        for attempt in range(2):
            reply = await study_exam.say(teacher, [system, *asked[1:]], seed + 100 + attempt, a.effort, a.max_tokens, a.window)
            if reply and last(a.codebase, reply["content"]) and not study_exam.CORRECTION.search(
                    study_exam.prose(reply["content"])) and not await fault(reply["content"], q):
                return reply
        return None

    async def one(i: int, row: dict) -> None:
        seed = 15_485_863 * a.seed + 7919 * i
        asked, first = final_turn(row)
        asked, q = [{**asked[0], "content": asked[0]["content"] + note}] + asked[1:], questions[row["id"]]
        async with gate:
            final, problem = first, await fault(first["content"], q)
            began, talk, repairs, copied = problem, asked + [first], 0, False
            while problem and repairs < a.repairs:
                repairs += 1
                talk.append({"role": "user", "content": study_exam.REPAIR.format(problem=problem)})
                reply = await study_exam.say(teacher, talk, seed + repairs, a.effort, a.max_tokens, a.window)
                if reply is None:
                    break
                talk.append(reply)
                final, problem = reply, await fault(reply["content"], q)
            if not problem and (repairs or not last(a.codebase, final["content"])):
                again = await copy(asked, final["content"], q, seed)
                if again is not None:
                    final, copied = again, True
                elif not last(a.codebase, final["content"]):
                    problem = "the program is not the answer's last block and no fair copy of the answer passed"
                elif study_exam.CORRECTION.search(study_exam.prose(final["content"])):
                    problem = "the corrected answer talks about its correction and no fair copy of it passed"
            mark = None if problem else await exam_rl.marked(teacher, a.codebase, q, final["content"], 200, seed)
        out = {"id": row["id"], "budget": row["budget"], "first": began.split("\n")[0][:200], "repairs": repairs,
               "copied": copied, "problem": problem.split("\n")[0][:300], "mark": mark,
               "answer": None if problem else final["content"]}
        counts["kept" if kept(out, row, a.codebase) else "passes, not kept" if not problem else "does not pass"] += 1
        with open(path, "a") as f:
            f.write(json.dumps(out) + "\n")
        print(f"[{a.label}] {row['id']}: " + (problem.split("\n")[0][:90] or f"runs after {repairs} corrections"
              f"{' (fair copy)' if copied else ''}, mark {mark}"), flush=True)

    await asyncio.gather(*(one(i, r) for i, r in enumerate(rows) if r["id"] not in done))
    print(f"VERIFY-DONE {a.label}: {len(rows)} final turns, this pass {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("--label", required=True, help="the taught file whose final turns are verified")
    p.add_argument("--repairs", type=int, default=4, help="corrections of an answer whose program does not pass")
    p.add_argument("--window", type=int, default=65_536, help="the context window (a 20-call conversation with its "
                   "corrections needs the paid id and 1000000)")
    p.add_argument("--base-model", default=MODEL, help="the model id sampled under (the free one by default)")
    p.add_argument("--effort", type=int, default=990, help="the teacher's effort, in thousandths (study material: max)")
    p.add_argument("--max-tokens", type=int, default=56_000, help="per call, as the teacher's own answer had")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="only the first N final turns (a pilot)")
    p.add_argument("--seed", type=int, default=0)
    asyncio.run(main(p.parse_args()))
