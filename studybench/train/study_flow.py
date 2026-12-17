"""Flows: what verified programs really run, and a practice exam built from that.

usage: python -m studybench.train.study_flow <codebase> trace [--concurrency 6]
       python -m studybench.train.study_flow <codebase> work [--per-group 4] [--limit N] [--concurrency 16]
-> runs/study/<codebase>/flows.jsonl: {"id", "sample", "source", "ran": {path: [executed function-body lines]}}
   runs/study/<codebase>/flow-questions.jsonl and flow-worked.jsonl: questions and worked answers as study_exam and
   study_work write them, a question's "group" being a flow

The practice exam study_exam writes is organised by file: a unit and its most-linked units, one function read
literally, evidence that is the unit plus filler, spread evenly over the repository. The questions the adapter is
examined on follow a flow: an entry point and what it calls across layers, a sequence of operations whose outcomes
have to be traced; and their evidence is what a correct program runs (91% of the development questions' evidence
ranges inside a function hold a line their gold program executed; seventh reading, NOTES.md, 2026-11-29).
trace: each verified program (study_work's, and study_exam's) is run once more under the tracer that mutation
testing uses (practice/trace_run.py: Python only). Resumable.
work: the exam turned round, program first. For each flow (the functions one traced program ran together, without
what every program runs) and each of a few angles, the base model writes a scenario program: a sequence of
operations with fixed inputs on the real code, each outcome asserted. It is checked as a worked answer's program
is (it runs, it asserts, a mutant of the flow's code stops it passing; two repairs). Only then come the question,
written from the program and its output (the program's own inputs, no outcome stated, no name of the code), its
points (one for each thing the program asserts), its evidence (what the program ran that few programs run: decisive) and its answer
(study_work's write-up and working, after a move that reads that evidence). Nothing is kept that did not run: a
first version that wrote questions before programs had a wrong point in a third of its questions and filler in a
fifth of its evidence ranges (eighth reading). study_set studies the result with `flows`. Resumable.
study_set (`flow`) can also read an already answered question's evidence from its trace.
"""
import argparse
import asyncio
import collections
import functools
import hashlib
import json
import math
import re

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import graph, sandbox
from ..practice.corpus import CORPORA, header
from . import episode, grade, study_exam

OUT = study_exam.OUT


def programs(name: str) -> list[tuple[str, int, str, str]]:
    """(question id, sample, source file, program) of every verified answer of the codebase."""
    out = []
    for source in ("worked.jsonl", "answers.jsonl"):
        path = OUT / name / source
        for row in map(json.loads, open(path)) if path.exists() else ():
            program = row.get("program") or (grade.program(row["messages"][-1].get("content") or "") if row["runs"] else None)
            if row["runs"] and program:
                out.append((row["id"], row["sample"], source, program))
    return out


EXTENT = 80  # lines of a function that ran which are evidence when the question's writer named none of it
SHOWN, PIECES, NEW = 80, 10, 2  # a flow group: lines shown of a function, functions shown, functions it must add
NOISE = 0.25                    # a function that ran in this share of all traced programs is nobody's path
DEMO = re.compile(r"(^|/)(examples?|demos?|samples?)(/|$)")


def ran_functions(name: str, ran: dict[str, list[int]]) -> dict[str, tuple[dict, int]]:
    """node key -> (the function or method, how many of its lines ran) for a trace; a function whose executed lines
    are all a nested function's is left to that one."""
    nodes = {k: n for k, n in graph.load(name)["nodes"].items() if n["kind"] in ("function", "method")}
    out = {}
    for key, n in nodes.items():
        lines = [x for x in ran.get(n["path"], ()) if n["start"] <= x <= n["end"]]
        if lines and not any(m is not n and m["path"] == n["path"] and n["start"] <= m["start"] and m["end"] <= n["end"]
                             and all(m["start"] <= x <= m["end"] for x in lines) for m in nodes.values()):
            out[key] = (n, len(lines))
    return out


@functools.cache
def noise(name: str) -> set[str]:
    """Functions that ran in a quarter or more of the traced programs: what importing or constructing anything
    runs (a registry filled at import, a config's defaults), not part of any one path."""
    rows = [json.loads(line) for line in open(OUT / name / "flows.jsonl")]
    seen = collections.Counter(k for r in rows for k in ran_functions(name, r["ran"]))
    return {k for k, n in seen.items() if n >= NOISE * len(rows)}


@functools.cache
def rarity(name: str) -> dict[str, float]:
    """node key -> how telling it is that a program ran the function: the log of how few of the traced programs
    did (a helper most programs pass through says little about any one of them)."""
    rows = [json.loads(line) for line in open(OUT / name / "flows.jsonl")]
    seen = collections.Counter(k for r in rows for k in ran_functions(name, r["ran"]))
    return {k: math.log(len(rows) / n) for k, n in seen.items()}


def decisive(name: str, ran: dict[str, list[int]], most: int = 10, files: int = 5) -> list[dict]:
    """The evidence of a program that was written for a flow: of the functions it ran, the `most` that weigh most
    (executed lines times rarity; what every program runs left out), in the `files` files that weigh most."""
    rare, common = rarity(name), noise(name)
    spans = [s | {"weight": s["lines"] * rare.get(f"{s['path']}::{s['qual']}", max(rare.values(), default=1.0))}
             for s in footprint(name, ran) if f"{s['path']}::{s['qual']}" not in common]
    by_file = collections.Counter()
    for s in spans:
        by_file[s["path"]] += s["weight"]
    kept = {p for p, _ in by_file.most_common(files)}
    top = sorted((s for s in spans if s["path"] in kept), key=lambda s: -s["weight"])[:most]
    return sorted(top, key=lambda s: (s["path"], s["start"]))


def flows(name: str) -> list[list[dict]]:
    """Flow groups: sets of functions that one verified program ran together, as pieces {"id", "path", "lines"} (like
    source units). From each traced program, the PIECES functions with the most executed lines (leaving out what
    every program runs), in at least two files, each shown up to SHOWN lines, pieces of a file that touch merged.
    Chosen greedily so that each group adds at least NEW functions no earlier group has; and at most a quarter of
    the groups may lie mostly in example or demo applications (they are users of the code, and there are many)."""
    rows, common = [json.loads(line) for line in open(OUT / name / "flows.jsonl")], noise(name)
    candidates = []
    for r in rows:
        ran = {k: v for k, v in ran_functions(name, r["ran"]).items() if k not in common}
        top = sorted(ran.items(), key=lambda kv: -kv[1][1])[:PIECES]
        if len({n["path"] for _, (n, _) in top}) >= 2:
            candidates.append((f"{r['id']}|{r['sample']}|{r['source']}", {k: n for k, (n, _) in top}))
    out, covered, demos = [], set(), 0
    while candidates:
        key, best = max(candidates, key=lambda c: (len(set(c[1]) - covered), c[0]))
        if len(set(best) - covered) < NEW:
            break
        candidates = [c for c in candidates if c[0] != key]
        demo = 2 * sum(bool(DEMO.search(n["path"])) for n in best.values()) > len(best)
        if demo and 4 * (demos + 1) > len(out) + 4:
            continue
        demos += demo
        covered |= set(best)
        pieces: list[dict] = []
        for n in sorted(best.values(), key=lambda n: (n["path"], n["start"])):
            lo, hi = n["start"], min(n["end"], n["start"] + SHOWN - 1)
            if pieces and pieces[-1]["path"] == n["path"] and lo <= pieces[-1]["lines"][1] + 3:
                pieces[-1]["lines"][1] = max(pieces[-1]["lines"][1], hi)
            else:
                pieces.append({"path": n["path"], "lines": [lo, hi]})
        for p in pieces:
            p["id"] = f"{p['path']}:{p['lines'][0]}-{p['lines'][1]}"
        pieces[0]["flow"] = key
        out.append(pieces)
    return out


def footprint(name: str, ran: dict[str, list[int]], named: list[dict] = ()) -> list[dict]:
    """The evidence a traced program gives, in file order. Of the ranges the question's writer named: those in a
    function the program ran, and those outside any function (constants, declarations: no trace can show them);
    a named range in a function that never ran is left out. And every other function the program ran, from its
    first executed line, at most EXTENT lines (a long function runs end to end; which part matters only the
    writer said). `named` marks the writer's ranges, `lines` how many executed lines a span holds."""
    nodes = [n for n in graph.load(name)["nodes"].values() if n["kind"] in ("function", "method")]
    out = []
    for n in nodes:
        lines = [x for x in ran.get(n["path"], ()) if n["start"] <= x <= n["end"]]
        inner = any(m is not n and m["path"] == n["path"] and n["start"] <= m["start"] and m["end"] <= n["end"]
                    and any(m["start"] <= x <= m["end"] for x in lines) for m in nodes)
        if not lines or inner:  # a function whose executed lines are all a nested function's is that one's
            continue
        mine = [e for e in named if e["path"] == n["path"] and n["start"] <= e["end"] and e["start"] <= n["end"]]
        for e in mine:
            out.append({"path": n["path"], "start": e["start"], "end": e["end"], "qual": n["qual"], "named": True,
                        "lines": sum(e["start"] <= x <= e["end"] for x in lines)})
        if not mine:
            out.append({"path": n["path"], "start": min(lines), "end": min(max(lines), min(lines) + EXTENT - 1),
                        "qual": n["qual"], "named": False, "lines": len(lines)})
    for e in named:
        if not any(n["path"] == e["path"] and n["start"] <= e["end"] and e["start"] <= n["end"] for n in nodes):
            out.append({"path": e["path"], "start": e["start"], "end": e["end"], "qual": "", "named": True,
                        "lines": e["end"] - e["start"] + 1})
    seen, unique = set(), []
    for s in sorted(out, key=lambda s: (s["path"], s["start"], s["end"])):
        if (s["path"], s["start"], s["end"]) not in seen:
            seen.add((s["path"], s["start"], s["end"]))
            unique.append(s)
    return unique


def move(name: str, spans: list[dict], most: int = study_exam.MOVE, named: int = 2) -> dict:
    """The opening move along a flow: at most `most` reads, the windows holding ranges the question's writer named
    first, then those that show the most executed lines; the thinking line names, for each window, the writer's
    ranges in it and otherwise the `named` functions that ran most."""
    windows = study_exam.reads(name, spans, tidy=True)
    inside = lambda s, w: s["path"] == w["path"] and w["start_line"] <= s["start"] <= w["end_line"]  # noqa: E731
    worth = lambda w: (sum(s["named"] for s in spans if inside(s, w)), sum(s["lines"] for s in spans if inside(s, w)))  # noqa: E731
    windows = [windows[i] for i in sorted(sorted(range(len(windows)), key=lambda i: worth(windows[i]), reverse=True)[:most])]
    shown = []
    for w in windows:
        here = [s for s in spans if inside(s, w)]
        shown += [s for s in here if s["named"]] or sorted(here, key=lambda s: -s["lines"])[:named]
    return study_exam.turn(study_exam.LEAD, [text for _, text in study_exam.located(name, shown)], windows)


def gid(group: list[dict]) -> str:
    """A flow group's id: the traced program it comes from (question, sample), marked as a flow."""
    qid, sample, _ = group[0]["flow"].split("|")
    return f"{qid}@{sample}~flow"


TASK = ("I want to see how this part of {title} behaves in real use. Take one concrete path through the code that has "
        "been read for you: a sequence of two to four operations with fixed inputs (realistic values of your own), in "
        "which a later result depends on an earlier step or on a rule in something another function calls. This time: "
        "{angle}. Write one small offline {language} program that performs exactly that sequence on the real code and "
        "asserts each outcome exactly: values, messages, order, what changed and what did not.")
ANGLES = ("the ordinary case, start to finish", "a refusal or error, and what is left unchanged after it",
          "a boundary: a limit, a default, an empty or a repeated input", "state carried from one call into the next",
          "two inputs that differ in one thing, and how the results differ", "the same operation twice, and what the "
          "second one finds", "an input that is missing or malformed, and the exact message it gets",
          "what a later step reads of what an earlier step wrote")
ASK = """{header}

A program that exercises {title} was run against the real code and passes:

```
{program}
```

It printed:

```
{output}
```

Write, as one JSON object {{"question": "...", "points": ["..."]}}, the question a senior user, operator or \
integrator of {title} would bring to an expert, to which this program is the answer:
- "question": {lo} to {hi} characters, two or three short paragraphs, in the first person or about a team. The \
concrete setup with the program's own inputs (its values, counts, names of the user's things) and the sequence of \
operations; what they are unsure about; and, as its last sentence, their own request for a small offline {language} \
program that sets up exactly those inputs and asserts each outcome. It does not state or hint at any outcome, and \
it names no file, function, class, variable, key or constant of the code: it describes things in a user's words.
- "points": one for each thing the program asserts, in order: for this input or step, this exact result (the \
value, message or order the program checks) and the rule in the code that gives it, with its real names. No line \
numbers.
No tools are available: reply with the JSON object only."""
LEAKS = re.compile(r"\b(It ends (with|by)|Ask for an?|The question|the pieces|the path through|the program above|"
                   r"same deployment|as above)\b|\blines? \d+", re.I)


def asked(text: str, names: frozenset, asserts: int) -> dict | None:
    """The question and points a reply gives for a verified program, or None: not the JSON asked for, a question of
    the wrong length or one that names the code or repeats the instructions, too few points or more than it asserts."""
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        question, points = obj["question"].strip(), [p.strip() for p in obj["points"] if p.strip()]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    lo, hi = study_exam.QUESTION_CHARS
    if not lo <= len(question) <= hi or not 3 <= len(points) <= asserts + 2 or LEAKS.search(question) \
            or any(LEAKS.search(p) for p in points) or any(re.search(rf"\b{re.escape(w)}\b", question) for w in names):
        return None
    return {"question": question, "points": points}


async def work(a) -> None:
    """Scenario programs along flows, each verified by running, then its question and its answer (see the top)."""
    from . import study_work  # (study_work imports study_set, which imports this module)
    load_dotenv(ROOT / ".env")
    name, corpus = a.codebase, CORPORA[a.codebase]
    qpath, wpath = OUT / name / "flow-questions.jsonl", OUT / name / "flow-worked.jsonl"
    done = {r["id"] for r in map(json.loads, open(wpath))} if wpath.exists() else set()
    groups = flows(name)[:a.limit or None]
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    extra, private = study_exam.howto(name) + study_work.TEACHER, str(ROOT.parent)
    counts, gate = collections.Counter(), asyncio.Semaphore(a.concurrency)
    todo = [(g, k) for g in groups for k in range(a.per_group) if f"{gid(g)}#{k}" not in done]
    print(f"[{name}] {len(todo)} scenarios to write along {len(groups)} flows ({len(done)} done)", flush=True)

    async def one(group: list[dict], k: int):
        qid = f"{gid(group)}#{k}"
        seed = int.from_bytes(hashlib.sha256(f"{qid}|flow".encode()).digest()[:4], "big") % 2**30
        shown_to = [{"path": p["path"], "start": p["lines"][0], "end": p["lines"][1], "lines": 1, "named": False} for p in group]
        task = TASK.format(title=corpus.title, language=corpus.language, angle=ANGLES[k % len(ANGLES)])
        opening = move(name, shown_to)
        row = {"id": qid, "sample": 0, "budget": 5 if seed % 2 else 20, "runs": False, "repairs": 0, "problem": ""}

        def save(problem: str = ""):
            counts[problem.split(":")[0] or "kept"] += 1
            row["problem"] = problem[:300]
            with open(wpath, "a") as f:
                f.write(json.dumps(row) + "\n")

        async with gate:
            ep = await episode.play(sampler, name, task, len(opening["tool_calls"]) + a.spare, a.max_tokens, 65_536,
                                    system_extra=extra, first_turn=opening, effort=a.effort, final_effort=a.effort,
                                    seed=seed, record_api_errors=True)
            final = ep.messages[-1]
            if ep.failed or ep.truncated or final.get("tool_calls") or not (final.get("content") or "").strip():
                return save("no program")
            messages = list(ep.messages)
            problem, output = await study_work.checked(name, final["content"], shown_to)
            while problem and row["repairs"] < a.repairs:
                row["repairs"] += 1
                messages.append({"role": "user", "content": study_exam.REPAIR.format(problem=problem) + study_work.NO_MORE})
                reply = await study_exam.say(sampler, messages, seed + row["repairs"], a.effort, a.max_tokens)
                if reply is None:
                    messages.pop()
                    continue
                messages.append(reply)
                final, (problem, output) = reply, await study_work.checked(name, reply["content"], shown_to)
            if problem:
                return save("the program does not pass: " + problem)
            program = study_work.program_of(name, final["content"])
            ran = (await sandbox.run(name, program, trace=True)).lines or {}
            spans = [s for s in decisive(name, ran) if s["path"] in episode.repo(name).files]
            if len({s["path"] for s in spans}) < 2:
                return save("not a flow: the program runs code in one file")
            lines = output.splitlines()  # a library's warning names this machine's paths: not the program's output
            output = "\n".join(ln for i, ln in enumerate(lines) if private not in ln
                               and not (i and private in lines[i - 1] and ln.startswith(" ")))[-3000:]
            names = frozenset(study_exam.defined(name, [{"path": s["path"], "lines": [s["start"], s["end"]]} for s in spans])
                              | {w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", program) if re.search(r"[a-z0-9]_[a-z0-9]|[a-z][A-Z]", w)})
            lo, hi = study_exam.QUESTION_CHARS
            ask = ASK.format(header=header(name), title=corpus.title, program=program, output=output, lo=lo + 100,
                             hi=hi - 300, language=corpus.language)
            q = None
            for attempt in range(3):
                reply = await study_exam.say(sampler, [{"role": "user", "content": ask}], seed + 20 + attempt, a.effort, 4000)
                if (q := asked((reply or {}).get("content") or "", names, study_work.checks(corpus.lang, program))):
                    break
            if q is None:
                return save("no question for the program")
            # the student's conversation: the question, one move that reads what the program ran, its real reads
            mine = move(name, spans)
            read = episode.opening(name, q["question"], row["budget"]) + [mine] + [
                {"role": "tool", "tool_call_id": c["id"], "content": await episode.repo(name).call(
                    c["function"]["name"], c["function"]["arguments"])} for c in mine["tool_calls"]]

            async def opens(text: str) -> str:
                return "opens with the program" if study_work.NARRATES.search(text) else ""
            words = study_work.WORDS
            explanation, _ = await study_work.written(sampler, read, study_work.WRITE_UP.format(
                program=program, output=output, words=words["write-up"][0]), "write-up", seed + 50, a, opens)
            if not explanation:
                return save("no clean write-up")
            answer = study_work.assembled(name, explanation, program)
            working, _ = await study_work.written(sampler, read, study_work.WORKING.format(
                answer=answer, words=words["working"][0]), "working", seed + 60, a)
            if not working:
                return save("no clean working")
            row |= {"runs": True, "program": program, "output": output, "ran": ran,
                    "mutants": await study_work.kills(name, program, shown_to),
                    "messages": read + [{"role": "assistant", "reasoning_content": working, "content": answer}]}
        with open(qpath, "a") as f:
            f.write(json.dumps({"id": qid, "group": gid(group), "units": [p["id"] for p in group], **q, "evidence": [
                {"path": s["path"], "start": s["start"], "end": s["end"]} for s in spans]}) + "\n")
        save()
    await asyncio.gather(*(one(g, k) for g, k in todo))
    print(f"[{name}] flow scenarios: {dict(counts)}", flush=True)


async def trace(a) -> None:
    name = a.codebase
    if CORPORA[name].lang != "python":
        raise SystemExit("only Python programs can be traced (practice/trace_run.py)")
    path = OUT / name / "flows.jsonl"
    done = {(r["id"], r["sample"], r["source"]) for r in map(json.loads, open(path))} if path.exists() else set()
    todo = [p for p in programs(name) if p[:3] not in done]
    gate = asyncio.Semaphore(a.concurrency)
    print(f"[{name}] {len(todo)} verified programs to trace ({len(done)} done)", flush=True)

    async def one(qid: str, sample: int, source: str, program: str):
        async with gate:
            run = await sandbox.run(name, program, trace=True)
        with open(path, "a") as f:
            f.write(json.dumps({"id": qid, "sample": sample, "source": source, "code": run.code, "ran": run.lines or {}}) + "\n")
    await asyncio.gather(*(one(*p) for p in todo))
    rows = [json.loads(line) for line in open(path)]
    files = sorted(len(r["ran"]) for r in rows if r["ran"])
    print(f"[{name}] flows: {len(rows)} programs, {sum(bool(r['ran']) for r in rows)} traced; files a program runs: "
          f"median {files[len(files) // 2] if files else 0}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("stage", choices=["trace", "work"])
    p.add_argument("--per-group", type=int, default=4, help="work: scenarios a flow (one for each of ANGLES, then again)")
    p.add_argument("--limit", type=int, default=0, help="work: only the first N flows (0: all)")
    p.add_argument("--repairs", type=int, default=2, help="work: corrections of a program that fails")
    p.add_argument("--spare", type=int, default=3, help="work: tool calls the teacher has after the opening move")
    p.add_argument("--effort", type=int, default=200, help="work: the teacher's reasoning effort, in thousandths")
    p.add_argument("--max-tokens", type=int, default=12_000, help="work: per call")
    p.add_argument("--concurrency", type=int, default=0, help="sandbox runs (trace: 6) or scenarios (work: 16) at once")
    a = p.parse_args()
    a.concurrency = a.concurrency or (6 if a.stage == "trace" else 16)
    asyncio.run(trace(a) if a.stage == "trace" else work(a))
