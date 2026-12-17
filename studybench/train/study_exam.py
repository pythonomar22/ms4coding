"""Practice exam: Inkling 2 Mini writes itself exam-style questions about related pieces of a codebase, then answers
each one as an expert would: recall where the code is, read exactly that, answer.

usage: python -m studybench.train.study_exam <codebase> write  [--per-group 3] [--width 3] [--limit N] [--effort 0.5]
       python -m studybench.train.study_exam <codebase> answer [--samples 2] [--repairs 2] [--width 3] [--effort 200]
-> runs/study/<codebase>/{questions.jsonl, answers.jsonl, calls.jsonl}

write   one call per group: a source unit and the (up to two) units in other files it is most connected to in the
        code graph, their code in view. The reply is questions in the exams' genre (a user's scenario asking for a
        small offline program; no code names; the outcome not stated), each with the line ranges that decide the
        answer and the points a correct answer must establish. A question is kept if its ranges lie in the code
        shown and its text names none of it. Every question is search practice (which places does this need?);
        each group's first --answered questions are also answered.
        --width 5 writes about wider groups (a unit and up to four linked ones, grown link by link) and asks for
        evidence in at least three files: exam questions rest on about ten ranges in three files, and a student who
        practised only on two-file questions opens two files.
answer  each question is opened as an exam question with tools by a scripted turn that names where the relevant
        code is and reads those ranges; the base model, at low effort, then writes the answer from those tool
        results, told how programs run here (the teacher's privileged context). Its program is run against the real
        code in the practice sandbox; when it fails, the error goes back for a corrected answer, up to --repairs
        times. Only an answer whose program uses the repository's code (never reads or replaces it) and exits clean
        is study material: with the code in view the model still invents constructors and module names, and
        running the program is what tells the true answers apart (unchecked, 5% of first answers ran).
        A corrected answer is then written once more as a first answer, around the program that passed (a fair
        copy): the correction's own reply opens with "You were right, that attribute does not exist" or "Corrected
        program:", and a student trained on those opened a third of its exam answers the same way.
        The stored conversation is the one the student will be in: the exam's own prompt with budget to spare, the
        reads, then that answer. The student keeps the base model's way of answering while learning where to look,
        how the code is really used, and to be brief.
No other model writes or judges anything. Both stages are resumable.
"""
import argparse
import asyncio
import collections
import hashlib
import json
import re

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MAX_READ_LINES, MODEL, ROOT
from tinker import types

from ..practice import contracts, graph, kit, model, rules, units
from ..practice.corpus import CORPORA, header
from . import episode, grade, render, study_notes

OUT = ROOT / "runs" / "study"
QUESTION_CHARS = (500, 1700)
GROUP_LINES = 900      # most source lines shown per group
WIDE = 150             # lines per read of the expert's search move
LENT = 6               # wide groups a unit may be added to
MOVE = 5               # reads in the expert's search move: the smallest exam budget
PROMPT = """{header}

You are studying this codebase and writing yourself a practice exam. Below are {k} related pieces of its source.

{code}

Write {n} practice questions as one JSON object:
{{"questions": [{{"question": "...", "evidence": [{{"path": "...", "start_line": 0, "end_line": 0}}], "points": ["..."]}}]}}

Each question is the kind a senior user, operator or integrator of {title} brings to an expert:
- "question": {lo} to {hi} characters, first person, two to four short paragraphs. The concrete setup and goal; what \
they expected or are unsure about; then a request for a small, self-contained program, runnable offline, that \
reproduces the scenario and reports what really happens. It names no file, function, class or variable, and it does \
not state the outcome: it describes the scenario and what to look at.
- It is hard: a correct answer needs details nobody could guess (precedence, defaults, ordering, limits, which error \
and when, unset versus empty){both}.
- "evidence": the {ranges} line ranges of the code above that a complete answer rests on, with exact line numbers: \
the code that decides the behaviour, and where the things a program must construct or call to exercise it are defined.
- "points": the 4 to 7 things a correct answer must establish, each one exact behaviour of this code with its real \
names, values and messages.
The questions are about different behaviours."""
BOTH = ", and behaviour from at least {pieces} of the pieces: something produced in one and checked, defaulted, overridden or consumed in another"
RANGES = {False: "3 to 6", True: "6 to 10"}  # wide group or not
# A top-up of a group that already has questions: what was asked is shown as behaviour and places (shown as text,
# its openings were copied: 38% of a third round's), new evidence may not repeat it, and the form moves toward the
# exams' (several mechanisms in two files or more, fixed inputs, a program that checks named cases).
TOP_UP = """

You already asked about these behaviours (with the lines each rests on):
{asked}

Ask about behaviour none of them touches: evidence that mostly repeats an earlier question's lines is rejected.{gaps}
For these questions also:
- Each rests on code in at least two of the pieces and names no identifier that appears in the code (no snake_case \
or camelCase name, no key, no constant): describe the thing instead.
- Each gives concrete inputs (values, counts, names of the user's own things) and ends by asking for an offline \
{language} program that sets up exactly those inputs and checks each named case.
- Vary them: some in the first person, some describing a user or team in the third person; two or three paragraphs; \
none opening like another."""
GAPS = "\nNo question yet rests on lines {gaps} of `{path}`: ask about what that code does where you can."
SCHEMA = {"type": "object", "required": ["questions"], "properties": {"questions": {"type": "array"}}}
REPLY_NOW = "\n\nNo tools are available: reply now with the JSON object only."


def gid(group: list[dict], width: int = 3) -> str:
    """A group's id: its first unit's, marked with the width when it is a wide group."""
    return group[0]["id"] + ("" if width == 3 else f"~{width}")


def wide(q: dict) -> bool:
    """Whether a practice question was written about a wide group."""
    return re.search(r"~\d+$", q["group"]) is not None


def groups(name: str, width: int = 3) -> list[list[dict]]:
    """Each non-test unit with units in other files, at most `width` in all. Width 3: the two it shares the most
    graph edges with. Wider: grown one unit at a time, each the unit most linked to the group so far, and no unit
    lent to more than LENT groups (otherwise the types and config files fill every group)."""
    G = graph.load(name)
    rows = study_notes.ordered(name)
    by_path = collections.defaultdict(list)
    for u in rows:
        by_path[u["path"]].append(u)

    def unit_of(key: str) -> str | None:
        node = G["nodes"].get(key)
        if node is None:
            return None
        for u in by_path.get(node["path"], ()):
            if u["lines"][0] <= node["start"] <= u["lines"][1]:
                return u["id"]
        return None

    links = collections.defaultdict(collections.Counter)
    for kind, edges in G["edges"].items():
        if kind == "contains":
            continue
        for source, target, *count in edges:
            a, b = unit_of(source), unit_of(target)
            if a and b and a.split(":")[0] != b.split(":")[0]:
                links[a][b] += count[0] if count else 1
                links[b][a] += count[0] if count else 1
    by_id = {u["id"]: u for u in rows}
    size = lambda u: u["lines"][1] - u["lines"][0] + 1  # noqa: E731
    out, lent = [], collections.Counter()
    for u in rows:
        group, room = [u], GROUP_LINES * width // 3 - size(u)
        while len(group) < width:
            near = links[u["id"]] if width == 3 else sum((links[g["id"]] for g in group), collections.Counter())
            fits = [o for o, _ in near.most_common() if size(by_id[o]) <= room and (width == 3 or lent[o] < LENT)
                    and by_id[o]["path"] not in {g["path"] for g in group}]
            if not fits:
                break
            group.append(by_id[fits[0]])
            lent[fits[0]] += 1
            room -= size(by_id[fits[0]])
        out.append(group)
    return out


def numbered(name: str, unit: dict) -> str:
    lo, hi = unit["lines"]
    body = "\n".join(f"{lo + i:5d}  {line}" for i, line in enumerate(units.lines_of(name, unit["path"])[lo - 1:hi]))
    return f"### `{unit['path']}`, lines {lo}-{hi}\n```\n{body}\n```"


def defined(name: str, group: list[dict]) -> set[str]:
    """The compound names (snake_case, camelCase) in a group's code: what a top-up question may not say. Underscores
    at either end are dropped: a private method's name is often a public tool's."""
    out = set()
    for u in group:
        lo, hi = u["lines"]
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", "\n".join(units.lines_of(name, u["path"])[lo - 1:hi]))
        out |= {w.strip("_") for w in words if re.search(r"[A-Za-z0-9]_[A-Za-z0-9]|[a-z][A-Z]", w.strip("_"))}
    return out


def where(e: dict) -> str:
    return f"{e['path'].rsplit('/', 1)[-1]} {e['start']}-{e['end']}"


def cited(q: dict) -> set[tuple[str, int]]:
    """The (path, line) pairs a question's evidence covers."""
    return {(e["path"], n) for e in q["evidence"] for n in range(e["start"], e["end"] + 1)}


def repeats(q: dict, earlier: list[dict], share: float = 0.5) -> bool:
    """Whether the question rests on the lines an earlier one does: the lines they share are `share` (half) of all
    the lines either cites (an earlier question that cites a whole file does not make every later one a repeat)."""
    mine = cited(q)
    return any(len(mine & (other := cited(o))) >= share * len(mine | other) for o in earlier)


def uncited(unit: dict, earlier: list[dict], least: int = 8, most: int = 6) -> list[tuple[int, int]]:
    """The largest line ranges of a unit that no earlier question cites (at least `least` lines, at most `most`)."""
    lo, hi = unit["lines"]
    used = {n for q in earlier for p, n in cited(q) if p == unit["path"]}
    gaps, start = [], None
    for n in range(lo, hi + 2):
        if n <= hi and n not in used:
            start = n if start is None else start
        elif start is not None:
            gaps.append((start, n - 1))
            start = None
    return sorted(sorted((g for g in gaps if g[1] - g[0] + 1 >= least), key=lambda g: g[0] - g[1])[:most])


def kept(name: str, group: list[dict], q: dict, wide: bool = False, names: frozenset = frozenset(),
         least: int = 1) -> dict | None:
    """The question, cleaned, or None when its evidence is not in the code shown or its text names that code: a
    file, or one of `names`; or when its evidence is in fewer than `least` files (a wide question: three)."""
    if not isinstance(q, dict) or not isinstance(q.get("question"), str) or not isinstance(q.get("evidence"), list):
        return None
    text = q["question"].strip()
    if not QUESTION_CHARS[0] <= len(text) <= QUESTION_CHARS[1]:
        return None
    spans = []
    for e in q["evidence"]:
        try:
            path, start, end = str(e["path"]).strip("`"), int(e["start_line"]), int(e["end_line"])
        except (KeyError, TypeError, ValueError):
            return None
        if not any(g["path"] == path and g["lines"][0] <= start <= end <= g["lines"][1] for g in group):
            return None
        spans.append({"path": path, "start": start, "end": end})
    points = [p.strip() for p in q.get("points", []) if isinstance(p, str) and p.strip()]
    stems = {s["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0] for s in spans}
    files = len({s["path"] for s in spans})
    if not 1 <= len(spans) <= (12 if wide else 7) or files < min(3 if wide else least, len(group)) or len(points) < 3 \
            or any(s["path"] in text for s in spans) \
            or any(re.search(r"[_.]|[a-z][A-Z]", w) and re.search(rf"\b{re.escape(w)}\b", text) for w in stems) \
            or any(re.search(rf"\b{re.escape(w)}\b", text) for w in names):
        return None
    return {"question": text, "evidence": spans, "points": points}


async def write(name: str, a) -> None:
    """Questions for every group, up to --per-group each: a rerun with a higher number tops every group up, showing
    the model what it already asked so the new questions are about other behaviour; the top-up's questions are
    marked as a further round (study_set studies `rounds` of them)."""
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "questions.jsonl"
    have = collections.defaultdict(list)
    for q in map(json.loads, open(path)) if path.exists() else ():
        have[q["group"]].append(q)
    wide = a.width > 3
    todo = [g for g in groups(name, a.width)[:a.limit or None]
            if len(have[gid(g, a.width)]) < a.per_group and len(g) >= min(a.width, 4)]
    llm, log = model.writer(a.concurrency), model.call_log(out / "calls.jsonl", "study.exam.write")
    counts = collections.Counter()
    print(f"[{name}] {len(todo)} groups to write questions for ({sum(map(len, have.values()))} questions so far)", flush=True)

    async def one(group: list[dict]):
        old = have[gid(group, a.width)]
        prompt = PROMPT.format(header=header(name), k=len(group), code="\n\n".join(numbered(name, u) for u in group),
                               n=a.per_group - len(old), title=CODEBASES[name].title, lo=QUESTION_CHARS[0] + 100,
                               hi=QUESTION_CHARS[1] - 300, ranges=RANGES[wide],
                               both=BOTH.format(pieces="three" if wide else "two") if len(group) > 1 else "")
        names, least = frozenset(), 1
        if old:  # a top-up (TOP_UP): stricter than the first writing, whose questions an audit found narrow and leaky
            names, least = frozenset(defined(name, group)), 2
            asked = "\n".join(f"- {q['points'][0][:200]} ({'; '.join(where(e) for e in q['evidence'][:4])})" for q in old)
            gaps = ", ".join(f"{lo}-{hi}" for lo, hi in uncited(group[0], old))
            prompt += TOP_UP.format(asked=asked, language=CORPORA[name].language, gaps=GAPS.format(
                path=group[0]["path"], gaps=gaps) if gaps else "")

        def usable(obj: dict) -> list[dict]:
            good = []
            for q in (kept(name, group, q, wide, names, least) for q in obj["questions"]):
                if q and not (old and repeats(q, old + good)):
                    good.append(q)
            return good

        async def check(obj: dict) -> list[str]:
            good = usable(obj)
            return [] if good else ["no usable question: each needs evidence line ranges inside the code shown"
                                    + (" and in at least three of its files" if wide else "") + ", at least three "
                                    "points, the stated length, and a text that names no file"]
        async with llm.throttle:
            obj, problems = await model.ask(llm, prompt, SCHEMA, check, log, gid(group, a.width), rounds=1,
                                            effort=a.effort, reply_now=REPLY_NOW)
        if obj is None or problems:
            counts["failed"] += 1
            return
        good = usable(obj)
        counts["groups"] += 1
        counts["questions"] += len(good)
        counts["dropped"] += len(obj["questions"]) - len(good)
        this = {"round": max(q.get("round", 1) for q in old) + 1} if old else {}  # a top-up is a further round
        with open(path, "a") as f:
            for i, q in enumerate(good, len(old)):
                f.write(json.dumps({"id": f"{gid(group, a.width)}#{i}", "group": gid(group, a.width),
                                    "units": [u["id"] for u in group], **this, **q}) + "\n")
    await asyncio.gather(*(one(g) for g in todo))
    print(f"[{name}] questions: {dict(counts)}", flush=True)


def located(name: str, spans: list[dict]) -> list[tuple[str, str]]:
    """(path, where it is in words) for each span, in file order: the smallest definition around it, and its lines."""
    G = graph.load(name)
    defs = collections.defaultdict(list)
    for node in G["nodes"].values():
        if node["kind"] != "file":
            defs[node["path"]].append(node)
    out = []
    for s in sorted(spans, key=lambda s: (s["path"], s["start"])):
        inside = [d for d in defs[s["path"]] if d["start"] <= s["start"] and s["end"] <= d["end"]]
        d = min(inside, key=lambda d: d["end"] - d["start"]) if inside else None
        out.append((s["path"], f"`{d['qual']}` in {s['path']} (lines {s['start']}-{s['end']})" if d else
                    f"{s['path']} (lines {s['start']}-{s['end']})"))
    return out


def reads(name: str, spans: list[dict], tidy: bool = False, wide: int = WIDE) -> list[dict]:
    """read_file arguments for the spans: a window of WIDE lines around each (a location recalled from memory is
    often some tens of lines off, and a narrow read then misses the code), windows in one file merged or abutted.
    `tidy`: no further window for a span the previous window already shows (study-f2's moves abut one anyway: a
    tenth of them read a window with no evidence in it). `wide`: the window's lines when not WIDE (the tool's
    limit is MAX_READ_LINES; the unstudied model reads 170-184 lines a call and the adapters 120)."""
    out = []
    for s in sorted(spans, key=lambda s: (s["path"], s["start"])):
        last = len(units.lines_of(name, s["path"]))
        lo = max(1, min(s["start"] - 20, (s["start"] + s["end"]) // 2 - wide // 2))
        hi = min(last, max(s["end"] + 20, lo + wide - 1), lo + MAX_READ_LINES - 1)
        prev = out[-1] if out and out[-1]["path"] == s["path"] else None
        if tidy and prev and prev["start_line"] <= s["start"] and s["end"] <= prev["end_line"]:
            continue
        if prev and lo <= prev["end_line"] + 1:
            if hi - prev["start_line"] < MAX_READ_LINES:
                prev["end_line"] = max(prev["end_line"], hi)
                continue
            lo = prev["end_line"] + 1
            if lo > hi:
                continue
        out.append({"path": s["path"], "start_line": lo, "end_line": hi})
    return out


def turn(lead: str, places: list[str], calls: list[dict], first_id: int = 0) -> dict:
    """An expert's search move: say where the code is, then read exactly that."""
    return {"role": "assistant", "content": "", "reasoning_content": lead + "; ".join(places) + ".",
            "tool_calls": [{"id": f"read_{first_id + i}", "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps(r)}} for i, r in enumerate(calls)]}


LEAD = "The code that decides this: "


def first_turn(name: str, spans: list[dict], most: int = MOVE, tidy: bool = False, wide: int = WIDE) -> dict:
    """The expert's opening move: read the windows around the evidence (when there are more than `most`, those that
    show the most of it) and say where each thing in them is."""
    windows = reads(name, spans, tidy, wide)
    inside = lambda s, w: s["path"] == w["path"] and w["start_line"] <= s["start"] <= w["end_line"]  # noqa: E731
    if len(windows) > most:
        best = sorted(range(len(windows)), key=lambda i: -sum(inside(s, windows[i]) for s in spans))[:most]
        windows = [windows[i] for i in sorted(best)]
    shown = [s for s in spans if any(inside(s, w) for w in windows)]
    return turn(LEAD, [text for _, text in located(name, shown)], windows)


# The teacher's privileged context. (Capping the answer at 150 words and a 70-line program cut the student's answers
# to 0.9K tokens and its k5 score by a third: below the 3,000-token anchor a shorter answer earns nothing.)
RUNS = "\n\nHow a program runs here: {where}. To use the code: {import_hint}.{kit}"
HOWTO = ("\n\nAnswer the way an expert does: state the behaviour and the rule in the code that produces it, then one "
         "compact program that exercises the real code and checks each point. Do not restate the question or offer "
         "alternatives." + RUNS)
REPAIR = ("Your program was run and does not pass: {problem}\n\nGive your whole answer again with the program "
          "corrected. It must use the repository's real code, never a copy of its logic, run offline exactly as "
          "written, and exit 0.")


def howto(name: str, form: str = HOWTO) -> str:
    """The teacher's privileged context for a codebase: how programs run there, and its kit note if it has one
    (`form=RUNS`: that alone, without the word on how an expert answers)."""
    corpus, note = CORPORA[name], kit.note(name)
    return form.format(where=corpus.where, import_hint=corpus.import_hint, kit="\n\n" + note if note else "")


VERIFIED = ("\n\nA program for this question that was run against the real code and passes:\n\n```\n{program}\n```"
            "\n\nBuild your answer on it: the behaviour and the rule in the code, then this program (tidied if you "
            "like, calling the same things). Write as a first answer: say nothing of this note, of a correction or of "
            "an earlier attempt.")
CORRECTION = re.compile(r"\b(you(['’]re| were| are) right|apolog\w+|sorry|my mistake|was wrong|the fix\b|"
                        r"correct(ed|ion) (program|version|answer|code)|(previous|earlier|first|original) "
                        r"(answer|program|attempt|version|reply)|(verified|provided|given|supplied) program|"
                        r"this note|the note)", re.I)


def prose(text: str) -> str:
    """An answer without its code blocks."""
    return re.sub(r"```.*?```", "", text, flags=re.S)


async def say(sampler, messages: list[dict], seed: int, effort: int, max_tokens: int, window: int = 65_536) -> dict | None:
    """The model's reply to a conversation without tools (None when it does not fit or is not an answer)."""
    ids, parser = render.conversation(messages, None, effort=effort)
    if len(ids) + 2_000 > window:
        return None
    res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
        max_tokens=min(max_tokens, window - len(ids)), temperature=1.0, stop=render.STOP, seed=seed))
    reply = render.reply(parser, list(res.sequences[0].tokens), turn=len(messages))
    return None if reply.get("tool_calls") or not reply["content"].strip() else reply


async def fair_copy(sampler, name: str, messages: list[dict], corrected: str, seed: int, effort: int,
                    max_tokens: int, window: int = 65_536) -> dict | None:
    """A corrected answer written again as a first answer. `messages`: the teacher's conversation up to the request
    for a final answer; `corrected`: the answer whose program passed. Two tries; the copy's program must pass too."""
    system = {**messages[0], "content": messages[0]["content"] + VERIFIED.format(program=grade.program(corrected))}
    for attempt in range(2):
        reply = await say(sampler, [system, *messages[1:]], seed + 100 + attempt, effort, max_tokens, window)
        if reply and not CORRECTION.search(prose(reply["content"])) and not await fault(name, reply["content"]):
            return reply
    return None


async def fault(name: str, text: str) -> str:
    """Why an answer's program is not usable ('' when it uses the repository's code within the rules and runs clean)."""
    program = grade.program(text)
    if program is None:
        return "the answer has no program in a code block"
    if not re.search(CORPORA[name].imports, program, re.M):
        return f"the program does not import the repository's code ({CORPORA[name].import_hint})"
    if broken := rules.problems(name, program):
        return broken[0]
    code, output = await contracts.run_checked(name, program)
    return "" if code == 0 else f"exit {code}:\n{output[-1200:]}"


async def answer(name: str, a) -> None:
    load_dotenv(ROOT / ".env")
    out = OUT / name
    questions = [json.loads(line) for line in open(out / "questions.jsonl")]
    path = out / "answers.jsonl"
    done = {(r["id"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    questions = [q for q in questions if q["group"].endswith(f"~{a.width}") == (a.width > 3)]
    if a.answered:  # only each group's first questions get answers; the rest are search practice (study_set)
        questions = [q for q in questions if int(q["id"].rsplit("#", 1)[1]) < a.answered]
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    extra = howto(name)
    counts, gate = collections.Counter(), asyncio.Semaphore(a.concurrency)
    print(f"[{name}] {len(questions)} questions x {a.samples} answers ({len(done)} done)", flush=True)

    async def one(q: dict, k: int):
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|{k}".encode()).digest()[:4], "big") % 2**30
        budget = 5 if seed % 2 else 20  # neither budget is learned as a habit
        opening = first_turn(name, q["evidence"])  # one move, within the smallest budget
        async with gate:
            # the exam's own end of budget, with the reads as the whole budget: the model must answer from them
            ep = await episode.play(sampler, name, q["question"], len(opening["tool_calls"]), a.max_tokens, 65_536,
                                    system_extra=extra, first_turn=opening, final_effort=a.effort, seed=seed,
                                    record_api_errors=True)
            first = ep.messages[-1]
            if ep.failed or ep.truncated or first.get("tool_calls") or not first["content"].strip():
                counts["no answer"] += 1
                return
            messages, final, repairs, copied = list(ep.messages), first, 0, False
            problem = await fault(name, final["content"])
            while problem and repairs < a.repairs:
                repairs += 1
                messages.append({"role": "user", "content": REPAIR.format(problem=problem)})
                reply = await say(sampler, messages, seed + repairs, a.effort, a.max_tokens)
                if reply is None:
                    break
                messages.append(reply)
                final, problem = reply, await fault(name, reply["content"])
            if repairs and not problem:
                copy = await fair_copy(sampler, name, ep.messages[:-1], final["content"], seed, a.effort, a.max_tokens)
                if copy is not None:  # its text; the thinking stays the first attempt's, which reasons from the reads
                    final, copied = copy, True  # (the copy's own is "write the answer" or talk about the note)
                elif CORRECTION.search(prose(final["content"])):
                    problem = "the corrected answer talks about its correction and no fair copy of it passed"
        counts["runs" if not problem else "fails"] += 1
        counts["repaired"] += bool(repairs and not problem)
        target = {"role": "assistant", "reasoning_content": first["reasoning_content"], "content": final["content"]}
        with open(path, "a") as f:  # the student's conversation: budget to spare, the reads, then the answer
            f.write(json.dumps({"id": q["id"], "sample": k, "budget": budget, "runs": not problem, "repairs": repairs,
                                "copied": copied, "problem": problem[:300],
                                "messages": episode.opening(name, q["question"], budget)
                                + ep.messages[2:-2] + [target]}) + "\n")
    await asyncio.gather(*(one(q, k) for q in questions for k in range(a.samples) if (q["id"], k) not in done))
    print(f"[{name}] answers: {dict(counts)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("stage", choices=["write", "answer"])
    p.add_argument("--per-group", type=int, default=3)
    p.add_argument("--width", type=int, default=3, help="units per group (5: wide groups, evidence in three files)")
    p.add_argument("--limit", type=int, default=0, help="only the N most-referenced units' groups (0: all)")
    p.add_argument("--samples", type=int, default=2, help="answers per question")
    p.add_argument("--repairs", type=int, default=2, help="corrections of an answer whose program fails")
    p.add_argument("--answered", type=int, default=3, help="answer only each group's first N questions (0: all)")
    p.add_argument("--effort", type=float, default=None, help="write: 0 to 0.99 (default 0.5); answer: thousandths (200)")
    p.add_argument("--max-tokens", type=int, default=12_000, help="per answering call")
    p.add_argument("--concurrency", type=int, default=256)
    a = p.parse_args()
    if a.stage == "write":
        a.effort = 0.5 if a.effort is None else a.effort
        asyncio.run(write(a.codebase, a))
    else:
        a.effort = 200 if a.effort is None else round(a.effort * 1000) if a.effort < 1 else int(a.effort)
        asyncio.run(answer(a.codebase, a))
