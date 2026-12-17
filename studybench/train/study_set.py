"""Supervised study examples from a codebase's verified practice material.

Everything here was written by Inkling 2 Mini itself with the source in view and confirmed by running the code
(valid machine studying: no other model writes or checks anything):
  fact      a mutation-verified catalog entry (practice/catalog.py). Its question is asked twice, in a user's words
            (`situation`) and in the code's words (`forward`); the reply says where the code lives and what it does,
            then shows the entry's program.
  contract  a practice task of the training split -> its reference program.
  note      a fact from the study notes (study_notes.py: one call per source unit, not run), asked in a user's words
            and in the code's words -> where the code lives and what it does; and each unit's summary, both ways
            round (what is this file for; where is the code that does this).
  exam      a practice exam question the model wrote itself (study_exam.py) -> its own answer with the right code in
            view: with tools in one search move (every window read at once: a second move costs about a thousand
            tokens and did not raise the score), and closed book. A question with no verified answer is still
            search practice: the conversation ends at the move that names the places and reads them.
            With `recite`, closed-book thinking goes on from where the code is to what the notes say it does (the
            studied facts about the question's evidence), on every question: with its answer where one is verified,
            otherwise as recall practice (`exam-recall`: the conversation ends with that thinking).
  index     (not in the default sources) the symbol index (study_index.py: no model writes it): for every public
            definition, where it is, how it opens (its signature as written) and the line a program imports it
            with; and for every file, the import lines for a handful of names a program would use together.
Each is rendered as the exam renders a question, in two forms with short replies:
  closed book  the exam's no-repository system prompt; one thinking line recalls where the code lives, then the answer;
  with tools   the exam's tool prompt (budget 5 or 20, by hash, so neither is learned as a habit); the same recall,
               then one read_file call per definition the answer depends on (its real output), then the answer.
No reply mentions notes or shown source, so nothing teaches the student to cite context it will not have, and the
number of reads follows what the question depends on, not the budget.

By default everything is studied. Two things can be kept out, for measuring: `holdout`, a share of the facts' and
notes' definitions and of the practice exam's groups (recall of what was not studied, a held-out loss); and
`challenge`, everything about the definitions behind the challenge practice tasks (data.grouped_split), so those
tasks test code the student never studied. The watch practice tasks are never study material.
"""
import collections
import functools
import hashlib
import json
import random
import re
from dataclasses import dataclass

from .. import notebook
from ..config import CODEBASES, MAX_READ_LINES, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from ..tools import SCHEMAS
from . import data, episode, study_exam, study_flow, study_index, study_moves, study_notes

SENTENCE = re.compile(r"(?<=[.!?])\s+")
SOURCES = ("facts", "contracts", "notes", "exam")
WITH_TOOLS = 1 / 3   # share of facts, notes and practice tasks also shown with tools (the reads triple their length)
IMPORT_DRILLS = 3    # import-line examples per file of the symbol index
NOTES = ROOT / "runs" / "study"
MARKED_LINE = re.compile(r"\b(?:the|this|that) marked line\b", re.I)
MARKED = re.compile(r"\bmarked (\w+)")
# a sentence about the end of a budget or about the teacher's instructions: untrue or meaningless for the student
LIMITED = re.compile(r"\b(instructions?|system prompt|the prompt|we are told|as told)\b|"
                     r"\b(tool|more|further|additional) (calls?|tools?|reads?|searche?s?)\b|\bnot allowed\b|\bbudget\b|"
                     r"\bcalls? (left|remain\w*)\b|\bused all\b|\bcan(no|')t (call|read|open|search|use)\b", re.I)


@dataclass
class Example:
    id: str
    kind: str              # <source>-<form>: fact-situation, fact-forward, fact-tools, contract, contract-tools,
                           # note-situation, note-question, note-tools, note-what, note-where, dense-situation,
                           # dense-question, exam-partial, exam-searched, exam-voted, exam-steady, exam-best,
                           # exam-tools, exam-closed, exam-search, exam-recall, exam-move, index-where, index-imports
    messages: list[dict]   # the conversation, assistant turns included (reasoning_content + content or tool_calls)
    path: str              # where the code lives: what a recall check looks for
    qual: str
    held_out: bool = False
    tools: list | None = None  # the tool declarations of a with-tools example
    thinking_only: bool = False  # studied as far as the last turn's thinking text (render.sft)


def where(d: dict) -> str:
    if not d.get("qual"):
        return f"module level of {d['path']}"
    return f"`{d['qual']}` in {d['path']} (lines {d['start']}-{d['end']})"


def share(salt: str, key: str) -> float:
    return int(hashlib.sha256(f"{salt}|{key}".encode()).hexdigest(), 16) / 16 ** 64


def budget_of(key: str) -> int:
    """The tool budget a with-tools example is shown under: either exam budget, so neither is learned as a habit."""
    return 5 if share("study-budget-v1", key) < 0.5 else 20


def fenced(name: str, program: str) -> str:
    return f"```{CORPORA[name].language.lower()}\n{program.strip()}\n```"


def conversation(name: str, question: str, thinking: str, answer: str) -> list[dict]:
    return episode.opening(name, question, 0) + [{"role": "assistant", "reasoning_content": thinking, "content": answer}]


async def searched(name: str, key: str, question: str, defs: list[dict], thinking: str, answer: str,
                   tidy: bool = False) -> list[dict]:
    """The same answer reached as an expert reaches it with tools: recall where the code is, read exactly that, answer."""
    budget = budget_of(key)
    calls = [{"id": f"read_{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps(a)}}
             for i, a in enumerate(study_exam.reads(name, defs, tidy))]
    outputs = [await episode.repo(name).call("read_file", c["function"]["arguments"]) for c in calls]
    if any(o.startswith("Error:") for o in outputs):
        raise ValueError(f"A study read failed for {key}")
    return (episode.opening(name, question, budget)
            + [{"role": "assistant", "reasoning_content": thinking, "content": "", "tool_calls": calls}]
            + [{"role": "tool", "tool_call_id": c["id"], "content": o} for c, o in zip(calls, outputs)]
            + [{"role": "assistant", "reasoning_content": "The code confirms it.", "content": answer}])


def facts(name: str) -> list[dict]:
    """The codebase's decisive catalog entries: each fact was confirmed by a mutant of its own decision lines."""
    rows = map(json.loads, CORPORA[name].out("catalog", "verified.jsonl").read_text().splitlines())
    return [r for r in rows if r.get("decisive")]


def fact_text(r: dict) -> str:
    """The fact with its dangling 'the marked line' resolved to the line number."""
    text = MARKED_LINE.sub(f"line {r['line']}", r["fact"])
    return MARKED.sub(lambda m: f"{m.group(1)} at line {r['line']}", text)


def rows(name: str, file: str) -> list[dict]:
    """A study artifact of the codebase (study_notes.py, study_exam.py); empty when it has not been made."""
    path = NOTES / name / file
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# a point that says what the answer or its program should do, not what the code does (the readers of 12-10: every
# such point they met was imprecise)
NORMATIVE = re.compile(r"\b(?:should|must|ought to|needs? to)\b|\bthe (?:program|report|answer|reproduction|script|"
                       r"write-up|reply|response|test)\b", re.I)


@functools.cache
def _lines(name: str, path: str) -> list[str]:
    return study_exam.units.lines_of(name, path)


CODE = re.compile(r"`([^`\n]{3,80})`")  # what a point gives as the code's own text
CHECKLIST = "What a full answer here has to establish:"  # how a taught final turn opens with --taught-points


def fit_points(name: str, q: dict) -> list[str]:
    """A practice question's points that are fit to recite: about the code (not NORMATIVE), sharing at least two
    words of four letters or more with the lines the question cites (the readers' vague filler shares none: "the
    two helpers are not the same path"), and quoting in backticks nothing that the cited files do not hold (`new
    Buffer(` for the code's `Buffer.from(`). What no rule here catches is a point that is well formed and wrong:
    2% of 181 points read against the code on commerce and 4.5% of 198 on OpenBot (12-10)."""
    code = {t for e in q.get("evidence", ()) for t in notebook.tokens(
        "\n".join(_lines(name, e["path"])[e["start"] - 1:e["end"]])) if len(t) >= 4}
    files = "\n".join("\n".join(_lines(name, path)) for path in dict.fromkeys(e["path"] for e in q.get("evidence", ())))
    return [p for p in q.get("points", ()) if not NORMATIVE.search(p)
            and len({t for t in notebook.tokens(p) if len(t) >= 4} & code) >= 2
            and all(s in files for s in CODE.findall(p))]


def quoted(name: str, lead: str, evidence: list[dict], most: int) -> str:
    """Closed-book thinking that recites before it answers: where the code is (`lead`), then the deciding lines
    themselves as the files have them, range by range in file order (ranges that touch are joined), up to `most`
    lines in all."""
    merged: list[list] = []
    for path, lo, hi in sorted({(e["path"], e["start"], e["end"]) for e in evidence}):
        if merged and merged[-1][0] == path and lo <= merged[-1][2] + 1:
            merged[-1][2] = max(merged[-1][2], hi)
        else:
            merged.append([path, lo, hi])
    out, room = [lead], most
    for path, lo, hi in merged:
        hi = min(hi, lo + room - 1)
        if hi < lo:
            break
        out.append(f"{path} (lines {lo}-{hi}):\n" + "\n".join(_lines(name, path)[lo - 1:hi]))
        room -= hi - lo + 1
    return "\n".join(out)


def recited(lead: str, evidence: list[dict], known: dict[str, list[dict]], most: int) -> str:
    """Closed-book thinking that recalls before it answers: where the code is (`lead`), then what the studied notes
    say about it: the facts whose lines overlap the evidence by more than a line (or wholly contain a one-line
    range), at most `most` (those overlapping the most), in file order, each as its note states it."""
    overlap = {}
    for e in evidence:
        for i, f in enumerate(known.get(e["path"], ())):
            lines = min(f["end"], e["end"]) - max(f["start"], e["start"]) + 1
            if lines >= min(2, e["end"] - e["start"] + 1, f["end"] - f["start"] + 1):
                overlap[e["path"], i] = overlap.get((e["path"], i), 0) + lines
    best = sorted(sorted(overlap, key=lambda k: -overlap[k])[:most], key=lambda k: (k[0], known[k[0]][k[1]]["start"]))
    return lead + "".join(f"\n- `{known[path][i]['symbol']}` in {path}: {known[path][i]['fact']}" for path, i in best)


def by_range(lead: str, evidence: list[dict], known: dict[str, list[dict]], most: int) -> str:
    """`recited` for notes with many short facts to a place (study_dense.py): the deciding ranges are gone through
    in turn, each giving its not yet taken fact that overlaps it most (by share of the fact's own lines, then by
    lines), until `most` are taken or none is left; written in file order as the notes state them, under one
    line for each file. (`recited` takes the facts that overlap the evidence by the most lines: with a dozen
    three-line facts to a range, all of them would come from the first ranges.)"""
    def ranked(e: dict) -> list[tuple[str, int]]:
        hits = []
        for i, f in enumerate(known.get(e["path"], ())):
            lines = min(f["end"], e["end"]) - max(f["start"], e["start"]) + 1
            if lines >= min(2, e["end"] - e["start"] + 1, f["end"] - f["start"] + 1):
                hits.append((-lines / (f["end"] - f["start"] + 1), -lines, f["start"], i))
        return [(e["path"], i) for *_, i in sorted(hits)]
    queues, taken = [ranked(e) for e in evidence], []
    while len(taken) < most and any(queues):
        for q in queues:
            while q and q[0] in taken:
                q.pop(0)
            if q and len(taken) < most:
                taken.append(q.pop(0))
    best, out = sorted(taken, key=lambda k: (k[0], known[k[0]][k[1]]["start"])), lead
    for n, (path, i) in enumerate(best):  # each file named once: a path is a third of a short fact's bullet
        out += (f"\nIn {path}:" if not n or best[n - 1][0] != path else "") + f"\n- `{known[path][i]['symbol']}`: {known[path][i]['fact']}"
    return out


def dense_facts(name: str) -> dict[str, list[dict]]:
    """path -> the facts of the dense notes (study_dense.py), as studied_facts gives the notes' own."""
    known: dict[str, list[dict]] = {}
    for unit in rows(name, "notes-dense.jsonl"):
        for f in unit["facts"]:
            known.setdefault(unit["path"], []).append({**f, "path": unit["path"]})
    return known


def indexed(name: str) -> list[Example]:
    """The symbol index as closed-book examples. `index-where`: one per name, every definition of that name with its
    lines, its opening lines as written and its import line. `index-imports`: for each file, IMPORT_DRILLS times,
    the import lines for two of its importable names and up to three it uses from other files (the code graph's
    references), as a program that exercises the file needs them together."""
    entries, title, lang, out = rows(name, "index.jsonl"), CODEBASES[name].title, CORPORA[name].language.lower(), []
    by_qual: dict[str, list[dict]] = {}
    for d in entries:
        by_qual.setdefault(d["qual"], []).append(d)
    for qual, places in by_qual.items():
        cards = [f"`{d['path']}` (lines {d['start']}-{d['end']}):\n\n```{lang}\n{d['header']}\n```"
                 + (f"\n\n```{lang}\n{d['import']}\n```" if d["import"] else "") for d in places]
        out.append(Example(f"index:{qual}", "index-where", conversation(
            name, f"Where is `{qual}` defined in the {title} codebase, and how does it start?",
            "This is " + "; ".join(where(d) for d in places) + ".", "\n\n".join(cards)), places[0]["path"], qual))
    G, importable = graph.load(name), {}
    for d in entries:
        if d["import"]:
            importable.setdefault(d["path"], []).append(d)
    path_of = {key: node["path"] for key, node in G["nodes"].items()}
    used: dict[str, list[dict]] = {}  # file -> importable definitions of other files that it refers to
    for source, target, *_ in G["edges"]["refs"]:
        d = G["nodes"].get(target)
        if d and path_of.get(source) in importable and d["path"] != path_of[source]:
            used.setdefault(path_of[source], []).extend(x for x in importable.get(d["path"], ()) if x["qual"] == d["qual"])
    for path, own in importable.items():
        others = list({d["qual"]: d for d in used.get(path, ())}.values())
        for i in range(IMPORT_DRILLS):
            rng = random.Random(f"index-imports|{path}|{i}")
            picked = rng.sample(own, min(2, len(own))) + rng.sample(others, min(3, len(others)))
            if len(picked) < 2:
                continue
            names: dict[str, list[str]] = {}
            for d in picked:
                names.setdefault(d["path"], []).append(d["name"])
            lines = sorted(study_index.import_line(name, study_index.module(name, p), ns) for p, ns in names.items())
            out.append(Example(f"index:{path}:imports:{i}", "index-imports", conversation(
                name, "Write the import lines a program needs to use " + ", ".join(f"`{d['name']}`" for d in picked)
                + f" from the {title} codebase.", "These are " + "; ".join(where(d) for d in picked) + ".",
                fenced(name, "\n".join(lines))), path, picked[0]["qual"]))
    return out


def with_alternates(name: str, move: dict, samples: list) -> dict:
    """An opening move that goes on, after the windows it has, to the student's own next-best guesses (the windows
    its sampled moves asked for most often, study_moves.py), up to study_exam.MOVE reads in all."""
    windows = [json.loads(c["function"]["arguments"]) for c in move["tool_calls"]]
    taken, extra = [(w["path"], w["start_line"], w["end_line"]) for w in windows], []
    for path, lo, hi in study_moves.ranked(samples, taken):
        if path not in episode.repo(name).files:
            continue  # a file the student made up, or one the exam hides
        last = len(study_exam.units.lines_of(name, path))
        if lo <= last and len(windows) + len(extra) < study_exam.MOVE:
            extra.append({"path": path, "start": lo, "end": min(hi, last)})
    if not extra:
        return move
    extra.sort(key=lambda w: (w["path"], w["start"]))  # the order study_exam.located names them in
    places = [text for _, text in study_exam.located(name, extra)]
    return study_exam.turn(move["reasoning_content"].rstrip(".") + "; ", places, windows + [
        {"path": w["path"], "start_line": w["start"], "end_line": w["end"]} for w in extra])


PLACE = re.compile(r"(\S+) \(lines (\d+)-(\d+)\)")


def voted_move(name: str, samples: list, said: list[str] = ()) -> dict | None:
    """One opening move from several of the student's own (study_moves.py). It reads the windows the samples asked
    for most, up to study_exam.MOVE: overlapping windows of a file are one place, read at the extent most samples
    asked for (the widest of those); between places with as many votes, one asked for by a sample that named only
    files that exist comes first. Its thinking names, for each window, up to two line ranges the samples' own
    thinking pointed to inside it (the most often named, none overlapping another by half), each under the name
    the code graph gives the definition around it (study_exam.located): the ranges are the student's, the names
    are the code's. A window no sample put a range in is named by its own lines. No evidence is used.
    (The audit of 12-06, 14 moves against the source: the windows merged faithfully and opened 53% of the deciding
    files where a single sample opens 39%, but 14 of the 79 places copied from the samples' thinking were wrong: a
    name that does not exist, a name on another definition's lines, a range past its window or the file's end, one
    place three times over. A sample's words are its guesses; a study example must not repeat the wrong ones.)"""
    files = episode.repo(name).files
    length = lambda path: len(study_exam.units.lines_of(name, path))  # noqa: E731
    clean = [all(path in files for path, _, _ in reads) for reads in samples]
    groups: list[dict] = []
    for i, reads in enumerate(samples):
        for path, lo, hi in reads:
            if path not in files or not 1 <= lo <= min(hi, length(path)):
                continue
            hi = min(hi, length(path), lo + MAX_READ_LINES - 1)
            g = next((g for g in groups if g["path"] == path and any(lo <= b and a <= hi for a, b in g["extents"])), None)
            if g is None:
                groups.append(g := {"path": path, "extents": collections.Counter(), "votes": set()})
            g["extents"][lo, hi] += 1
            g["votes"].add(i)
    order = sorted(range(len(groups)), key=lambda k: (-len(groups[k]["votes"]), -max(clean[i] for i in groups[k]["votes"]), k))
    windows: list[dict] = []
    for k in order:
        (lo, hi), _ = max(groups[k]["extents"].items(), key=lambda kv: (kv[1], kv[0][1] - kv[0][0]))
        if len(windows) < study_exam.MOVE and not any(w["path"] == groups[k]["path"] and lo <= w["end"] and w["start"] <= hi
                                                      for w in windows):
            windows.append({"path": groups[k]["path"], "start": lo, "end": hi})
    if not windows:
        return None
    windows.sort(key=lambda w: (w["path"], w["start"]))
    pointed = [collections.Counter() for _ in windows]  # for each window, the line ranges the samples named inside it
    for text in said:
        for path, lo, hi in ((m.group(1), int(m.group(2)), int(m.group(3))) for m in PLACE.finditer(text)):
            for i, w in enumerate(windows):
                if path == w["path"] and w["start"] <= lo <= hi <= w["end"]:
                    pointed[i][lo, hi] += 1
                    break
    spans = []
    for w, ranges in zip(windows, pointed):
        kept = []
        for (lo, hi), _ in sorted(ranges.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(kept) < 2 and not any(2 * (min(hi, b) - max(lo, a) + 1) >= min(hi - lo, b - a) + 1 for a, b in kept):
                kept.append((lo, hi))
        spans += [{"path": w["path"], "start": lo, "end": hi} for lo, hi in sorted(kept)] or [w]
    return study_exam.turn(study_exam.LEAD, [text for _, text in study_exam.located(name, spans)],
                           [{"path": w["path"], "start_line": w["start"], "end_line": w["end"]} for w in windows])


def kept_facts(facts: list[dict], per_unit: int, spread: bool) -> list[tuple[int, dict]]:
    """(index, fact) of the facts of a unit that are studied under a cap of `per_unit`: the first ones, or with
    `spread` ones evenly apart in the unit's lines (the first three of a unit cover a third of it)."""
    numbered = list(enumerate(facts))
    if not per_unit or len(numbered) <= per_unit:
        return numbered
    if not spread:
        return numbered[:per_unit]
    order = sorted(numbered, key=lambda x: x[1]["start"])
    picks = {round(j * (len(order) - 1) / max(1, per_unit - 1)) for j in range(per_unit)}
    return sorted((order[p] for p in picks), key=lambda x: x[0])


def studied_facts(name: str, units: int = 0, per_unit: int = 0, spread: bool = False) -> dict[str, list[dict]]:
    """path -> the notes' facts a student studies (all, or with a large codebase's caps): what it can recall."""
    central = {u["id"] for u in study_notes.ordered(name)[:units]} if units else None
    known: dict[str, list[dict]] = {}
    for unit in rows(name, "notes.jsonl"):
        for _, f in kept_facts(unit["facts"], per_unit, spread) if central is None or unit["unit"] in central else ():
            known.setdefault(unit["path"], []).append({**f, "path": unit["path"]})
    return known


def unlimited(thinking: str) -> str:
    """The thinking without sentences saying no more searching is possible: the answers were written at the end of a
    budget, and the student will have budget to spare."""
    kept = [x for x in SENTENCE.split(thinking.strip()) if x and not LIMITED.search(x)]
    return " ".join(kept) or "The code I read answers this."


def capped(thinking: str, limit: int) -> str:
    """The thinking's first sentences, as many as fit in `limit` characters (0: all of it; a first sentence longer
    than that is cut at a word)."""
    if not limit or len(thinking) <= limit:
        return thinking
    kept = ""
    for sentence in SENTENCE.split(thinking):
        if len(kept) + len(sentence) + 1 > limit:
            break
        kept = f"{kept} {sentence}".strip()
    return kept or thinking[:limit].rsplit(None, 1)[0]


async def examples(name: str, sources: tuple[str, ...] = SOURCES, holdout: float = 0.0, challenge: bool = False,
                   units: int = 0, per_unit: int = 0, per_question: int = 0, think_cap: int = 0,
                   wide_answers: bool = False, recite: int = 0, rounds: int = 1, worked: bool = False,
                   tidy: bool = False, alternates: str = "", spread: bool = False, sieve: bool = False,
                   flow: bool = False, flows: bool = False, derived: str = "", look: str = "",
                   moves: bool = False, settled: bool = False, taught: str = "", answers_file: str = "",
                   dense: int = 0, partial: int = 0, dense_notes: str = "", taught_recall: int = 0,
                   aims: bool = False, wide_reads: int = 0, searches: str = "",
                   taught_moves: bool = True, voted: str = "", steady: str = "", best: str = "",
                   best_runs: bool = False, best_final: bool = False, taught_verified: bool = False,
                   points: int = 0, taught_points: bool = False, code: int = 0, code_rounds: int = 0,
                   unread: int = 0) -> list[Example]:
    """Every study example of a codebase from the chosen sources; `held_out` ones are for measuring, never training.
    For a codebase too large to study whole in one run: `units` keeps the notes' facts of only that many units (the
    most-referenced files first; every unit's summary is still studied, so the student knows where everything is)
    and `per_unit` only each unit's first facts; `per_question` keeps that many verified answers of a practice
    exam question (0: all). `think_cap` keeps only the first sentences of an answer's thinking, up to that many
    characters (0: all of it). `wide_answers` also studies the verified answers of wide questions (study-f2 studies
    a wide question's opening move only). `recite`: closed-book thinking recalls up to that many studied facts
    about the question's evidence before answering, and every question is recall practice (0: study-f2, where it
    only says where the code is). `rounds`: how many writings of the practice exam are studied (study-f2: the
    first; a top-up of every group with `study_exam write` is one more round). `worked`: the practice exam's answers
    are the worked ones (study_work.py: programs that assert, write-ups made from the real output, a short working
    as the thinking) instead of study_exam's. `tidy`: search moves read no window twice (study_exam.reads). `alternates`: the label of
    a file of the student's own sampled opening moves (study_moves.py); a practice question's opening move then
    reads the evidence and, up to five reads, the windows those moves asked for most (so does a worked answer's,
    whose answer then follows reads of which some are beside the point, as the student's will be). `spread`: under
    `per_unit` the facts kept are evenly apart in the unit, not its first ones. `sieve` (with `worked`): rows
    that study_work.sound turns away are not studied, and a closed-book example's thinking names only the
    question's own code (found by the fifth reading of the data; runs before it studied everything kept). `flow`:
    where an answer's program has been traced (study_flow.py), its opening move with tools reads what the program
    ran (the functions along its flow, up to five windows) instead of the lines the question's writer named, and
    that move is also search practice by itself; closed-book examples are as they were. `flows`: the questions
    and worked answers written along flows, program first (study_flow work), are studied too. `derived` (with
    `worked`): the label of a file of answers that replace the worked ones as the with-tools answer examples (`answers`:
    study-f2's answers, thinking as f2 studied it; `study_work --real`: worked-real; `study_derive`: derived, the
    teacher's own reasoning; `study_forward`: forward, the worked answers rewritten with a forward derivation as the
    thinking and an assert for each thing asked); every other example (closed book, recall, search, notes) is as
    without it. `moves` (with `derived`): a worked answer that has no derived version is still studied as far as its
    opening move (`exam-move`: the conversation ends there), so the search practice is what it is without
    `derived` and only final turns differ. `settled` (with `derived`): a derived answer whose thinking leaves a value
    to the program (study_forward.DEFERS: the code that decides it was not read) counts as not derived; at the exam
    no program runs, and a value left to it is a claim not made. `look`: the label of a file of second-look
    examples (study_look.py: the student's own opening move as context, then one more move or the answer, then the
    derived answer), studied as well. `taught`: the label of a file of on-policy teaching, or several with commas
    between them, e.g. rows written at a five-call budget and rows written at twenty (study_teach.py: the
    student's own opening move as context, then the turns of the same model without its adapter from there),
    studied as `exam-taught`. `answers_file`: the verified answers are read from this file of the study folder
    instead of worked.jsonl (answers.jsonl without `worked`): a later, larger generation in the same form.
    `dense`: the dense notes (study_dense.py: one short fact for every behaviour, about eight times the notes'
    number) are studied as well, each asked both ways (`dense-situation`, `dense-question`), and closed-book
    thinking recalls up to `dense` of them about the question's evidence, range by range (`by_range`), in place of
    `recite` of the notes' own facts. `points` (with `recite`; 12-10): the recital is the question's own points,
    what the model wrote a full answer must establish (questions.jsonl; 30,000 and 40,000 of them, never studied
    before), and the questions of the writings after `rounds`, up to writing `points`, are studied closed book as
    that thinking alone (`exam-points`): the place and the points. `taught_points` (with `taught`; 12-11): a
    taught row's final turn opens with the practice question's own points as a check-list ("What a full answer here
    has to establish: ...") before the teacher's reasoning: with all of a question's code on screen a fifth of the
    credit is still lost, most of it to things the answer never asserts or explains, and the points are the
    model's own account, written with the code in view, of what an answer to that question must cover.
    `code` (with `recite`; 12-11): the closed-book recital is the deciding lines themselves, quoted from the files
    under their places, up to `code` lines (`quoted`), and the questions of the writings after `rounds`, up to
    writing `code_rounds`, are studied closed book as that thinking alone (`exam-quote`). Why: closed book the
    adapter already names line ranges that hold 45% of a development question's deciding spans, which is what one
    notebook result shows (55%), and an adapter that has such lines on screen scores 47% to 58% where it scores
    31% to 37% from memory; and the practice questions together cite 94% of the studied lines, each 12 to 17
    times, so reciting the evidence of every question is also how the source is memorised. `unread`: a writing
    of the practice exam left out of `points` and `code_rounds`, so that a round stays that no stage has studied
    (study_decode chooses the sampling temperature on such a round). `partial` (with `dense`): a question's first verified answer is also studied
    after an opening move that read only some of its evidence (half its ranges, drawn by the example's key; the
    move is context, not studied): the answer turn's thinking recalls up to `partial` dense facts about the ranges
    the move did not show, then goes on as the worked answer does (`exam-partial`). It is the closed-book recall
    for the code a search missed: by hand, the facts about what the reads missed were worth 3.3 points at k5.
    `dense_notes`: a dense notes file of the study folder whose facts are studied (both ways of asking) with every
    other example as it is without it: the knowledge alone, no change to what an answer recalls (`dense` studies
    notes-dense.jsonl, or this file when it is given, and changes the recall as well). `taught_recall` (with
    `taught`): the thinking a taught answer turn studies opens with up to that many studied facts about the
    question's deciding lines that no read of the conversation showed (`recited`, as closed book), and goes on with
    the teacher's reasoning. The teacher is the model without the adapter and reasons from the screen alone; the
    cheatsheet arm, with a page of notes in its prompt, earns more on claims about code it did not read (0.65 and
    0.45 against stage 3's 0.61 and 0.36) though it opens fewer of the deciding files. `aims`: the thinking of a
    practice question's opening move goes through what the question asks, a place for each (study_aim.py), instead
    of listing the places, wherever a move is studied (search practice, a verified answer's own move, and the
    closed-book thinking that opens with it); a place the aim on file does not cover keeps its bare form.
    `wide_reads`: the search practice's opening moves (a practice question's and a note's) read windows of this
    many lines instead of study_exam.WIDE (150). At k5 the adapters' reads are 120 lines where the tool allows 200
    and the unstudied model reads 170-184; every read widened to 200 lines puts 4.2 (commerce) and 3.2 (OpenBot)
    more points of a development question's deciding spans on screen, the aim unchanged. `searches`: the label
    of a file of the student's own search phases chosen by what they found (study_search.py: of several tries on
    an unstudied question, the one that showed the most of its evidence), whose follow-up moves are studied as
    `exam-searched`. `taught_moves` (with `taught`): False studies the taught answer turns only, not the
    teacher's own moves (one in six of which adds evidence): for a stage that takes its moves from `searches`. `voted`: the label of a file of the student's own sampled
    opening moves (study_moves.py) on questions it has not studied; for each, one opening move that reads the
    windows those samples asked for most, up to study_exam.MOVE (`exam-voted`; no evidence is used). One sampled
    move is a draw from a belief that holds more right places than it reads: the five most-requested windows of
    five samples show 67.6% of a development question's deciding spans where one move shows 56.4%, and score 4.1
    points more at k5 for 370 tokens (top_moves.py, 12-06). With `alternates` (the same file) the studied
    questions' moves read the evidence and then the student's own next guesses, so every move studied reads its
    five likeliest places. `steady`: the label of a file of the student's own answers to unstudied questions
    sampled at a low temperature (study_steady.py), closed book and with tools, studied whole as `exam-steady`:
    at the exam's temperature of 1.0 a recitation adapter loses 7-9 points to the draw, and a policy trained
    toward its low-temperature samples is nearer, at 1.0, to what it was at the low one. `best`: the label of a
    file of the student's own answers to unstudied questions, several a question, each scored by Inkling against
    the question's rubric as the exam's are (study_best.py); of each question the one ranked first is studied
    whole as `exam-best`, where the judging separates it from the rest (`best_runs`: only answers whose program
    ran in the sandbox; `best_final`: only the answer turn is trained, the search before it being context, and a
    row is fit by that turn alone: the form for a long budget). `taught_verified` (with `taught`): where the
    teacher's answer has been made to run under the practice rules (study_verify.py), its final turn is studied
    whole, the taught reasoning as its thinking and that answer as its text."""
    from . import study_aim, study_best, study_search, study_steady, study_teach, study_verify, study_work  # (study_work imports this module)
    pool = data.tasks(name) if CORPORA[name].out("contracts", "prompts.jsonl").exists() else []
    train, reserved_tasks = data.grouped_split(pool) if challenge else ([t for t in pool if not t.watch], [])
    reserved: dict[str, set] = {}
    for t in reserved_tasks:
        for d in t.defs:
            reserved.setdefault(d["path"], set()).add((d["start"], d["end"]))

    def studied(path: str, start: int, end: int) -> bool:
        return not any(start <= e and s <= end for s, e in reserved.get(path, ()))

    private, out, wide = str(ROOT.parent), [], wide_reads or study_exam.WIDE
    for r in facts(name) if "facts" in sources and CORPORA[name].out("catalog", "verified.jsonl").exists() else ():
        start, end = (r["start"], r["end"]) if r.get("def") else (r["line"], r["line"])
        if not studied(r["path"], start, end):
            continue
        key, site = r.get("def") or f"{r['path']}:{r['line']}", f"{r['path']}:{r['line']}:{r['kind']}"
        held = share("fact-holdout-v1", key) < holdout
        thinking = f"This is {where(r)}; the decisive code is line {r['line']}: `{r['text'].strip()[:160]}`."
        answer = f"{fact_text(r)}\n\n{fenced(name, r['program'])}"
        for form in ("situation", "forward"):
            out.append(Example(f"{site}:{form}", f"fact-{form}", conversation(name, r[form], thinking, answer),
                               r["path"], r.get("qual") or "", held))
        if share("with-tools-v1", site) < WITH_TOOLS:
            span = {"path": r["path"], "start": start, "end": end}
            out.append(Example(f"{site}:tools", "fact-tools",
                               await searched(name, site, r["situation"], [span], thinking, answer),
                               r["path"], r.get("qual") or "", held, SCHEMAS))
    references = {r["id"]: r["reference"] for r in map(
        json.loads, CORPORA[name].out("contracts", "prompts.jsonl").read_text().splitlines())} if pool else {}
    for t in train if "contracts" in sources else ():
        thinking, answer = "This depends on " + "; ".join(where(d) for d in t.defs[:3]) + ".", fenced(name, references[t.id])
        path, qual = t.defs[0]["path"], t.defs[0]["qual"]
        out.append(Example(t.id, "contract", conversation(name, t.question, thinking, answer), path, qual))
        if share("with-tools-v1", t.id) < WITH_TOOLS:
            out.append(Example(t.id + ":tools", "contract-tools", await searched(
                name, t.id, t.question, t.defs[:3], thinking, answer), path, qual, False, SCHEMAS))
    if "index" in sources:
        out += indexed(name)
    title = CODEBASES[name].title
    central = {u["id"] for u in study_notes.ordered(name)[:units]} if units else None
    known: dict[str, list[dict]] = {}  # path -> the notes' facts that are studied (what closed-book thinking can recall)
    for unit in rows(name, "notes.jsonl") if "notes" in sources else ():
        path, (lo, hi) = unit["path"], unit["lines"]
        held = share("note-holdout-v1", unit["unit"]) < holdout
        here = f"`{path}` (lines {lo}-{hi})"
        out.append(Example(f"{unit['unit']}:what", "note-what", conversation(
            name, f"What is `{path}`, lines {lo}-{hi}, in {title} for?", f"Recalling {here}.", unit["summary"]),
            path, "", held))
        out.append(Example(f"{unit['unit']}:where", "note-where", conversation(
            name, f"Where in the {title} codebase is the code that does this?\n\n{unit['summary']}",
            "This describes one file I know.", f"{here}."), path, "", held))
        for i, f in kept_facts(unit["facts"], per_unit, spread) if central is None or unit["unit"] in central else ():
            if not studied(path, f["start"], f["end"]):
                continue
            key, d = f"{unit['unit']}:{i}", {"path": path, "qual": f["symbol"], "start": f["start"], "end": f["end"]}
            if not held:
                known.setdefault(path, []).append({**f, "path": path})
            thinking = f"This is {where(d)}."
            out.append(Example(f"{key}:situation", "note-situation", conversation(name, f["situation"], thinking, f["fact"]),
                               path, f["symbol"], held))
            out.append(Example(f"{key}:question", "note-question", conversation(name, f["question"], thinking, f["fact"]),
                               path, f["symbol"], held))
            if share("with-tools-v1", key) < WITH_TOOLS:
                out.append(Example(f"{key}:tools", "note-tools", await searched(
                    name, key, f["situation"], [d], thinking, f["fact"], tidy), path, f["symbol"], held, SCHEMAS))
            else:  # search practice on the fact: the opening move only (a few hundred tokens)
                out.append(Example(f"{key}:search", "note-search", episode.opening(name, f["situation"], budget_of(key))
                                   + [study_exam.first_turn(name, [d], tidy=tidy, wide=wide)], path, f["symbol"], held, SCHEMAS))
    recall, facts_known, most = (by_range, {}, dense) if dense else (recited, known, recite)
    told = (lambda q: {"q": q}) if points or code else (lambda q: {})  # (those recitals read the question itself)
    for unit in rows(name, dense_notes or "notes-dense.jsonl") if (dense or dense_notes) and "notes" in sources else ():
        path = unit["path"]
        for i, f in enumerate(unit["facts"]):
            if not studied(path, f["start"], f["end"]):
                continue
            key, d = f"dense:{unit['unit']}:{i}", {"path": path, "qual": f["symbol"], "start": f["start"], "end": f["end"]}
            facts_known.setdefault(path, []).append({**f, "path": path})
            for form in ("situation", "question"):
                if f[form]:  # (study_dense.fit leaves out a way of asking that names line numbers)
                    out.append(Example(f"{key}:{form}", f"dense-{form}", conversation(
                        name, f[form], f"This is {where(d)}.", f["fact"]), path, f["symbol"]))
    every = rows(name, "questions.jsonl") if "exam" in sources else []
    questions = {q["id"]: q for q in every if q.get("round", 1) <= rounds}
    if points:  # closed book the recital is the question's own points (below), not the notes' facts about its lines
        recall = lambda lead, evidence, known, most, q=None: lead + "".join(f"\n- {p}" for p in fit_points(name, q or {}))  # noqa: E731
    if code:  # ... or the deciding lines themselves, as the files have them
        recall = lambda lead, evidence, known, most, q=None: quoted(name, lead, (q or {}).get("evidence", evidence), code)  # noqa: E731
    if flows and "exam" in sources:
        questions |= {q["id"]: q for q in rows(name, "flow-questions.jsonl")}
    used = {}
    aimed = {r["id"]: r for r in rows(name, "aims.jsonl")} if aims else {}
    own = {r["id"]: r["samples"] for r in rows(name, f"moves-{alternates}.jsonl")} if alternates else {}
    answers = (rows(name, answers_file or ("worked.jsonl" if worked else "answers.jsonl"))
               + (rows(name, "flow-worked.jsonl") if flows else []))
    derivations = [r for r in rows(name, f"{derived}.jsonl") if r["runs"]] if derived else None
    if settled and derivations:
        from . import study_forward  # (it imports study_work, which imports this module)
        lines = lambda r: "\n".join((r["messages"][-1].get("reasoning_content") or "").splitlines()[1:-2])  # noqa: E731
        derivations = [r for r in derivations if not study_forward.DEFERS.search(lines(r))]
    rewritten = {(r["id"], r["sample"]) for r in derivations or ()}
    flows = {(r["id"], r["sample"]): r["ran"] for r in rows(name, "flows.jsonl") if flow and r["ran"]
             and r["source"] == ("worked.jsonl" if worked else "answers.jsonl")}
    for row in sorted(answers, key=lambda r: (r["id"], r["sample"])) if "exam" in sources else ():
        if not row["runs"] or (per_question and used.get(row["id"], 0) >= per_question) or (
                sieve and not study_work.sound(row)):
            continue  # an answer is study material only if its program ran against the real code
        q, msgs = questions.get(row["id"]), row["messages"]
        if q is None or msgs[1]["content"] != q["question"] or (study_exam.wide(q) and not wide_answers):
            continue  # an answer to an earlier writing of the questions, or one this recipe does not study
        if row["id"] in aimed:  # the answer's own opening move, thing by thing
            msgs = msgs[:2] + [{**msgs[2], "reasoning_content": study_aim.aimed(msgs[2]["reasoning_content"], aimed[row["id"]])}] + msgs[3:]
        used[row["id"]] = n = used.get(row["id"], 0) + 1
        if not all(studied(e["path"], e["start"], e["end"]) for e in q["evidence"]):
            continue
        held, key = share("exam-holdout-v1", q["group"]) < holdout, f"{row['id']}:{row['sample']}"
        thinking = msgs[-1].get("reasoning_content") or ""  # a worked answer's is a working written for it
        final = {**msgs[-1], "reasoning_content": capped(thinking if worked else unlimited(thinking), think_cap)}
        # closed book the thinking opens with where the question's code is (a worked answer's move also names
        # what its teacher looked up besides)
        lead = study_exam.first_turn(name, q["evidence"], tidy=tidy)["reasoning_content"] if sieve else msgs[2]["reasoning_content"]
        along = [s for s in study_flow.footprint(name, flows[row["id"], row["sample"]], q["evidence"])
                 if s["path"] in episode.repo(name).files] if (row["id"], row["sample"]) in flows else []
        if along:  # the move reads what the answer's program ran
            move = study_flow.move(name, along)
            msgs = msgs[:2] + [move] + [{"role": "tool", "tool_call_id": c["id"], "content": await episode.repo(name).call(
                "read_file", c["function"]["arguments"])} for c in move["tool_calls"]] + [msgs[-1]]
            if n == 1:
                out.append(Example(f"{key}:flow", "exam-search", msgs[:3], move["tool_calls"] and json.loads(
                    move["tool_calls"][0]["function"]["arguments"])["path"], "", held, SCHEMAS))
        elif (move := with_alternates(name, msgs[2], own.get(row["id"], ()))) is not msgs[2]:
            more = [{"role": "tool", "tool_call_id": c["id"], "content": await episode.repo(name).call(
                "read_file", c["function"]["arguments"])} for c in move["tool_calls"][len(msgs[2]["tool_calls"]):]]
            msgs = msgs[:2] + [move] + msgs[3:-1] + more + [msgs[-1]]
        msgs = msgs[:-1] + [final]
        paths = list(dict.fromkeys(e["path"] for e in q["evidence"]))
        if derivations is None:
            out.append(Example(f"{key}:tools", "exam-tools", msgs, paths[0], "", held, SCHEMAS))
        elif moves and (row["id"], row["sample"]) not in rewritten:
            out.append(Example(f"{key}:move", "exam-move", msgs[:3], paths[0], "", held, SCHEMAS))
        if n == 1:
            closed, answer = (recall(lead, q["evidence"], facts_known, most, **told(q)) if recite else lead), final["content"]
            if recite and closed != lead and row.get("closed") and not points and not code:
                answer = row["closed"]  # written from the recalled facts alone (study_work): nothing it cannot recall
            elif worked:  # closed book the working follows the recall: the rule, the expectation checked, the cases
                closed += "\n" + final["reasoning_content"]
            out.append(Example(f"{key}:closed", "exam-closed", conversation(name, q["question"], closed, answer),
                               paths[0], "", held))
            if partial and dense and len(q["evidence"]) > 1:
                drawn = sorted(q["evidence"], key=lambda e: share("exam-partial-v1", f"{key}:{e['path']}:{e['start']}"))
                move = study_exam.first_turn(name, drawn[:len(drawn) // 2], tidy=tidy)
                read = [json.loads(c["function"]["arguments"]) for c in move["tool_calls"]]
                unread = [e for e in q["evidence"] if not any(w["path"] == e["path"] and w["start_line"] <= e["start"]
                                                             and e["end"] <= w["end_line"] for w in read)]
                recalled = by_range("", unread, facts_known, partial).lstrip("\n")
                if recalled:
                    results = [{"role": "tool", "tool_call_id": c["id"], "content": await episode.repo(name).call(
                        "read_file", c["function"]["arguments"])} for c in move["tool_calls"]]
                    out.append(Example(f"{key}:partial", "exam-partial", row["messages"][:2] + [{**move, "given": True}]
                                       + results + [{**final, "reasoning_content": recalled + "\n" + final["reasoning_content"]}],
                                       paths[0], "", held, SCHEMAS))
    for q in questions.values():  # search practice: where does this question's answer live? (no answer needed)
        if q["id"] not in used and all(studied(e["path"], e["start"], e["end"]) for e in q["evidence"]):
            held = share("exam-holdout-v1", q["group"]) < holdout
            move = study_exam.first_turn(name, q["evidence"], tidy=tidy, wide=wide)
            if q["id"] in aimed:
                move = {**move, "reasoning_content": study_aim.aimed(move["reasoning_content"], aimed[q["id"]])}
            out.append(Example(f"{q['id']}:search", "exam-search", episode.opening(name, q["question"], budget_of(q["id"]))
                               + [with_alternates(name, move, own.get(q["id"], ()))], q["evidence"][0]["path"], "", held,
                               SCHEMAS))
            recalled = recall(move["reasoning_content"], q["evidence"], facts_known, most, **told(q)) if recite else ""
            if recite and recalled != move["reasoning_content"]:  # recall practice (when a studied fact is about it):
                out.append(Example(f"{q['id']}:recall", "exam-recall", conversation(name, q["question"], recalled, "."),
                                   q["evidence"][0]["path"], "", held, thinking_only=True))  # closed book, that thinking
    later, kind = (points, "exam-points") if points else (code_rounds if code else 0, "exam-quote")
    for q in every if later else ():  # the later writings: closed book, where the code is and the recital, as thinking
        if rounds < q.get("round", 1) <= later and q.get("round", 1) != unread \
                and all(studied(e["path"], e["start"], e["end"]) for e in q["evidence"]):
            lead = study_exam.first_turn(name, q["evidence"], tidy=tidy, wide=wide)["reasoning_content"]
            out.append(Example(f"{q['id']}:{kind.split('-')[1]}", kind, conversation(name, q["question"], recall(lead, (), {}, 0, q), "."),
                               q["evidence"][0]["path"], "", share("exam-holdout-v1", q["group"]) < holdout, thinking_only=True))
    for r in derivations or ():  # the with-tools answers whose thinking is the teacher's own reasoning
        q = questions.get(r["id"])
        if q is None or r["messages"][1]["content"] != q["question"] or (study_exam.wide(q) and not wide_answers) \
                or not all(studied(e["path"], e["start"], e["end"]) for e in q["evidence"]):
            continue
        held = share("exam-holdout-v1", q["group"]) < holdout
        msgs = r["messages"]
        if derived == "answers":  # study-f2's own answers, their thinking as study-f2 studied it
            msgs = msgs[:-1] + [{**msgs[-1], "reasoning_content": unlimited(msgs[-1].get("reasoning_content") or "")}]
        out.append(Example(f"{r['id']}:{r['sample']}:real", "exam-tools", msgs, q["evidence"][0]["path"], "", held,
                           SCHEMAS))
    for r in rows(name, f"look-{look}.jsonl") if look else ():
        if r["runs"]:
            q = questions.get(r["id"]) or {}
            out.append(Example(f"{r['id']}:look:{r['budget']}", "exam-look", r["messages"],
                               (q.get("evidence") or [{"path": ""}])[0]["path"], "", False, SCHEMAS))
    asked = {q["id"]: q for q in rows(name, "questions.jsonl")} if taught and (taught_recall or taught_points) else {}
    book, every_q = None, None
    for label in filter(None, taught.split(",")):
        answers = {}
        if taught_verified:  # study_verify.py: the teacher's answer made to run, studied after its reasoning
            if not (NOTES / name / f"verified-{label}.jsonl").exists():
                raise FileNotFoundError(f"taught_verified: runs/study/{name}/verified-{label}.jsonl has not been made")
            answers = {v["id"]: v for v in rows(name, f"verified-{label}.jsonl")}
        for r in rows(name, f"taught-{label}.jsonl"):
            if not r["kept"]:  # study_teach.py: the student's own move as context, then the base model's turns from there
                continue
            if r.get("notebook"):  # (rows played with the notebook: study_teach.fit says which are studied, and how)
                book = book or notebook.Notebook.of(name)
                every_q = every_q or {q["id"]: q for q in rows(name, "questions.jsonl")}
                r = study_teach.fit(r, every_q[r["id"]], book, name)
                if r is None:
                    continue
            q, v = questions.get(r["id"]) or {}, answers.get(r["id"])
            for n, (msgs, tools, thinking_only) in enumerate(study_teach.examples(
                    r, v["answer"] if v and study_verify.kept(v, r, name) else None)):
                if tools is not None and not taught_moves:
                    continue
                if tools is None and taught_recall and r["id"] in asked:  # the answer turn: recall, then reason
                    read = [(a.get("path", "").removeprefix("./"), int(a.get("start_line") or 1), int(a.get("end_line") or 10**9))
                            for m in msgs for c in m.get("tool_calls") or () if c["function"]["name"] == "read_file"
                            for a in [json.loads(c["function"]["arguments"])]]
                    unread = [e for e in asked[r["id"]]["evidence"]
                              if not any(p == e["path"] and lo <= e["start"] and e["end"] <= hi for p, lo, hi in read)]
                    recalled = recited("", unread, known, taught_recall).lstrip("\n")
                    if recalled:
                        msgs = msgs[:-1] + [{**msgs[-1], "reasoning_content": recalled + "\n" + msgs[-1]["reasoning_content"]}]
                if tools is None and taught_points and r["id"] in asked:  # the answer turn: its check-list, then the reasoning
                    listed = fit_points(name, asked[r["id"]])
                    if len(listed) >= 3:
                        msgs = msgs[:-1] + [{**msgs[-1], "reasoning_content": CHECKLIST + "".join(f"\n- {p}" for p in listed)
                                             + "\n\n" + msgs[-1]["reasoning_content"]}]
                out.append(Example(f"{r['id']}:taught:{r['budget']}:{n}", "exam-taught", msgs,
                                   (q.get("evidence") or [{"path": ""}])[0]["path"], "", False, tools, thinking_only))
    asked_all = {q["id"]: q for q in rows(name, "questions.jsonl")} if voted else {}
    for r in rows(name, f"moves-{voted}.jsonl") if voted else ():
        q = asked_all.get(r["id"])
        if q is None or r["id"] in questions or not r["samples"]:
            continue  # a studied question's move is its evidence's (with `alternates`: and the student's next guesses)
        move = voted_move(name, r["samples"], r.get("said") or ())
        if move:
            out.append(Example(f"{r['id']}:voted", "exam-voted", episode.opening(name, q["question"], budget_of(r["id"]))
                               + [move], json.loads(move["tool_calls"][0]["function"]["arguments"])["path"], "", False, SCHEMAS))
    for r in study_best.chosen(rows(name, f"best-{best}.jsonl"), best_runs, best_final) if best else ():
        for msgs, tools in study_best.examples(r, best_final):  # study_best.py: the student's answer its own judging ranks first
            out.append(Example(f"{r['id']}:best:{r['budget']}", "exam-best", msgs, "", "", False, tools))
    for r in rows(name, f"steady-{steady}.jsonl") if steady else ():
        if r["kept"]:  # study_steady.py: the student's own answer at a low temperature
            for msgs, tools in study_steady.examples(r):
                out.append(Example(f"{r['id']}:steady:{r['budget']}", "exam-steady", msgs, "", "", False, tools))
    for r in rows(name, f"searched-{searches}.jsonl") if searches else ():
        if r["kept"]:  # study_search.py: the student's own first move as context, then its own moves that found the code
            for msgs, tools in study_search.examples(r):
                out.append(Example(f"{r['id']}:searched", "exam-searched", msgs, "", "", False, tools))
    # a program's output once recorded this machine's checkout path: never train on (or publish) such a record
    return [e for e in out if private not in json.dumps(e.messages)]
