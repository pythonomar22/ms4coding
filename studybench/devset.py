"""Write an exam-shaped development set for a codebase: evaluation material, never study material.

usage: python -m studybench.devset <codebase...> [--areas 10] [--per-area 7] [--writer gpt-6.1-terra] [--effort high]
           [--set b]
-> devsets/<set>/<codebase>.jsonl, in the shape of testsets/<codebase>.jsonl; working files in runs/devset/<set>/<codebase>/

Set c (2026-11-30) is this writer unchanged with GPT-6.2 Astra at max effort (`--writer gpt-6.2-astra --effort max
--set c`), the user's choice for new development questions; Terra still judges the checks. Every shell command the
writer runs is kept in calls.jsonl, so it can be checked that nothing outside its copy of the code was opened.

(Set a, devsets/a/, is the first version of this writer, commit edabe1f: the paper's prompt as it stands, where a
question may say what the program should show. Its baseline scores match the exams' cell by cell, so it is the set
that predicts the exams; this stricter set b checks that a gain is knowledge of the code. See config.EXAMS.)

The exams are the test set and are run only on frozen recipes; recipes are chosen on this set. It follows the
paper's construction (Appendix A) with one writer, GPT-6.1 Terra through `codex exec`:
  areas   the writer explores the repository and proposes behavioural areas (the paper's labels);
  write   per area, questions with a gold program and evidence references, after its own critic pass;
  run     each gold program must run offline in the practice sandbox and break none of its rules (one repair round);
  rubric  per question, atomic claims weighted to 100 and cited to line spans (the paper's rubric builder);
  check   the judge must give the gold answer at least GOLD_MIN on its own rubric, another question's gold answer
          at most OTHER_MAX, and an answer written from the question alone (no repository) at most BLIND_MAX: a
          question that states its own answer measures reading the question, not knowing the code. Of two
          questions whose rubrics cite mostly the same lines, the later is dropped.
A rubric is used only if every claim is about the codebase's behaviour (none about the program's form), its spans
lie in at least two files, and no one file carries more than ONE_FILE_MAX of the weight.
The writer works in a copy of the pinned checkout outside this project: it sees the code the test taker sees and
nothing else (no exam, no run, no study artifact). Nothing here is ever shown to the studied model, and practice
programs cannot read devsets/ (practice/sandbox.sb). Every stage is resumable: rerun to continue.
"""
import argparse
import asyncio
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .config import CODEBASE_DIR, CODEBASES, DEVSET_DIR, JUDGE, RUNS_DIR
from .grade import grade
from .judges import JudgeError, codex, make_judge
from .practice import contracts, rules
from .practice.corpus import CORPORA

SET = "b"            # this writer's set by default (config.EXAMS)
WRITER = "gpt-6.1-terra"
EFFORT = "high"
QUESTION_CHARS = (600, 1800)
GOLD_MIN, OTHER_MAX, BLIND_MAX = 85, 25, 40
ONE_FILE_MAX = 95    # most rubric weight one source file may carry (the exams' evidence is in 2 to 4 files)
OVERLAP = 0.6        # share of cited lines two questions may have in common
FORM = re.compile(r"^(The|A|An) (offline |gold |reference )?(program|script|harness|demonstration|reproduction)\b|"
                  r"\b(prints?|printed|stand-ins?|offline|self-contained|runnable)\b", re.I)  # about the answer's form
ROUNDS = 4           # writer calls per area at most
WINDOW = 60          # lines of context around a cited span when a file is too long to show whole
WHOLE_FILE = 500     # files up to this many lines are shown whole to the rubric builder

AREAS = """You are planning a private expert question set about {title} inside its repository (your working \
directory, read-only).

Explore the code under {roots} (README files and documentation are orientation only). Propose exactly {n} \
behavioural areas for questions. Each is a subsystem or cross-cutting behaviour that real users, operators or \
integrators of {title} run into, with non-obvious rules in the code: precedence, fallbacks, the difference between \
states, limits, ordering, lifecycle, error handling. The areas must be distinct, lie in different parts of the code, \
and together cover the parts of the codebase that matter most to the people who use it.

For each area give a snake_case label, a 2-3 sentence description in a user's terms, and 3-8 source files where it \
lives. Return JSON matching the schema and nothing else."""

WRITE = """You are writing benchmark-grade expert questions about {title} inside its repository (your working \
directory, read-only).

## Mission
- Area: `{label}`. {description}
- Starting points: {files}
- Produce exactly {n} questions for this area, each with a gold reference program and code evidence. Fewer than \
{n} is a failure: look further into the area's code for other behaviour rather than stopping short.
- The benchmark tests an answering agent that has this repository and only grep, glob and read_file, with very few \
tool calls. Locating the right code is half the challenge; knowing exactly how it behaves is the other half.

## What a question is
- Written by a thoughtful senior user, operator or integrator of {title}: 2-4 short paragraphs, {lo}-{hi} characters. \
First the concrete setup and goal; then what they observed, expected or are unsure about (a plausible wrong mental \
model is welcome); then a request for a small, self-contained program, runnable offline, that reproduces the \
scenario and reports what really happens.
- The question never gives its own answer away. It describes the scenario and what to look at; it does not state an \
outcome the code produces: no result, value, order, status or error text, no "show that X happens". A belief the user \
states must be genuinely open: across your questions, make about half of such beliefs right and half wrong.
- Hard. A correct answer needs behaviour from two or three different source files (a value produced in one place and \
consumed, validated, defaulted or overridden in another) and details nobody can guess: precedence rules, unset versus \
empty, ordering, limits, fallbacks, which error is raised and when, what is copied versus shared, what is cached.
- One well-defined answer after a careful reading of the code. Never answerable by one grep, never a "does it have X" \
question, never about documentation wording.

## Naming discipline (critical: the locator is the challenge)
If the question names the class, method, file or internal helper that is the answer, it gives away the page number.
- OK to name: {title} itself and user-facing concepts at the granularity a user would type (product features, public \
settings or commands a user really writes).
- Not OK: file paths, internal class, function, method, helper or test names, private flags, dotted names. Describe \
the behaviour or symptom instead. Do not refer to "the X example, tutorial, demo or guide": describe the scenario.
- Rule of thumb: if a reader can grep a token from the question and land within a few files of the answer, the token \
belongs in the gold program and the evidence, not in the question.
A good question is specific enough that a careful reader converges on one answer, and general enough in wording that \
no symbol name gives it away. Tighten a generic question with behavioural constraints, not names.

## Gold reference program
- One complete {language} program. It runs offline from {where}. To use the code: {import_hint}.
- It exercises the repository's real code: no re-implementation of the behaviour and no replacing of the repository's \
own modules or methods. A stand-in for an external service (a network API, a database, a model provider) is fine.
- It needs no network, no secrets and no package the repository does not already depend on. It asserts every \
behaviour the question asks about, prints one short line per verified behaviour, and exits 0.
- Brief comments say why each asserted behaviour holds. Nothing but the program: no prose around it, no code fence.
- You cannot run code here. Read what you call (signatures, required arguments, sync or async, module paths) so the \
program runs exactly as written.

## Evidence
3-8 references into the code roots ({roots}): path, start_line, end_line and a note. Spans of at most 40 lines with \
exact line numbers (check them, e.g. with `nl -ba`), from at least two files and preferably three. Cite source files; \
cite a test only when it is the one place a behaviour is pinned down.

## Before you return
Be your own critic: replace any question that is too easy, generic, ambiguous, gives away the locator or its own \
answer, rests on the same functions as another of your questions, or whose gold program asserts something you did \
not verify in the code.
Return JSON matching the schema and nothing else."""

REPAIR = """A gold reference program for a private {title} expert question does not pass its offline check. You are \
inside the repository (your working directory, read-only); you cannot run code.

## Question
{question}

## Program
{program}

## What went wrong
{problem}

Read the code the program uses and return a corrected program. Same rules: one complete {language} program run \
offline from {where}; {import_hint}; the repository's real code, never re-implemented or replaced (stand-ins only \
for external services); no network, secrets or extra packages; it asserts every behaviour the question asks about, \
prints one short line per verified behaviour and exits 0. If the code really behaves differently from what the \
program asserted, assert what the code does. Return JSON matching the schema and nothing else: the program only, no \
code fence."""

RUBRIC = """You are building a private grading rubric for one {title} expert QA benchmark question.
Your output is confidential and will only be used by the evaluator.

## Goal
- Turn the gold answer into 4-8 atomic grading claims.
- Claims should be small enough to score independently.
- Together, the claims should capture what a strong code-grounded answer must say or demonstrate.

## Rules
- Use only the provided question, gold answer, evidence references, and evidence file contents.
- Make every claim judgeable from code alone. Each claim is one behaviour of {title} in this situation, with the \
rule, check, default or ordering in the code that produces it. An answer earns it by explaining it or by a program \
that really exercises the code and checks it, so phrase it as "Explains or demonstrates that ...", "Identifies ...", \
"Verifies that ..." or as the plain behaviour.
- No claim about the form of the answer's program: what it prints, its stand-ins, that it runs offline, how it is \
organised.
- No claim that only repeats what the question itself states as fact. A claim may confirm or correct a belief the \
question raises, and then it gives the mechanism.
- Use `core` for essential mechanisms or facts that define correctness.
- Use `supporting` for narrower detail, nuance, edge cases, or examples.
- Claims should be minimally overlapping.
- The claim weights are whole numbers that sum to exactly 100.
- `core` claims should carry most of the total weight.
- Every claim must cite 1-3 evidence spans.
- Every evidence span must come from the provided files only.
- Use exact line numbers from the numbered file dumps.
- Keep spans focused. Prefer 1-40 lines when possible.
- Reuse spans across claims when that is the cleanest grounding.
- Do not include any benchmarking commentary or grading instructions in the claim text.

## Inputs
- Label: `{label}`
- Question:
{question}

- Gold answer:
{gold_answer}

## Evidence references
{references}

## Evidence files
{files}

Everything you need is above; do not run commands or open files. Return JSON matching the schema exactly."""


def schema(name: str, item: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": [name],
            "properties": {name: {"type": "array", "items": obj(item)}}}


def obj(props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


STR, INT = {"type": "string"}, {"type": "integer"}
SPAN = obj({"path": STR, "start_line": INT, "end_line": INT})
AREAS_SCHEMA = schema("areas", {"label": STR, "description": STR, "files": {"type": "array", "items": STR}})
WRITE_SCHEMA = schema("items", {"question": STR, "gold_answer": STR, "evidence": {"type": "array", "items": obj(
    {"path": STR, "start_line": INT, "end_line": INT, "note": STR})}})
REPAIR_SCHEMA = obj({"gold_answer": STR})
BLIND = """Answer this question from a user of {title}. You cannot see its repository and have no tools: answer as \
well as anyone could from the question alone, completely and precisely, with the program it asks for.

{question}

Return JSON matching the schema and nothing else."""
BLIND_SCHEMA = obj({"answer": STR})
RUBRIC_SCHEMA = schema("claims", {"claim_type": {"type": "string", "enum": ["core", "supporting"]}, "weight": INT,
                                  "statement": STR, "spans": {"type": "array", "items": SPAN}})


class Writer:
    """One codebase's development set, stage by stage. Rows are appended as they finish, so a rerun resumes."""

    def __init__(self, name: str, a):
        self.name, self.a, self.cb, self.corpus = name, a, CODEBASES[name], CORPORA[name]
        self.dir = RUNS_DIR / "devset" / a.set / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.slots = asyncio.Semaphore(a.concurrency)
        self.common = dict(title=self.cb.title, roots=", ".join(f"`{r}/`" for r in self.corpus.roots),
                           language=self.corpus.language, where=self.corpus.where, import_hint=self.corpus.import_hint)

    # --- plumbing ---------------------------------------------------------------------------------------------
    def rows(self, file: str) -> list[dict]:
        path = self.dir / file
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def append(self, file: str, row: dict):
        with open(self.dir / file, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def workspace(self) -> Path:
        """The pinned checkout's tracked files, minus what the test taker cannot see, outside this project."""
        ws = Path(tempfile.gettempdir()) / f"studybench-devset-{self.name}-{self.cb.commit[:10]}"
        if not (ws / ".complete").exists():
            shutil.rmtree(ws, ignore_errors=True)
            ws.mkdir(parents=True)
            archive = subprocess.run(["git", "-C", str(CODEBASE_DIR / self.name), "archive", "HEAD"],
                                     capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", str(ws)], input=archive, check=True)
            for hidden in self.cb.hidden:
                shutil.rmtree(ws / hidden, ignore_errors=True)
            (ws / ".complete").touch()
        return ws

    async def ask(self, stage: str, prompt: str, spec: dict, in_repo: bool = True) -> dict | None:
        async with self.slots:
            try:
                text, usage = await codex(prompt, spec, self.a.writer, cwd=self.workspace() if in_repo else None,
                                          effort=self.a.effort, timeout=self.a.timeout)
            except JudgeError as e:
                print(f"[{self.name}] {stage}: {e}", flush=True)
                return None
        self.append("calls.jsonl", {"stage": stage, **usage})
        return json.loads(text)

    def lines(self, path: str) -> list[str] | None:
        """A cited file's lines, or None unless it is a tracked source file under the code roots."""
        if path.split("/")[0] not in self.corpus.roots or ".." in path.split("/"):
            return None
        file = CODEBASE_DIR / self.name / path
        return file.read_text(errors="replace").splitlines() if file.is_file() else None

    def valid(self, span: dict) -> bool:
        lines = self.lines(span["path"])
        return lines is not None and 1 <= span["start_line"] <= span["end_line"] <= len(lines)

    # --- stages -----------------------------------------------------------------------------------------------
    async def areas(self) -> list[dict]:
        path = self.dir / "areas.json"
        if not path.exists():
            out = await self.ask("areas", AREAS.format(n=self.a.areas, **self.common), AREAS_SCHEMA)
            if out is None:
                raise RuntimeError(f"no areas for {self.name}")
            path.write_text(json.dumps(out["areas"], indent=1))
        return json.loads(path.read_text())

    async def write(self, areas: list[dict]):
        """Up to ROUNDS calls per area, each asking for the questions still missing and showing those it has."""
        for _ in range(ROUNDS):
            have = {}
            for r in self.rows("written.jsonl"):
                have.setdefault(r["label"], []).extend(r["items"])

            async def one(area: dict, items: list[dict]):
                more = ("\n\nYou already wrote these for this area; write different ones, about other behaviour:\n"
                        + "\n".join(f"- {it['question'][:300]}" for it in items)) if items else ""
                out = await self.ask("write", WRITE.format(
                    label=area["label"], description=area["description"], files=", ".join(area["files"]),
                    n=self.a.per_area - len(items), lo=QUESTION_CHARS[0], hi=QUESTION_CHARS[1], **self.common) + more,
                    WRITE_SCHEMA)
                if out is not None:
                    self.append("written.jsonl", {"label": area["label"], "items": out["items"]})
                    print(f"[{self.name}] wrote {len(out['items'])} questions for {area['label']}", flush=True)
            todo = [(a, have.get(a["label"], [])) for a in areas if len(have.get(a["label"], [])) < self.a.per_area]
            if not todo:
                break
            await asyncio.gather(*(one(a, items) for a, items in todo))

    def problems(self, item: dict) -> list[str]:
        """Why a written item cannot be used, before anything is run."""
        found, q = [], item["question"]
        if not QUESTION_CHARS[0] * 0.8 <= len(q) <= QUESTION_CHARS[1] * 1.2:
            found.append(f"question of {len(q)} characters")
        spans = [s for s in item["evidence"] if self.valid(s)]
        if len(spans) < 2 or len({s["path"] for s in spans}) < 2:
            found.append("fewer than two valid evidence spans in two files")
        named = [s["path"] for s in spans if s["path"] in q or  # a file name that is not an ordinary word
                 (re.search(r"[_\-.]|[a-z][A-Z]", stem := Path(s["path"]).stem) and re.search(rf"\b{re.escape(stem)}\b", q))]
        if named:
            found.append(f"the question names an evidence file: {named[0]}")
        return found

    async def run(self):
        """Each written item's gold program must run clean offline; a failing one gets one repair."""
        done = {r["key"] for r in self.rows("ran.jsonl")}

        async def offline(program: str) -> str:
            static = rules.problems(self.name, program)  # never reads or replaces the repository's own code
            if not re.search(self.corpus.imports, program, re.M):
                static.append(f"the program must import the repository's real code: {self.corpus.import_hint}")
            if static:
                return "; ".join(static)
            code, text = await contracts.run_checked(self.name, program)
            return "" if code == 0 else f"exit {code}:\n{text}"

        async def one(label: str, item: dict):
            key = hashlib.sha256(item["question"].encode()).hexdigest()[:12]
            if key in done:
                return
            row = {"key": key, "label": label, **item, "problems": self.problems(item), "repaired": False}
            program = strip_fence(item["gold_answer"])
            if not row["problems"]:
                problem = await offline(program)
                if problem:
                    fixed = await self.ask("repair", REPAIR.format(question=item["question"], program=program,
                                                                   problem=problem[-3000:], **self.common), REPAIR_SCHEMA)
                    if fixed is not None:
                        program, row["repaired"] = strip_fence(fixed["gold_answer"]), True
                        problem = await offline(program)
                if problem:
                    row["problems"].append("gold program: " + problem[-600:])
            row["gold_answer"] = program
            self.append("ran.jsonl", row)
            print(f"[{self.name}] {key} {'ok' if not row['problems'] else 'DROPPED: ' + row['problems'][0][:90]}"
                  f"{' (repaired)' if row['repaired'] else ''}", flush=True)
        await asyncio.gather(*(one(r["label"], it) for r in self.rows("written.jsonl") for it in r["items"]))

    def dump(self, path: str, spans: list[dict]) -> str:
        """A numbered listing of a cited file: whole when short, otherwise the cited spans with context."""
        lines = self.lines(path)
        if len(lines) <= WHOLE_FILE:
            keep = range(1, len(lines) + 1)
        else:
            keep = sorted({i for s in spans for i in range(max(1, s["start_line"] - WINDOW),
                                                           min(len(lines), s["end_line"] + WINDOW) + 1)})
        out, last = [f"### {path} ({len(lines)} lines)"], 0
        for i in keep:
            if i != last + 1:
                out.append("    ...")
            out.append(f"{i:04d}: {lines[i - 1]}")
            last = i
        return "\n".join(out)

    async def rubric(self):
        done = {r["key"] for r in self.rows("rubric.jsonl")}

        async def one(row: dict):
            spans = [s for s in row["evidence"] if self.valid(s)]
            files = {p: [s for s in spans if s["path"] == p] for p in dict.fromkeys(s["path"] for s in spans)}
            fence = f"```{self.corpus.language.lower()}\n{row['gold_answer']}\n```"
            out = await self.ask("rubric", RUBRIC.format(
                title=self.cb.title, label=row["label"], question=row["question"], gold_answer=fence,
                references=json.dumps(spans, indent=1), files="\n\n".join(self.dump(p, s) for p, s in files.items())),
                RUBRIC_SCHEMA, in_repo=False)
            if out is not None:
                self.append("rubric.jsonl", {"key": row["key"], "claims": out["claims"]})
        await asyncio.gather(*(one(r) for r in self.rows("ran.jsonl") if not r["problems"] and r["key"] not in done))

    def records(self) -> list[dict]:
        """Exam-shaped records of every item with a usable rubric (weights sum to 100, every span exists)."""
        claims = {r["key"]: r["claims"] for r in self.rows("rubric.jsonl")}
        out = []
        for row in self.rows("ran.jsonl"):
            cs = claims.get(row["key"])
            if row["problems"] or not cs or not 2 <= len(cs) <= 8 or sum(c["weight"] for c in cs) != 100 \
                    or not all(1 <= len(c["spans"]) and all(self.valid(s) for s in c["spans"]) for c in cs):
                continue
            by_file = {}  # the weight each file carries (a claim's weight split over its spans)
            for c in cs:
                for s in c["spans"]:
                    by_file[s["path"]] = by_file.get(s["path"], 0) + c["weight"] / len(c["spans"])
            if any(FORM.search(c["statement"]) for c in cs) or len(by_file) < 2 or max(by_file.values()) > ONE_FILE_MAX:
                continue
            ids, evidence = {}, []
            for c in cs:
                for s in c["spans"]:
                    k = (s["path"], s["start_line"], s["end_line"])
                    if k not in ids:
                        ids[k] = f"s{len(ids) + 1}"
                        lines = self.lines(s["path"])
                        evidence.append({"span_id": ids[k], "path": s["path"], "start_line": s["start_line"],
                                         "end_line": s["end_line"], "excerpt": "\n".join(
                                             f"{i:04d}: {lines[i - 1]}" for i in range(s["start_line"], s["end_line"] + 1))})
            out.append({"id": f"{self.name}_dev_{row['key']}", "topic": row["label"], "question": row["question"],
                        "gold_answer": f"```{self.corpus.language.lower()}\n{row['gold_answer']}\n```",
                        "rubric": [{"claim_id": f"c{i}", "claim_type": c["claim_type"], "weight": c["weight"],
                                    "statement": c["statement"],
                                    "span_ids": [ids[s["path"], s["start_line"], s["end_line"]] for s in c["spans"]]}
                                   for i, c in enumerate(cs, 1)],
                        "evidence": evidence})
        return out

    async def check(self, records: list[dict]) -> list[dict]:
        """Keep the questions whose rubric separates their own gold answer from another question's and from an
        answer written without the repository, and that do not repeat an earlier question's evidence."""
        done = {r["id"]: r for r in self.rows("checked.jsonl")}
        judge = make_judge(self.a.judge, self.a.concurrency)

        async def one(i: int, q: dict):
            if q["id"] in done:
                return
            blind = await self.ask("blind", BLIND.format(title=self.cb.title, question=q["question"]), BLIND_SCHEMA,
                                   in_repo=False)
            if blind is None:
                return
            other = records[(i + 1) % len(records)]
            own, wrong, guess = await asyncio.gather(*(grade(judge, self.cb, q, answer) for answer in (
                q["gold_answer"], other["gold_answer"], blind["answer"])))
            done[q["id"]] = {"id": q["id"], "gold": own["score"], "other": wrong["score"], "blind": guess["score"]}
            self.append("checked.jsonl", done[q["id"]])
        await asyncio.gather(*(one(i, q) for i, q in enumerate(records)))
        kept, cited = [], []
        for q in records:
            c = done.get(q["id"])
            if not c or c["gold"] < GOLD_MIN or c["other"] > OTHER_MAX or c["blind"] > BLIND_MAX:
                continue
            lines = {(e["path"], i) for e in q["evidence"] for i in range(e["start_line"], e["end_line"] + 1)}
            if any(len(lines & seen) > OVERLAP * min(len(lines), len(seen)) for seen in cited):
                continue
            kept.append(q)
            cited.append(lines)
        return kept

    async def all(self):
        await self.write(await self.areas())
        await self.run()
        await self.rubric()
        records = self.records()
        kept = await self.check(records)
        (DEVSET_DIR / self.a.set).mkdir(parents=True, exist_ok=True)
        (DEVSET_DIR / self.a.set / f"{self.name}.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in kept))
        ran = self.rows("ran.jsonl")
        checks = {r["id"]: r for r in self.rows("checked.jsonl")}
        blind = [checks[q["id"]]["blind"] for q in kept]
        print(f"[{self.name}] written {len(ran)}, gold program runs {sum(not r['problems'] for r in ran)} "
              f"({sum(r['repaired'] and not r['problems'] for r in ran)} after repair), usable rubric {len(records)}, "
              f"kept by the checks {len(kept)} (their answers from the question alone score "
              f"{sum(blind) / max(1, len(blind)):.1f}) -> devsets/{self.a.set}/{self.name}.jsonl", flush=True)


def strip_fence(text: str) -> str:
    m = re.fullmatch(r"\s*```[\w+-]*\n(.*?)\n?```\s*", text, re.S)
    return (m.group(1) if m else text).strip() + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebases", nargs="+", choices=list(CODEBASES))
    p.add_argument("--areas", type=int, default=10)
    p.add_argument("--per-area", type=int, default=7)
    p.add_argument("--writer", default=WRITER, help="the Codex model that writes the questions")
    p.add_argument("--effort", default=EFFORT, help="the writer's reasoning effort (codex: ... high, xhigh, max)")
    p.add_argument("--set", default=SET, help="the development set written (devsets/<set>/)")
    p.add_argument("--judge", default=JUDGE)
    p.add_argument("--concurrency", type=int, default=16, help="codex processes at once")
    p.add_argument("--timeout", type=float, default=3600, help="seconds per writer call")
    a = p.parse_args()

    async def main():
        await asyncio.gather(*(Writer(name, a).all() for name in a.codebases))
    asyncio.run(main())
