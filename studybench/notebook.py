"""The notebook: the codebase indexed by what the model wrote about it while studying, behind one search tool.

A study product that touches no weights. In the paper's terms it changes A ("non-neural assets like databases")
and T (the tool set): every tracked text file is cut into windows of WINDOW lines, and a window is found by its own
text and by the model's study writing about lines that overlap it: the notes' facts, situations and questions
(runs/study/<codebase>/notes.jsonl) and the practice questions whose evidence it holds (questions.jsonl). So a
question put in a user's words finds code through the questions the model once asked itself about that code. BM25
over identifier-aware tokens; Inkling 2 Mini wrote every key, and no model runs at search time.

Off unless asked for (run.py --notebook): then the agent is offered `search_notebook` beside grep, glob and
read_file, a call to it counts against the tool budget like any other, and its result is held to the same size.
Called with no query it searches with the question being answered (the model's own queries are a few keywords,
and the keys are whole questions). Nothing is offered closed book. With `practice` (run.py --notebook
notes+questions+practice) the tool also gives, when asked, the points of the nearest practice questions: what the
model once wrote a full answer to them must establish. Measured before any model used it (experiments/notebook/retrieval_probe.py,
development questions as the query): one result shows 55% of the deciding spans with the practice questions as
keys, 10% from the code's own text.
"""
import array
import collections
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

from .config import CODEBASE_DIR, CODEBASES, MAX_OBSERVATION_CHARS, ROOT

WINDOW = 15  # lines in a window
K1, B = 1.2, 0.75  # BM25's usual constants, not tuned
LINE = 300  # a longer source line is cut in a result, as grep's are
FURTHER = 8  # passages named after the ones shown, for a read to follow
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOP = frozenset("the a an of to in is it and or for on that this with as be are was at by from not if but i my we "
                 "our you your do does what when which how can will would should have has had there their then so "
                 "its into about than also only one two each any all no yes me they them he she".split())

POINTS = "#points"  # the id of a practice question's points as a key, after the question's own
NAME = "search_notebook"
SCHEMA = {"type": "function", "function": {
    "name": NAME,
    "description": "Search the notebook you wrote while studying this repository: your notes and practice questions "
                   "about its code. Returns the source passages they point to, most relevant first, with path and "
                   "line numbers. Called with no query it searches with the question you are answering, as it is "
                   "written; that is the best first call.",
    "parameters": {"type": "object", "required": [], "properties": {
        "query": {"type": "string", "description": "Leave out to search with the question itself. To look for "
                  "something more specific, describe the behaviour or situation in a sentence or more of plain "
                  "words; exact names are not needed."},
        "page": {"type": "integer", "description": "Default 1; 2 gives the next passages for the same query."}}}}}
# with the practice exam's points in the notebook (Notebook.of(..., practice=True)), the tool also gives those
PRACTICE = {"type": "boolean", "description": "true: instead of source passages, return what your practice exam "
            "established about the nearest questions you once asked yourself: the points a full answer makes."}


def tokens(text: str) -> list[str]:
    """Lower-case words and identifiers, an identifier also by its snake and camel parts; a plural's s dropped."""
    out = []
    for word in WORD.findall(text):
        low = word.lower()
        if low in STOP or len(low) < 2:
            continue
        out.append(low)
        parts = [p.lower() for piece in word.split("_") for p in PART.findall(piece)]
        if len(parts) > 1:
            out.extend(p for p in parts if len(p) > 1 and p not in STOP)
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in out]


def windows(root: Path, size: int = WINDOW, hidden: tuple[str, ...] = ()) -> list[dict]:
    """Every tracked text file the tools can open (none under a `hidden` top-level path) cut into windows of
    `size` lines: {"path", "start", "lines"}."""
    files = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    out = []
    for f in filter(None, files.split("\0")):
        if f.split("/", 1)[0] in hidden:
            continue
        try:
            if (root / f).stat().st_size > 1_500_000:
                continue
            lines = (root / f).read_text(errors="strict").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        out.extend({"path": f, "start": s, "lines": lines[s - 1:s - 1 + size]} for s in range(1, len(lines) + 1, size))
    return out


def study_keys(folder: Path, kinds: tuple[str, ...] = ("notes", "questions")) -> list[dict]:
    """The model's study writing as keys: {"id", "text", "spans": [(path, first line, last line)]}."""
    out = []
    if "notes" in kinds:
        for n in map(json.loads, open(folder / "notes.jsonl")):
            for i, f in enumerate(n["facts"]):
                text = " ".join(filter(None, (f.get("symbol"), f["fact"], f.get("situation"), f.get("question"))))
                out.append({"id": f"note:{n['unit']}#{i}", "text": text, "spans": [(n["path"], f["start"], f["end"])]})
    if "questions" in kinds or "points" in kinds:
        for q in map(json.loads, open(folder / "questions.jsonl")):
            spans = [(e["path"], e["start"], e["end"]) for e in q["evidence"]]
            if "questions" in kinds:
                out.append({"id": q["id"], "text": q["question"], "spans": spans, "points": q["points"]})
            if "points" in kinds:  # what the model wrote a full answer must establish, in the code's own names
                out.append({"id": q["id"] + POINTS, "text": "\n".join(q["points"]), "spans": spans})
    return out


class Notebook:
    def __init__(self, chunks: list[dict], keys: list[dict], limit: int = MAX_OBSERVATION_CHARS,
                 practice: bool = False):
        self.chunks, self.limit = chunks, limit
        # the practice exam as a memory of its own: the questions with points, found by likeness of the question
        self.asked = [k for k in keys if k.get("points")] if practice else []
        self.likeness = (Notebook([{"path": k["id"], "start": 1, "lines": [k["text"]]} for k in self.asked], [])
                         if self.asked else None)
        by_path = collections.defaultdict(list)
        for i, c in enumerate(chunks):
            by_path[c["path"]].append(i)
        self.keyed = [[] for _ in chunks]  # window -> the keys that point into it
        self.windows_of = {}  # key id -> its windows
        for k in keys:
            hit = sorted({i for path, lo, hi in k["spans"] for i in by_path.get(path, ())
                          if chunks[i]["start"] <= hi and chunks[i]["start"] + len(chunks[i]["lines"]) - 1 >= lo})
            self.windows_of[k["id"]] = hit
            for i in hit:
                self.keyed[i].append(k)
        self.key_tokens = {k["id"]: tokens(k["text"]) for k in keys}
        docs = [self._tokens(i) for i in range(len(chunks))]
        self.lengths = [len(d) for d in docs]
        self.mean = statistics.fmean(self.lengths) if docs else 1.0
        # term -> (windows, counts), as packed arrays: a large repository has tens of millions of postings
        self.postings = collections.defaultdict(lambda: (array.array("I"), array.array("I")))
        for i, d in enumerate(docs):
            for t, c in collections.Counter(d).items():
                where, counts = self.postings[t]
                where.append(i)
                counts.append(c)
        self.postings = dict(self.postings)

    @classmethod
    def of(cls, name: str, kinds: tuple[str, ...] = ("notes", "questions"), practice: bool = False) -> "Notebook":
        unknown = set(kinds) - {"notes", "questions", "points"}
        if unknown or (practice and "questions" not in kinds):
            raise ValueError(f"notebook keys {sorted(unknown)} are not known" if unknown else
                             "the practice exam's points come with the questions as keys")
        return cls(windows(CODEBASE_DIR / name, hidden=CODEBASES[name].hidden),
                   study_keys(ROOT / "runs" / "study" / name, kinds) if kinds else [], practice=practice)

    @property
    def schema(self) -> dict:
        if not self.asked:
            return SCHEMA
        function = SCHEMA["function"]
        return {"type": "function", "function": {**function, "parameters": {**function["parameters"], "properties": {
            **function["parameters"]["properties"], "practice": PRACTICE}}}}

    def recall(self, query: str, page: int = 1, without: tuple[str, ...] = ()) -> str:
        """The points of the practice questions nearest to the query, each under where its code is and how the
        question began; as many questions as fit a result."""
        gone, out, room, skip = frozenset(without), [], self.limit - 300, max(1, int(page or 1)) - 1
        for i in self.likeness.rank(query):
            k = self.asked[i]
            if k["id"] in gone:
                continue
            where = "; ".join(f"{p} (lines {lo}-{hi})" for p, lo, hi in k["spans"][:4])
            block = f"{where}\nYou asked: {k['text'][:240].rstrip()}...\n" + "\n".join(f"- {p}" for p in k["points"])
            if len(block) + 2 > room and out:
                if not skip:
                    break
                skip, out, room = skip - 1, [], self.limit - 300
            room -= len(block) + 2
            out.append(block)
        if skip or not out:
            return "Nothing in the practice exam matches." if page == 1 else "Nothing further."
        return "From your practice exam, nearest questions first:\n\n" + "\n\n".join(out)

    def _tokens(self, i: int, without: frozenset = frozenset()) -> list[str]:
        c = self.chunks[i]
        out = tokens(c["path"] + "\n" + "\n".join(c["lines"]))
        for k in self.keyed[i]:
            if k["id"] not in without:
                out = out + self.key_tokens[k["id"]]
        return out

    def frequency(self, term: str) -> int:
        """In how many windows the term occurs."""
        return len(self.postings[term][0]) if term in self.postings else 0

    def _weight(self, term: str) -> float:
        n = self.frequency(term)
        return math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5))

    def _score(self, count: int, length: int) -> float:
        return count * (K1 + 1) / (count + K1 * (1 - B + B * length / self.mean))

    def rank(self, query: str, without: tuple[str, ...] = ()) -> list[int]:
        """Windows by BM25 score, best first. `without`: key ids left out (a practice question asked back to the
        notebook must not find itself: study_teach passes the question's own id)."""
        asked = collections.Counter(tokens(query))
        scores = collections.defaultdict(float)
        for t in asked:
            w = self._weight(t)
            for i, c in zip(*self.postings.get(t, ((), ()))):
                scores[i] += w * self._score(c, self.lengths[i])
        gone = frozenset(without) | {k + POINTS for k in without}
        for i in {i for k in gone for i in self.windows_of.get(k, ())}:
            doc = self._tokens(i, gone)
            counts = collections.Counter(doc)
            scores[i] = sum(self._weight(t) * self._score(counts[t], len(doc)) for t in asked if counts[t])
        return sorted((i for i in scores if scores[i] > 0), key=lambda i: (-scores[i], i))

    def _cost(self, i: int) -> int:
        c = self.chunks[i]
        return sum(min(len(l), LINE) + 8 for l in c["lines"]) + len(c["path"]) + 40

    def pages(self, order: list[int], upto: int) -> list[list[int]]:
        """The ranking cut into results that each fit the size limit (a margin kept for the closing line)."""
        out, room = [[]], self.limit - 900
        for i in order:
            if self._cost(i) > room and out[-1]:  # (a result holds at least one window)
                if len(out) == upto + 1:
                    break
                out.append([])
                room = self.limit - 900
            room -= self._cost(i)
            out[-1].append(i)
        return out

    def _merged(self, hits: list[int]) -> list[tuple[str, int, int]]:
        """Windows as (path, first line, last line), neighbours in a file joined, in the order of their best hit."""
        spans = []
        for i in hits:
            c = self.chunks[i]
            spans.append([c["path"], c["start"], c["start"] + len(c["lines"]) - 1, len(spans)])
        spans.sort(key=lambda s: (s[0], s[1]))
        out = []
        for s in spans:
            if out and out[-1][0] == s[0] and out[-1][2] + 1 == s[1]:
                out[-1][2], out[-1][3] = s[2], min(out[-1][3], s[3])
            else:
                out.append(list(s))
        return [(p, lo, hi) for p, lo, hi, _ in sorted(out, key=lambda s: s[3])]

    def search(self, query: str = "", page: int = 1, without: tuple[str, ...] = (), question: str = "",
               practice: bool = False) -> str:
        """One result. `question`: the question being answered, the query when none is given. `practice`: the
        practice exam's points about the nearest questions, in place of source passages."""
        if practice and self.asked:
            return self.recall(query or question, page, without)
        page = max(1, int(page or 1))
        results = self.pages(self.rank(query or question, without), page)
        if len(results) < page or not results[page - 1]:
            return "No passages match." if page == 1 else "No further passages."
        by_start = {(c["path"], c["start"]): c for c in self.chunks}
        sizes = collections.Counter()
        for c in self.chunks:
            sizes[c["path"]] = max(sizes[c["path"]], c["start"] + len(c["lines"]) - 1)
        blocks = []
        for path, lo, hi in self._merged(results[page - 1]):
            rows = []
            for start in range(lo, hi + 1, WINDOW):
                c = by_start[path, start]
                rows.extend(f"{start + n:5d}  {line[:LINE]}" for n, line in enumerate(c["lines"]))
            blocks.append("\n".join([f"{path} (lines {lo}-{hi} of {sizes[path]})", *rows]))
        rest = self._merged(results[page][:FURTHER * 2])[:FURTHER] if len(results) > page else []
        more = ("\n\nNext for this query (page " + str(page + 1) + "): " +
                ", ".join(f"{p} (lines {lo}-{hi})" for p, lo, hi in rest)) if rest else ""
        return "\n\n".join(blocks) + more
