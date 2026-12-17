"""The agent's three read-only tools over one codebase: grep, glob and read_file (and, for a repository that comes
with a notebook, search_notebook: notebook.py).

Harness version 2 (config.HARNESS): a long result ends at a whole line and says what was left out and where, instead
of a blind cut at the character limit that could hide whole directories; glob also lists directories, so the root can
be listed; grep's `glob` filter takes a path pattern as well as a file name; read_file's header names the lines
actually shown. Version 1 runs (before 2026-11-28) do not compare with version 2 runs at a tool budget.
"""
import asyncio
import copy
import json
from collections import Counter
from fnmatch import fnmatch
from functools import cached_property
from pathlib import Path, PurePosixPath
import subprocess

from . import notebook
from .config import MAX_OBSERVATION_CHARS, MAX_READ_LINES


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


SCHEMAS = [
    _function("grep", "Search file contents with an extended regular expression. "
              "Returns matching lines as path:line:text.",
              {"pattern": {"type": "string", "description": "Extended regular expression."},
               "path": {"type": "string", "description": "File or directory to search, relative to "
                        "the repository root. Defaults to the whole repository."},
               "glob": {"type": "string", "description": "Only search files whose name matches, e.g. *.py"},
               "ignore_case": {"type": "boolean"}},
              ["pattern"]),
    _function("glob", "List repository files whose path matches a glob pattern, "
              "e.g. **/*.py or src/**/*.test.ts.",
              {"pattern": {"type": "string"}}, ["pattern"]),
    _function("read_file", f"Read a file with line numbers, at most {MAX_READ_LINES} lines per call.",
              {"path": {"type": "string", "description": "Relative to the repository root."},
               "start_line": {"type": "integer", "description": "1-based first line, default 1."},
               "end_line": {"type": "integer", "description": "Last line to read (inclusive)."}},
              ["path"]),
]

_subprocesses = asyncio.Semaphore(32)  # bound concurrent git-grep processes


def clip(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} characters; narrow the request]"


def fitting(rows: list[str], limit: int = MAX_OBSERVATION_CHARS - 400) -> int:
    """How many whole rows fit in the observation (at least one), leaving room for a header and a closing note."""
    size = 0
    for n, row in enumerate(rows):
        size += len(row) + 1
        if size > limit and n:
            return n
    return len(rows)


def listing(header: str, rows: list[str]) -> str:
    """Rows of `path...` text under a header; when they do not all fit, the note says how many were left out under
    each top-level directory, so nothing disappears silently."""
    n = fitting(rows)
    if n == len(rows):
        return "\n".join([header, *rows])
    rest = Counter(r.split(":", 1)[0].split("/", 1)[0] + ("/" if "/" in r.split(":", 1)[0] else "") for r in rows[n:])
    where = ", ".join(f"{d} {c}" for d, c in rest.most_common(15)) + (", ..." if len(rest) > 15 else "")
    return "\n".join([header, *rows[:n], f"... [{len(rows) - n} more not shown: {where}; narrow the request]"])


class Repo:
    """A git checkout seen through the tools: tracked files only, minus `hidden` top-level paths."""

    def __init__(self, root: Path, hidden: tuple[str, ...] = (), notebook=None):
        self.root, self.hidden, self.notebook = root.resolve(), hidden, notebook
        self.question, self.without = "", ()
        self.offered = True  # False: the notebook answers a scripted search only and is not among the tools offered

    def asking(self, question: str, without: tuple[str, ...] = ()) -> "Repo":
        """This repository while one question is being answered: search_notebook's default query is the question
        (`without`: notebook keys left out, for a practice question asked back to the notebook)."""
        if self.notebook is None:
            return self
        view = copy.copy(self)
        view.question, view.without = question, without
        return view

    @property
    def schemas(self) -> list[dict]:
        """The tools offered: the three, and search_notebook when the repository comes with a notebook."""
        return SCHEMAS if self.notebook is None or not self.offered else [*SCHEMAS, self.notebook.schema]

    def _visible(self, rel: str) -> bool:
        return rel.split("/", 1)[0] not in self.hidden

    @cached_property
    def files(self) -> list[str]:
        out = subprocess.run(["git", "-C", str(self.root), "ls-files", "-z"],
                             capture_output=True, text=True, check=True).stdout
        return [f for f in out.split("\0") if f and self._visible(f)]

    @cached_property
    def _tracked(self) -> frozenset[str]:
        return frozenset(self.files)

    @cached_property
    def directories(self) -> list[str]:
        return sorted({str(d) for f in self.files for d in PurePosixPath(f).parents if str(d) != "."})

    async def call(self, name: str, arguments: str) -> str:
        """Run one tool call; any failure is returned to the model as text."""
        try:
            if name == notebook.NAME and self.notebook is not None:
                asked = json.loads(arguments or "{}")
                return clip(self.notebook.search(asked.get("query") or "", asked.get("page") or 1, self.without,
                                                 self.question, bool(asked.get("practice"))))
            tool = {"grep": self.grep, "glob": self.glob, "read_file": self.read_file}[name]
            return clip(await tool(**json.loads(arguments or "{}")))
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"

    def _path(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError(f"{path} is outside the repository")
        if not p.exists() or not self._visible(str(p.relative_to(self.root))):
            raise FileNotFoundError(f"{path} does not exist")
        return p

    async def grep(self, pattern: str, path: str = ".", glob: str | None = None,
                   ignore_case: bool = False) -> str:
        target = str(self._path(path).relative_to(self.root)) or "."
        cmd = ["git", "-C", str(self.root), "grep", "-n", "-I", "-E", "--no-color",
               *(["-i"] if ignore_case else []), "-e", pattern, "--", target,
               *(f":(exclude){h}" for h in self.hidden)]
        async with _subprocesses:
            proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.PIPE)
            out, err = await proc.communicate()
        if proc.returncode > 1:
            return f"Error: {err.decode(errors='replace').strip()}"
        lines = out.decode(errors="replace").splitlines()
        if glob:  # a file name pattern (*.py), or a path pattern when it has a slash (server/**/*.ts)
            name = glob.removeprefix("./")
            keep = ((lambda f: PurePosixPath(f).full_match(name)) if "/" in name
                    else (lambda f: fnmatch(PurePosixPath(f).name, name)))
            lines = [l for l in lines if keep(l.split(":", 1)[0])]
        if not lines:
            return "No matches."
        return listing(f"{len(lines)} matching lines", [l[:300] for l in lines])

    async def glob(self, pattern: str) -> str:
        pattern = pattern.removeprefix("./").rstrip("/") or "*"
        files = [f for f in self.files if PurePosixPath(f).full_match(pattern)]
        dirs = [d + "/" for d in self.directories if PurePosixPath(d).full_match(pattern)]
        if not files and not dirs:
            return "No files match."
        header = f"{len(files)} files" + (f", {len(dirs)} directories" if dirs else "")
        return listing(header, dirs + files)

    async def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        target = self._path(path)
        if target.relative_to(self.root).as_posix() not in self._tracked:
            raise FileNotFoundError(f"{path} is outside the tracked corpus")
        lines = target.read_text(errors="replace").splitlines()
        start = max(1, int(start_line))
        last = start + MAX_READ_LINES - 1
        end = min(len(lines), last if end_line is None else min(int(end_line), last))
        if start > end:
            raise ValueError(f"no lines {start_line}-{end_line} in {path} ({len(lines)} lines)")
        rows = [f"{i:5d}  {lines[i - 1]}" for i in range(start, end + 1)]
        shown = fitting(rows)
        note = [] if shown == len(rows) else [f"... [cut at the size limit: continue from line {start + shown}]"]
        return "\n".join([f"{path} (lines {start}-{start + shown - 1} of {len(lines)})", *rows[:shown], *note])
