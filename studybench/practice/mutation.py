"""Does a program depend on (and check) the code it claims to exercise? Mutation analysis.

A mutant is one small change inside a definition's lines (a comparison flipped, a condition negated, a boolean
operator swapped, a call made for its effect removed, a returned value dropped, a number or boolean changed; Python only
on lines the program actually executed). A program run against a mutant:
  changed   it no longer exits 0 (and was not killed by the time limit): the program depends on that code
  caught    the failure is at one of the program's own checks (an assert, raise/throw or expect line, or one of the two
            lines before it), and the error is the check's own, not one raised inside the library: it verifies it
Mutants run against a persistent hardlinked copy of the clone's code roots (one per program slot) in which only the
mutated file is swapped in, unlinked first so the clone's own files are never written.
"""
import ast
import asyncio
import os
import random
import re
import shutil
import tempfile
import time
from pathlib import Path

from .corpus import CORPORA, RUNTIME
from .graph import ts_parser
from .sandbox import SLOTS, run

PER_BEHAVIOUR = 6
MAX_TIMEOUTS, BUDGET = 2, 600  # a behaviour whose mutants hang twice, or a check past 10 minutes, is inconclusive
UNINFORMATIVE = {-9, 97, 137}  # killed by the time limit, a sandbox failure, out of memory: says nothing about the code
SWAP_PY = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt,
           ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}
SWAP_TS = {"===": "!==", "!==": "===", "==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">",
           "&&": "||", "||": "&&", "??": "&&"}
NODE_ASSERT = r"(?<![\w.$])(?<!function )(?:strictEqual|deepStrictEqual|notStrictEqual|notDeepStrictEqual|deepEqual|throws|rejects)\("
CHECK = re.compile(r"\bassert\b|\braise\b|\bthrow\b|\bexpect\(|pytest\.raises|\bfail\(|" + NODE_ASSERT)
FRAME = {"py": re.compile(r'File "[^"]*program\.py", line (\d+)'), "ts": re.compile(r"\.ho_program\.ts:(\d+):\d+")}
STACK = {"py": re.compile(r"Traceback \(most recent call last\)"), "ts": re.compile(r"^\s+at .*:\d+:\d+\)?$", re.M)}
TS_STACK = re.compile(r"(?:^[^\S\n]+at .*$\n?)+", re.M)  # a block of consecutive `    at ...` lines
PY_FRAME = re.compile(r'^  File "([^"]*)", line (\d+)', re.M)


# ---- mutants ---------------------------------------------------------------------------------------------------------

def _py(src: str, lo: int, hi: int, executed: set) -> list[tuple]:
    """(line, before, after, mutated source) for the mutable points of lines lo..hi that ran."""
    tree = ast.parse(src)
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    # lines in function bodies run only when called (the trace says which did); the rest (module and class level, a def
    # line with its parameter defaults) runs when the module is imported
    body = {i for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
            for i in range(f.body[0].lineno, f.end_lineno + 1)}
    ran = lambda i: i in executed or i not in body  # noqa: E731
    points = []
    for n in ast.walk(tree):
        if isinstance(n, ast.arguments):  # parameter defaults (they run at import): an empty one gets a value, a string changes
            for d in [*n.defaults, *[k for k in n.kw_defaults if k is not None]]:
                if isinstance(d, ast.Constant) and lo <= d.lineno <= hi and (d.value is None or isinstance(d.value, str)):
                    points.append((d, '"__mutant__"' if d.value is None else repr(d.value + " (mutant)")))
        line = getattr(n, "lineno", None)
        if line is None or not lo <= line <= hi:
            continue
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.lineno not in body and isinstance(n.value, ast.Constant) \
                and isinstance(n.value.value, str) and id(n.value) not in docs:  # a module or class string constant
            points.append((n.value, repr(n.value.value + " (mutant)")))
        if isinstance(n, ast.Return) and (n.value is None or isinstance(n.value, ast.Constant) and n.value.value is None) \
                and ran(line):  # an early exit that returns nothing returns a value instead
            points.append((n, 'return "__mutant__"'))
        elif isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) and n.exc.args and ran(line) and (
                isinstance(n.exc.args[0], ast.JoinedStr) or isinstance(n.exc.args[0], ast.Constant) and isinstance(n.exc.args[0].value, str)):
            points.append((n.exc.args[0], f'({ast.get_source_segment(src, n.exc.args[0])}) + " (mutant)"'))
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in SWAP_PY and ran(line):
            points.append((n, f"({ast.unparse(ast.Compare(n.left, [SWAP_PY[type(n.ops[0])]()], n.comparators))})"))
        elif isinstance(n, (ast.If, ast.IfExp)) and ran(n.test.lineno):  # not `while`: it may never end
            points.append((n.test, f"(not ({ast.get_source_segment(src, n.test)}))"))
            points += [(n.test, "(False)"), (n.test, "(True)")]  # the decision removed: never / always taken
        elif isinstance(n, ast.BoolOp) and ran(line):
            op = " or " if isinstance(n.op, ast.And) else " and "
            points.append((n, "(" + op.join(f"({ast.get_source_segment(src, v)})" for v in n.values) + ")"))
        elif isinstance(n, ast.Expr) and isinstance(n.value, (ast.Call, ast.Await)) and ran(line):
            points.append((n, "pass"))
        elif isinstance(n, ast.Return) and n.value is not None and ran(line) \
                and not (isinstance(n.value, ast.Constant) and n.value.value is None):
            points.append((n.value, "None"))
        elif isinstance(n, ast.ExceptHandler) and n.body and ran(n.body[0].lineno):  # the fallback is not taken
            first = n.body[0]
            points.append((first, "raise; " + ast.get_source_segment(src, first)))
        elif isinstance(n, ast.Constant) and id(n) not in docs and ran(line):
            if type(n.value) is bool:
                points.append((n, repr(not n.value)))
            elif type(n.value) in (int, float):
                points.append((n, repr(n.value + 1)))
    lines = src.encode().splitlines(keepends=True)
    out = []
    for node, text in points:
        a, b = node.lineno - 1, node.end_lineno - 1
        new = b"".join(lines[:a] + [lines[a][:node.col_offset] + text.encode() + lines[b][node.end_col_offset:]] + lines[b + 1:])
        try:
            ast.parse(new)
        except SyntaxError:
            continue
        out.append((node.lineno, ast.get_source_segment(src, node), text, new.decode()))
    return out


def _syntax_errors(root) -> int:
    n, stack = 0, [root]
    while stack:
        x = stack.pop()
        n += x.type == "ERROR" or x.is_missing
        stack.extend(c for c in x.children if c.has_error or c.is_missing)
    return n


def _ts(src: str, parser, lo: int, hi: int) -> list[tuple]:
    """The same for TypeScript, over every line of lo..hi (no line trace). A mutant may not add a syntax error."""
    b = src.encode()
    root = parser.parse(b).root_node
    base = _syntax_errors(root) if root.has_error else 0
    points, stack = [], [root]
    while stack:
        n = stack.pop()
        stack.extend(n.children)
        if not lo <= n.start_point[0] + 1 <= hi:
            continue
        if n.type == "binary_expression":
            op = n.child_by_field_name("operator")
            if op is not None and op.text.decode() in SWAP_TS:
                points.append((n, op, SWAP_TS[op.text.decode()]))
        elif n.type in ("if_statement", "ternary_expression") and (c := n.child_by_field_name("condition")) is not None:
            points.append((n, c, f"(!({c.text.decode()}))"))
            points += [(n, c, "(false)"), (n, c, "(true)")]  # the decision removed: never / always taken
        elif n.type == "unary_expression" and (op := n.child_by_field_name("operator")) is not None and op.text == b"!":
            points.append((n, n, f"({n.child_by_field_name('argument').text.decode()})"))
        elif n.type == "expression_statement" and n.named_child_count \
                and n.named_children[0].type in ("call_expression", "await_expression"):
            points.append((n, n, ";"))
        elif n.type == "return_statement" and n.named_child_count and n.named_children[0].text not in (b"undefined", b"null"):
            points.append((n, n.named_children[0], "(undefined as any)"))
        elif n.type == "number":
            try:
                x = float(n.text.decode().replace("_", ""))
            except ValueError:
                continue
            points.append((n, n, repr(int(x) + 1 if x.is_integer() else x + 1)))
        elif n.type in ("true", "false"):
            points.append((n, n, "false" if n.type == "true" else "true"))
        elif n.type in ("required_parameter", "optional_parameter", "assignment_pattern") \
                and (v := n.child_by_field_name("value") or n.child_by_field_name("right")) is not None \
                and v.type in ("string", "template_string", "null", "undefined"):  # a parameter default
            points.append((n, v, '"__mutant__" as any' if v.type in ("null", "undefined") else f'({v.text.decode()}) + " (mutant)"'))
        elif n.type == "variable_declarator" and n.parent is not None and n.parent.parent is not None \
                and n.parent.parent.type in ("program", "export_statement") and (v := n.child_by_field_name("value")) is not None \
                and v.type in ("string", "template_string"):  # a module string constant
            points.append((n, v, f'({v.text.decode()}) + " (mutant)"'))
        elif n.type == "return_statement" and (not n.named_child_count or n.named_children[0].text in (b"undefined", b"null")):
            points.append((n, n, 'return "__mutant__" as any;'))  # an early exit that returns nothing returns a value
        elif n.type == "throw_statement" and n.named_child_count and n.named_children[0].type == "new_expression" \
                and (args := n.named_children[0].child_by_field_name("arguments")) is not None and args.named_child_count \
                and args.named_children[0].type in ("string", "template_string"):
            msg = args.named_children[0]
            points.append((n, msg, f'({msg.text.decode()}) + " (mutant)"'))
        elif n.type == "catch_clause" and (body := n.child_by_field_name("body")) is not None:  # the fallback not taken
            param = n.child_by_field_name("parameter")
            err = param.text.decode() if param is not None and param.type == "identifier" else 'new Error("mutant")'
            points.append((n, body, "{ throw " + err + "; " + body.text.decode()[1:]))
    out = []
    for n, target, text in points:
        new = b[:target.start_byte] + text.encode() + b[target.end_byte:]
        r = parser.parse(new).root_node
        if not r.has_error or _syntax_errors(r) <= base:
            out.append((n.start_point[0] + 1, target.text.decode(), text, new.decode()))
    return out


def mutants(path: str, src: str, lo: int, hi: int, executed: set | None) -> list[tuple]:
    if path.endswith(".py"):
        return _py(src, lo, hi, executed or set())
    if path.endswith((".ts", ".tsx", ".mts", ".cts")):
        return _ts(src, ts_parser(".tsx" if path.endswith(".tsx") else ".ts"), lo, hi)
    return []


# ---- the copies mutants run against ----------------------------------------------------------------------------------

class Copy:
    """A hardlinked copy of the clone's code roots (every other top-level entry, node_modules and .git symlinked), in
    which one file at a time is swapped for a mutant and restored."""

    def __init__(self, name: str):
        repo = CORPORA[name].repo
        (RUNTIME / "mutants").mkdir(parents=True, exist_ok=True)
        self.repo, self.root = repo, Path(tempfile.mkdtemp(dir=RUNTIME / "mutants", prefix=f"{name}-")) / name
        self.root.mkdir()
        for entry in repo.iterdir():
            if entry.name in CORPORA[name].roots and entry.is_dir():
                self._link_tree(entry, self.root / entry.name)
            else:
                (self.root / entry.name).symlink_to(entry)

    @staticmethod
    def _link_tree(src: Path, dst: Path):
        for d, subdirs, files in os.walk(src):
            subdirs[:] = [s for s in subdirs if s not in ("node_modules", "__pycache__", ".git")]
            target = dst / Path(d).relative_to(src)
            target.mkdir(exist_ok=True)
            for s in os.listdir(d):
                if s in ("node_modules",) and (Path(d) / s).is_dir():
                    (target / s).symlink_to(Path(d) / s)
            for f in files:
                os.link(Path(d) / f, target / f)

    def swap(self, rel: str, text: str):
        f = self.root / rel
        f.unlink()  # a hardlink: writing in place would write the clone's own file
        f.write_text(text)

    def restore(self, rel: str):
        f = self.root / rel
        f.unlink()
        os.link(self.repo / rel, f)

    def remove(self):
        shutil.rmtree(self.root.parent, ignore_errors=True)


class Copies:
    """At most SLOTS copies per codebase, each used by one check at a time and reused (a copy of OpenClaw's roots is
    ~20K links)."""
    _free: dict[tuple, list[Copy]] = {}
    _held: dict[tuple, asyncio.Semaphore] = {}
    _all: list[Copy] = []

    @classmethod
    async def take(cls, name: str) -> Copy:
        key = (asyncio.get_running_loop(), name)
        await cls._held.setdefault(key, asyncio.Semaphore(SLOTS)).acquire()
        free = cls._free.setdefault(key, [])
        if free:
            return free.pop()
        copy = await asyncio.to_thread(Copy, name)
        cls._all.append(copy)
        return copy

    @classmethod
    def give(cls, name: str, copy: Copy):
        key = (asyncio.get_running_loop(), name)
        cls._free[key].append(copy)
        cls._held[key].release()

    @classmethod
    def remove_all(cls):
        for c in cls._all:
            c.remove()
        cls._all.clear()
        cls._free.clear()


# ---- classifying a mutant's run --------------------------------------------------------------------------------------

def _checked(ext: str, output: str, lines: list[str]) -> bool:
    """The run failed at the program's own check, not inside the library. Python: the last traceback's innermost frame
    is a check line of the program, or an assertion helper (unittest, pytest). TypeScript: the first stack frame
    outside the runtime is a check line of the program."""
    near = lambda n, p: any(p.search(lines[i]) for i in range(max(0, n - 3), min(n, len(lines))))
    if ext == "ts":
        # the last stack in the output is the uncaught failure (an earlier one may be an error the program logged)
        stacks = TS_STACK.findall(output)
        for line in (stacks[-1].splitlines() if stacks else []):
            if not line.strip() or re.search(r"node:|bun:|\(native|\[native code\]", line):
                continue
            f = FRAME["ts"].search(line)
            return f is not None and near(int(f.group(1)), CHECK)
        return False
    i = output.rfind("Traceback (most recent call last)")
    if i < 0:
        return False
    # an ExceptionGroup's sub-tracebacks are printed behind a `    | ` gutter: strip it so the block reads as usual
    block = [re.sub(r"^\s*\| ?", "", ln) for ln in output[i:].splitlines()]
    exc = next((l for l in block[1:] if l and not l[0].isspace()), "")
    files = PY_FRAME.findall("\n".join(block))
    if not files:
        return False
    path, n = files[-1][0], int(files[-1][1])
    if path.endswith("program.py"):
        return near(n, CHECK)
    asserted = exc.split(":", 1)[0].strip().rsplit(".", 1)[-1] == "AssertionError"
    return bool(re.search(r"/(unittest|_pytest|pytest)/", path)) and (asserted or "DID NOT RAISE" in exc or exc.startswith("Failed"))


def classify(program: str, ext: str, code: int, output: str) -> str:
    """How a mutant's run ended: "exit 0", "timeout", "caught" (at the program's own check), "crash" (a library error
    the program does not check), or "no traceback" (it failed by its own report, e.g. a harness exiting 1)."""
    if code in (0, -9):
        return "exit 0" if code == 0 else "timeout"
    if ext == "ts":  # the last stack is the uncaught failure; an earlier one may be an error the program logged
        stacks = TS_STACK.findall(output)
        frames = [int(n) for n in FRAME["ts"].findall(stacks[-1] if stacks else output)]
    else:
        frames = [int(n) for n in FRAME["py"].findall(output)][::-1]  # innermost first
    if not frames:
        return "crash" if STACK[ext].search(output) else "no traceback"
    lines = program.splitlines()
    near_check = any(CHECK.search(lines[i]) for i in range(max(0, frames[0] - 3), min(frames[0], len(lines))))
    return "caught" if near_check and _checked(ext, output, lines) else "crash"


def changed(t: dict) -> bool:
    """A mutant run that says the program depends on the code: it no longer passed, for a reason other than time."""
    return t["at"] not in ("exit 0", "timeout") and t["exit"] not in UNINFORMATIVE


# ---- verify ----------------------------------------------------------------------------------------------------------

async def executed_lines(name: str, program: str) -> dict:
    """{repository path: [line, ...]} of function-body lines a Python program runs."""
    r = await run(name, program, trace=True)
    return r.lines or {}


async def verify(name: str, program: str, nodes: list[dict], seed: str, base_seconds: float,
                 per_behaviour: int = PER_BEHAVIOUR, stop_first: bool = True, executed: dict | None = None,
                 first: set[int] | None = None) -> dict:
    """Run the program against up to `per_behaviour` mutants (seeded order) of the given definition spans
    ({path, start, end, qual}). -> {candidates, tried: [...], verified (some mutant caught), inconclusive, never_runs}.
    stop_first: stop at the first caught mutant. executed: the program's traced lines, if already known (Python).
    first: lines whose mutants are tried first (a decision's own lines); then only a caught one of them stops early."""
    corpus = CORPORA[name]
    if corpus.lang == "python" and executed is None:
        executed = await executed_lines(name, program)
    if corpus.lang != "python":
        executed = None
    pool = []
    for n in nodes:
        src = (corpus.repo / n["path"]).read_text(errors="replace")
        ex = None if executed is None else set(executed.get(n["path"], []))
        pool += [(n, *m) for m in mutants(n["path"], src, n["start"], n["end"], ex)]
    random.Random(seed).shuffle(pool)
    if first:
        pool.sort(key=lambda m: m[1] not in first)  # stable: seeded order within each group
    row = {"candidates": len(pool), "tried": [], "verified": False, "inconclusive": False}
    if executed is not None and not any(n["start"] < l <= n["end"] for n in nodes for l in executed.get(n["path"], [])):
        row["never_runs"] = True
    timeout, deadline = max(60, 3 * base_seconds), time.time() + BUDGET
    copy = await Copies.take(name)
    try:
        for n, line, before, after, text in pool[:per_behaviour]:
            if time.time() > deadline or sum(t["exit"] == -9 for t in row["tried"]) >= MAX_TIMEOUTS:
                row["inconclusive"] = True
                break
            copy.swap(n["path"], text)
            t0 = time.time()
            try:
                r = await run(name, program, root=copy.root, timeout=timeout)
            finally:
                copy.restore(n["path"])
            at = classify(program, corpus.ext, r.code, r.text)
            row["tried"].append({"qual": n.get("qual"), "path": n["path"], "line": line, "before": before[:120],
                                 "after": after[:120], "exit": r.code, "at": at, "seconds": round(time.time() - t0, 1)})
            if at == "caught":
                row["verified"] = True
            # stop at a caught mutant; with `first`, only once every mutant of those lines has run and one was caught
            done_first = not first or all(m[1] not in first for m in pool[len(row["tried"]):per_behaviour])
            if stop_first and row["verified"] and done_first and (not first or any(
                    t["at"] == "caught" and t["line"] in first for t in row["tried"])):
                break
    finally:
        Copies.give(name, copy)
    return row


async def depends(name: str, program: str, defs: list[dict], key: str, per_def: int) -> dict:
    """Run the program clean, then against up to `per_def` mutants of each definition (one at a time). ->
    {exit, seconds, by: {def id: {depends, killed, tried, never_runs}}}; `by` is empty unless the clean run exits 0."""
    t0 = time.time()
    clean = await run(name, program)
    rec = {"exit": clean.code, "seconds": round(time.time() - t0, 1), "by": {}}
    if clean.code == 0:
        executed = await executed_lines(name, program) if CORPORA[name].lang == "python" else None
        rows = [await verify(name, program, [d], f"{key}:{d['id']}", rec["seconds"], per_def, executed=executed)
                for d in defs]
        for d, v in zip(defs, rows):
            rec["by"][d["id"]] = {"depends": any(changed(t) for t in v["tried"]), "killed": v["verified"],
                                  "tried": len(v["tried"]), "never_runs": bool(v.get("never_runs"))}
    return rec
