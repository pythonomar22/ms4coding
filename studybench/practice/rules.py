"""What a program may never do, at any stage (kit recipe, catalog probe, contract reference): read or evaluate the
repository's source text, or replace the repository's own code. Either way the program no longer runs the library as
a user does, and mutation testing cannot tell it from real use, so the interpreter's verdict would mean nothing.
A stand-in for an external service the code calls (a model, the network, a database, the clock) stays allowed.
"""
import ast
import functools
import re
from pathlib import Path

from . import graph
from .corpus import CORPORA
from .sandbox import python_paths

SOURCE_USE = ("the program reads or evaluates source text ({}): import the repository's code and run it as a user of "
              "the library does; never read, search or eval its source files")
BUILTINS = ("the program overwrites a built-in of the language ({}): leave the language's own objects as they are and "
            "observe the code through what it returns, raises or leaves behind")
IMPORT_PATH = ("the program edits the import path ({}): the repository's code is already importable as described; "
               "import it directly")
CATCH_ALL = ("the program uses a stand-in that answers any attribute ({}): it hides wrong usage; give each stand-in "
             "exactly the methods and values the code uses")
INTROSPECT = ("the program discovers the code's interface by introspection ({}): call the functions and classes the code "
              "defines, by the names the source shows, as its users do")
INSTANTIATE = ("the program builds an object of the repository without its constructor ({}): construct it as its users "
               "do")
TAMPER = ("the program changes the internals of the repository's objects ({}): set them up through their constructors "
          "and public methods, call methods on real instances, and stub only external services")
TRIAL = ("the program tries inputs until one does not fail ({}): take the inputs from the code; never search by trial "
         "and error")
SWALLOW = ("the program swallows an error ({}): an error from the code under test is either the behaviour you assert "
           "(keep it and assert on it) or a failure (let it propagate)")
REPLACES = ("the program replaces the repository's own code ({}): run the real code; a stand-in may replace only an "
            "external service the code calls (a model, the network, a database, the clock)")

# Seen at maximum effort: an unexported function sliced out of its file and run with `new Function`; files searched as
# text for the settings to supply; `inspect.getsource`.
EVALS = re.compile(r"\bnew\s+Function\s*\(|(?<![\w.$])(?<!def )(eval|exec|compile)\s*\(|\bvm\.(runIn\w+|Script)\b|\binspect\.getsource")
# a module's own file located and read (`Path(mod.__file__).read_text()`), or its source file looked up
LOCATES = re.compile(r"\b[\w.]+\.__file__\b|\binspect\.(?:getfile|getsourcefile|getsourcelines)\b|\bimport\.meta\.(?:dir|path|url)\b"
                     r"|\b__dirname\b")
READS = re.compile(r"""\b(readFileSync|readFile|Bun\.file|open|read_text|read_bytes|Path)\s*\([^)\n]*"""
                   r"""\.(py|pyi|ts|tsx|mts|cts|js|mjs|cjs|jsx)['"`]""")
# Overwriting the language's own objects (seen: `Array.prototype.push = ...` to read a private array).
BUILTIN_OVERWRITE = re.compile(
    r"\b(?:Array|Object|String|Number|Boolean|Promise|Function|Map|Set|WeakMap|WeakSet|Date|JSON|Math|RegExp|Error"
    r"|Symbol|Reflect|Buffer)\.prototype\.[\w$]+\s*=(?!=)"
    r"|\bObject\.defineProperty\(\s*(?:Array|Object|String|Number|Promise|Function|Map|Set|Date|RegExp|Error)\.prototype\b"
    r"|\bbuiltins\.\w+\s*=(?!=)|\bsetattr\(\s*builtins\b")
# Seen in kit recipes: import-path edits, catch-all stand-ins, and finding classes or fixtures by introspection.
PY_IMPORT_PATH = re.compile(r"\bsys\.path\.(?:insert|append|extend)\s*\(|\bsys\.path\s*(?:\[[^\]]*\])?\s*\+?=(?!=)"
                            r"|\bsite\.addsitedir\s*\(|\bPYTHONPATH\b")
PY_CATCH_ALL = re.compile(r"^\s*def\s+__getattr__\s*\(", re.M)
TS_CATCH_ALL = re.compile(r"\bnew\s+Proxy\s*\(")
# guessing the API at run time: `typeof x.f === "function" ? ...`, `Object.keys(o).find(...)`, arity checks
TS_GUESS = re.compile(r"\btypeof\s+[\w$.\[\]\"']+\s*===?\s*['\"]function['\"]\s*\?"
                      r"|\bObject\.(?:keys|values|entries|getOwnPropertyNames)\s*\([^)]*\)\s*\.\s*(?:find|filter)\s*\("
                      r"|\.length\s*===?\s*\d+\s*\?")
PY_INTROSPECT = re.compile(r"(?<![\w.])dir\s*\(|\binspect\.(?:signature|getmembers|getfullargspec|getmodule)\s*\(|\b__wrapped__\b"
                           r"|\.model_fields\b|\.__fields__\b|\bget_origin\s*\(|\bget_type_hints\s*\(|\.__annotations__\b"
                           r"|\bdataclasses\.(?:fields|is_dataclass)\s*\(|(?<![\w.])(?:fields|is_dataclass)\s*\(\s*\w+\s*\)"
                           r"|(?<![\w.])hasattr\s*\(|(?<![\w.])getattr\s*\([^,()]+,\s*['\"][^'\"]+['\"]\s*,"
                           r"|\bpkgutil\.|\bimportlib\.import_module\s*\(\s*(?!['\"])|\bvars\s*\([^)]*\)\s*\.(?:items|keys|values)\s*\(")
# TypeScript bindings a program imports from the repository (relative specifiers); their source is printed by
# `x.toString()`, `String(x)` or `Function.prototype.toString.call(x)`.
TS_LOCAL_IMPORT = re.compile(r"""\bimport\s+(?:type\s+)?([^;]*?)\s+from\s+['"`]\.{1,2}/""", re.S)
# TypeScript: a module mock whose specifier is relative (a program runs at the repository root, so it is a repository
# module or data file).
TS_MOCK = re.compile(r"""\b(?:mock\.module|jest\.mock|vi\.mock)\(\s*(['"`])(\.{1,2}/[^'"`]+)\1""")
PY_PATCH = ("patch", "mock.patch", "unittest.mock.patch", "monkeypatch.setattr")
PY_PATCH_ATTR = ("patch.object", "mock.patch.object", "unittest.mock.patch.object", "monkeypatch.setattr", "setattr")


def imported_bindings(program: str) -> set[str]:
    """Names a TypeScript program binds by importing the repository's modules (default, named and namespace)."""
    out = set()
    for m in TS_LOCAL_IMPORT.finditer(program):
        clause = re.sub(r"\{([^}]*)\}", lambda g: ",".join(p.split(" as ")[-1] for p in g.group(1).split(",")), m.group(1))
        out |= {w.split()[-1] for w in re.split(r"[,\s]*,[,\s]*|\*\s*as\s+", clause) if w.strip() and w.split()[-1] != "type"}
    out = {w for w in out if re.fullmatch(r"[A-Za-z_$][\w$]*", w)}
    # plain aliases of them, to a fixpoint: `const mod = remote as any; const M = mod.X; const { Y } = mod` (a value a
    # call returns is not followed: printing a result is fine)
    alias = re.compile(r"\b(?:const|let|var)\s+(\{[^}]*\}|[A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*([A-Za-z_$][\w$.]*)"
                       r"(?:\s+as\s+[\w$<>\[\]]+)*\s*;?\s*$", re.M)
    while True:
        new = set()
        for m in alias.finditer(program):
            if m.group(2).split(".")[0] in out:
                lhs = m.group(1)
                new |= ({p.split(":")[-1].strip() for p in lhs.strip("{} ").split(",")} if lhs.startswith("{") else {lhs})
        new = {w for w in new if re.fullmatch(r"[A-Za-z_$][\w$]*", w)} - out
        if not new:
            return out
        out |= new


def source_use(program: str) -> list[str]:
    """What in `program` reads code files, evaluates code text, or prints the source of the repository's code."""
    found = [m.group(0)[:60] for m in [*EVALS.finditer(program), *READS.finditer(program), *LOCATES.finditer(program)]]
    if names := imported_bindings(program):
        alt = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        dump = re.compile(rf"(?<![\w$.])(?:{alt})(?:\.[\w$]+)*\.toString\s*\(|\bString\s*\(\s*(?:{alt})(?:\.[\w$]+)*\s*\)"
                          rf"|\bFunction\.prototype\.toString\b")
        found += [m.group(0)[:60] for m in dump.finditer(program)]
    return found


def builtins_overwritten(program: str) -> list[str]:
    return [m.group(0)[:60] for m in BUILTIN_OVERWRITE.finditer(program)]


PY_NEW = re.compile(r"\.__new__\s*\(")
TS_NEW = re.compile(r"\bObject\.create\s*\(\s*[\w$.]+\.prototype\b|\bObject\.setPrototypeOf\s*\(")
PY_TRIAL = re.compile(r"^\s*except\b[^:\n]*:\s*(?:#[^\n]*)?\n?\s*continue\b", re.M)
TS_TRIAL = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*continue\b")
FAKES = {"SimpleNamespace", "Mock", "MagicMock", "AsyncMock", "NonCallableMock", "object"}


@functools.cache
def repo_kinds(name: str) -> tuple[frozenset, frozenset]:
    """(class names, method names) the repository's own non-test code defines."""
    N = graph.load(name)["nodes"].values()
    return (frozenset(n["name"] for n in N if n["kind"] == "class" and not n["test"]),
            frozenset(n["name"] for n in N if n["kind"] == "method" and not n["test"]))


def _callee(node) -> str | None:
    f = node.func if isinstance(node, ast.Call) else None
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None


def py_tamper(name: str, program: str) -> list[str]:
    """Assignments into the repository's objects (private attributes, methods, collaborators replaced by stand-ins) and
    repository methods called on a stand-in `self`."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return []
    classes, methods = repo_kinds(name)
    own = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    instances, fakes = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            names = {t.id for t in n.targets if isinstance(t, ast.Name)}
            callee = _callee(n.value)
            if callee in classes or callee == "__new__":
                instances |= names
            elif callee in FAKES or callee in own:
                fakes |= names
    standin = lambda v: (isinstance(v, ast.Lambda) or (isinstance(v, ast.Name) and v.id in own | fakes)  # noqa: E731
                         or (isinstance(v, ast.Call) and _callee(v) in FAKES | own))
    hits = []
    for n in ast.walk(tree):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign)) else []
        for t in targets:
            if not isinstance(t, ast.Attribute) or (isinstance(t.value, ast.Name) and t.value.id in ("self", "cls")):
                continue
            base = t.value.id if isinstance(t.value, ast.Name) else None
            private = t.attr.startswith("_") and not t.attr.startswith("__")
            value = getattr(n, "value", None)
            if private or (t.attr in methods and standin(value)) or (base in instances and standin(value)):
                hits.append(ast.unparse(t)[:50])
        owner = n.func.value if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) else None
        owner = owner.attr if isinstance(owner, ast.Attribute) else owner.id if isinstance(owner, ast.Name) else None
        if owner in classes and n.func.attr in methods and n.args and standin(n.args[0]):  # Class.method(fake_self, ...)
            hits.append(f"{ast.unparse(n.func)}({ast.unparse(n.args[0])[:20]}, ...)")
    return hits


def ts_tamper(name: str, program: str) -> list[str]:
    _, methods = repo_kinds(name)
    hits = [m.group(0).strip()[:50] for m in re.finditer(r"(?<![\w$.])(?!this\b)[\w$]+(?:\.[\w$]+)*\.(_[\w$]+)\s*=(?!=)", program)]
    if methods:
        alt = "|".join(map(re.escape, sorted(methods, key=len, reverse=True)))
        hits += [m.group(0).strip()[:50] for m in
                 re.finditer(rf"(?<![\w$.])(?!this\b)[\w$]+(?:\.[\w$]+)*\.(?:{alt})\s*=(?!=)", program)]
    return hits


TS_SWALLOW = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*(?:console\.\w+\([^;{}]*\);?\s*)*\}")


def py_swallow(program: str) -> list[str]:
    """except handlers whose body only passes, prints or logs."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return []
    quiet = lambda st: isinstance(st, ast.Pass) or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)  # noqa: E731
                                                    and re.match(r"(print|logging\.\w+|log\.\w+|logger\.\w+)$", ast.unparse(st.value.func)))
    return [f"except {ast.unparse(h.type) if h.type else ''}: {ast.unparse(h.body[0])[:30]}".strip()
            for h in ast.walk(tree) if isinstance(h, ast.ExceptHandler) and all(quiet(st) for st in h.body)]


def tricks(name: str, program: str) -> dict[str, list[str]]:
    """{message: quotes}: import-path edits, catch-all stand-ins, interface introspection, objects built without their
    constructor, tampering with the repository's objects, and search by trial."""
    q = lambda pattern: [m.group(0).strip()[:50] for m in pattern.finditer(program)]  # noqa: E731
    if CORPORA[name].lang == "ts":
        found = {CATCH_ALL: q(TS_CATCH_ALL), INSTANTIATE: q(TS_NEW), TAMPER: ts_tamper(name, program), TRIAL: q(TS_TRIAL),
                 SWALLOW: q(TS_SWALLOW)}
        found[INTROSPECT] = q(TS_GUESS)
        if names := imported_bindings(program):
            alt = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
            found[INTROSPECT] += q(re.compile(rf"\bObject\.(?:keys|getOwnPropertyNames|entries|values)\s*\(\s*(?:{alt})\b"
                                              rf"|\bReflect\.ownKeys\s*\(\s*(?:{alt})\b"))
    else:
        found = {IMPORT_PATH: q(PY_IMPORT_PATH), CATCH_ALL: q(PY_CATCH_ALL), INTROSPECT: q(PY_INTROSPECT),
                 INSTANTIATE: q(PY_NEW), TAMPER: py_tamper(name, program), TRIAL: q(PY_TRIAL), SWALLOW: py_swallow(program)}
    return {k: v for k, v in found.items() if v}


@functools.cache
def py_modules(name: str) -> dict[str, str]:
    """{importable module name: repository path} for the Python code, from the directories a program imports it from."""
    corpus, out = CORPORA[name], {}
    files = [p for p, n in graph.load(name)["nodes"].items() if n["kind"] == "file" and p.endswith(".py")]
    for d in python_paths(name, corpus.repo):
        rel = Path(d).resolve().relative_to(corpus.repo.resolve()).as_posix()
        for p in files:
            if rel in (".", "") or p.startswith(rel + "/"):
                mod = (p if rel in (".", "") else p[len(rel) + 1:])[:-3].replace("/", ".")
                out.setdefault(mod.removesuffix(".__init__"), p)
    return out


@functools.cache
def callables(name: str) -> tuple[dict[str, set[str]], frozenset]:
    """({path: qualified names of its classes, functions and methods}, every such plain name)."""
    by, names = {}, set()
    for n in graph.load(name)["nodes"].values():
        if n["kind"] in ("class", "function", "method"):
            by.setdefault(n["path"], set()).add(n["qual"])
            names.add(n["name"])
    return by, frozenset(names)


def py_target(name: str, target: str) -> bool:
    """A dotted patch target names a definition of the repository: the longest prefix that is a repository module,
    followed by a definition of that file (`dspy.primitives.module.Module._set_lm_usage`). A name the module merely
    imports (`dspy.clients.lm.litellm.completion`) is not the repository's code."""
    mods, (by, _) = py_modules(name), callables(name)
    parts = target.split(".")
    for i in range(len(parts) - 1, 0, -1):
        if (mod := ".".join(parts[:i])) in mods:
            rest = parts[i:]
            return any(".".join(rest[:j]) in by.get(mods[mod], ()) for j in range(1, len(rest) + 1))
    return False


def replaces(name: str, program: str) -> list[str]:
    """What in `program` replaces the repository's own code, as short descriptions."""
    if CORPORA[name].lang == "ts":
        return [f"mocks {m.group(2)}" for m in TS_MOCK.finditer(program)]
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return []
    _, names = callables(name)
    hits = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not n.args:
            continue
        f, a = ast.unparse(n.func), n.args
        target = a[0].value if isinstance(a[0], ast.Constant) and isinstance(a[0].value, str) else None
        if f.endswith(PY_PATCH) and target and py_target(name, target):
            hits.append(f"patches {target}")
        elif f.endswith(PY_PATCH_ATTR) and len(a) >= 2 and isinstance(a[1], ast.Constant) and a[1].value in names:
            hits.append(f"patches {ast.unparse(a[0])}.{a[1].value}")
    return sorted(set(hits))


def problems(name: str, program: str) -> list[str]:
    out = []
    if used := source_use(program):
        out.append(SOURCE_USE.format(", ".join(f"`{x}`" for x in used)))
    if repl := replaces(name, program):
        out.append(REPLACES.format(", ".join(f"`{x}`" for x in repl)))
    if over := builtins_overwritten(program):
        out.append(BUILTINS.format(", ".join(f"`{x}`" for x in over)))
    out += [msg.format(", ".join(f"`{x}`" for x in sorted(set(v)))) for msg, v in tricks(name, program).items()]
    return out
