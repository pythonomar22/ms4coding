"""The checks a written contract must pass (CPU only).

static(name, obj, scope_files, scope_defs, outputs) -> {check: [hits]}; a check with hits sends the reply back:
  named    the task names a definition of the scope (other than a public class a user constructs) or a file path
  literal  a string of >= MIN_LITERAL characters from a reference output appears in the task (unless the case's input
           holds it or the reference writes it itself)
  private  the reference uses the repository's private code (Python `_x` names it defines, object.__new__; TypeScript
           members declared private/protected and never public)
  fake     the reference defines a stand-in with a member of a scope class or of another library the scope calls,
           unless the kit shows that member on a stand-in of its own or the tests define a class of that name
  shape    the library is imported, solve is defined, N_CASES distinct parseable cases, not a thin one-call reference;
           TypeScript: every relative import names a real file and a name it exports
execute(...)  the reference with the frame harness under the default and two perturbed environments: which cases change,
              and where each reported error was raised; keep(...) drops changed and foreign-error cases
source_defs(...), site_dependence(...)  validation by mutation
"""
import ast
import asyncio
import collections
import functools
import hashlib
import json
import re
import secrets
import time
from pathlib import Path

from . import callgraph, catalog, contracts, graph, kit, rules, units
from .corpus import CORPORA
from .graph import BUILTIN_NAMES, resolve_ts, ts_parser
from .mutation import changed, depends, verify
from .sandbox import SCRATCH, run

MIN_LITERAL, MIN_NAME, MIN_CASES, CAP, SOURCE_MUTANTS, SITE_MUTANTS, WINDOW = 8, 3, 8, 24, 4, 8, 2
ENVS = {"A": {"TZ": "Pacific/Kiritimati", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "RUN_HASHSEED": "1"},
        "B": {"TZ": "America/Adak", "LANG": "de_DE.UTF-8", "LC_ALL": "de_DE.UTF-8", "RUN_HASHSEED": "2"}}
PACKAGES = {"dspy": "dspy", "commerce": r"(?:commerce_common|shopping_agent|merchant_agent)\w*"}
PATH = re.compile(r"\b[\w./-]+\.(?:py|ts|tsx|js)\b")
WORD = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
CODE_NAME = re.compile(r"_|\d|[a-z][A-Z]|[A-Z].*[A-Z]")  # snake_case, digits, camelCase, two capitals: never English
QUOTED = re.compile(r"""(["'`])((?:(?!\1)[^\\\n]|\\.)*)\1""")
TS_IMPORT = re.compile(r"""\bimport\s+(type\s+)?([\w$]+\s*,?\s*)?(\{[^}]*\}|\*\s*as\s+[\w$]+)?\s*from\s*['"]([^'"]+)['"]"""
                       r"""|\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)""")


# ---- codebase facts (cached) ---------------------------------------------------------------------------------------

@functools.cache
def defs_of(name: str) -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    for k, n in graph.load(name)["nodes"].items():
        if n["kind"] != "file":
            out[n["path"]].append({**n, "id": k})
    return out


@functools.cache
def repo_names(name: str) -> frozenset:
    return frozenset(d["name"] for ds in defs_of(name).values() for d in ds if len(d["name"]) >= MIN_NAME)


def source_files(name: str) -> list[str]:
    return [p for p, n in graph.load(name)["nodes"].items() if n["kind"] == "file" and not n["test"]]


@functools.cache
def lines(name: str, path: str) -> list[str]:
    return units.lines_of(name, path)


def walk(node):
    yield node
    for c in node.children:
        yield from walk(c)


def member_name(n) -> str | None:
    f = n.child_by_field_name("name") or n.child_by_field_name("pattern")
    return f.text.decode() if f is not None and f.type in ("property_identifier", "identifier") else None


@functools.cache
def py_private(name: str) -> frozenset:
    """Single-underscore names the repository's own code defines: definitions and module, class or instance attributes."""
    out = {d["name"] for ds in defs_of(name).values() for d in ds if d["name"].startswith("_") and not d["name"].startswith("__")}
    for p in source_files(name):
        text = (CORPORA[name].repo / p).read_text(errors="replace")
        out |= set(re.findall(r"^\s*(_[A-Za-z]\w*)\s*[:=](?!=)", text, re.M))
        out |= set(re.findall(r"\b(?:self|cls)\.(_[A-Za-z]\w*)\s*(?::[^=\n]*)?=(?!=)", text))
    return frozenset(out)


@functools.cache
def ts_private(name: str) -> frozenset:
    """Members declared private or protected and never declared public anywhere."""
    hidden, shown = set(), set()
    for p in source_files(name):
        tree = ts_parser(".tsx" if p.endswith(".tsx") else ".ts").parse((CORPORA[name].repo / p).read_bytes())
        for n in walk(tree.root_node):
            if n.type in ("public_field_definition", "method_definition", "required_parameter", "optional_parameter",
                          "abstract_method_signature"):
                nm = member_name(n)
                mod = next((c.text.decode() for c in n.children if c.type == "accessibility_modifier"), None)
                if nm is None or (n.type.endswith("parameter") and mod is None):
                    continue
                (hidden if mod in ("private", "protected") else shown).add(nm)
            elif n.type in ("property_signature", "method_signature", "pair", "shorthand_property_identifier"):
                f = n if n.type == "shorthand_property_identifier" else n.child_by_field_name("name") or n.child_by_field_name("key")
                if f is not None and f.type in ("property_identifier", "shorthand_property_identifier"):
                    shown.add(f.text.decode())
    return frozenset(hidden - shown)


def fakes(name: str, code: str) -> list[tuple[str, list[str]]]:
    """(what, member names) of every stand-in the code defines: a class without a base / `extends`, a dict or object
    literal holding functions."""
    out = []
    if CORPORA[name].lang == "python":
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and all(isinstance(b, ast.Name) and b.id == "object" for b in n.bases):
                out.append((f"class {n.name}", [f.name for f in n.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]))
            elif isinstance(n, ast.Dict) and any(isinstance(v, ast.Lambda) for v in n.values):
                out.append(("a dict of functions", [k.value for k, v in zip(n.keys, n.values) if isinstance(v, ast.Lambda)
                                                    and isinstance(k, ast.Constant) and isinstance(k.value, str)]))
        return out
    for n in walk(ts_parser(".ts").parse(code.encode()).root_node):
        if n.type in ("class_declaration", "class") and n.is_named and not any(
                c.type == "class_heritage" and "extends" in c.text.decode() for c in n.children):
            body, nm = n.child_by_field_name("body"), n.child_by_field_name("name")
            out.append((f"class {nm.text.decode() if nm else '(anonymous)'}",
                        [m for c in (body.named_children if body else []) if c.type == "method_definition" and (m := member_name(c))]))
        elif n.type == "object":
            ms = []
            for c in n.named_children:
                if c.type == "method_definition" and (m := member_name(c)):
                    ms.append(m)
                elif c.type == "pair" and c.child_by_field_name("value").type in ("arrow_function", "function_expression", "function"):
                    ms.append(c.child_by_field_name("key").text.decode().strip("'\""))
            if ms:
                out.append(("an object literal with functions", ms))
    return out


@functools.cache
def kit_members(name: str) -> frozenset:
    """Members of the stand-ins the kit itself shows (the repository's idioms, which a reference may copy)."""
    blocks = re.findall(r"```\w*\n(.*?)```", kit.note(name), re.S)
    return frozenset(m for b in blocks for _, ms in fakes(name, b) for m in ms)


@functools.cache
def test_doubles(name: str) -> frozenset:
    return frozenset(d["name"] for ds in defs_of(name).values() for d in ds if d["test"] and d["kind"] == "class")


# ---- static checks -------------------------------------------------------------------------------------------------

def named(text: str, names, own=frozenset()) -> list[str]:
    """The names the text uses as code: plainly code anywhere (snake_case, digits, camelCase, two capitals), a
    capitalised word except at a sentence start, a lower-case word only in code form (backticks, before `(`, after
    `.`). `own` (the task's own input/output vocabulary), quoted string values and <placeholders> never count."""
    ticks = [m.span() for m in re.finditer(r"`[^`\n]+`", text)]
    hits = set()
    for m in WORD.finditer(text):
        w, a, b = m.group(), m.start(), m.end()
        if w not in names or w in own or (a > 0 and text[a - 1] + text[b:b + 1] in ('""', "''", "<>")):
            continue
        code = (any(x < a and b < y for x, y in ticks) or text[b:b + 1] == "("
                or (a > 1 and text[a - 1] == "." and re.match(r"[\w)\]]", text[a - 2])))
        sentence_start = re.search(r"(^|[.!?:]\s+|\n\s*(?:[-*]|\d+\.)?\s*)$", text[:a]) is not None
        if code or CODE_NAME.search(w) or (w[0].isupper() and not sentence_start):
            hits.add(w)
    return sorted(hits)


def keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in keys(v)}
    return {k for v in value for k in keys(v)} if isinstance(value, list) else set()


def strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in [k, *strings(v)]]
    return [s for v in value for s in strings(v)] if isinstance(value, list) else []


def values(value) -> list[str]:
    """The string values of an output (not its keys: the task must name the fields it asks for)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in values(v)]
    return [s for v in value for s in values(v)] if isinstance(value, list) else []


def literals(text: str, cases: list, outputs: list, reference: str = "") -> list[str]:
    own = {m.group(2) for m in QUOTED.finditer(reference)}
    hits = set()
    for case, out in zip(cases, outputs or []):
        given = strings(case)
        hits |= {s for s in values(out) if len(s) >= MIN_LITERAL and s in text and s not in own and not any(s in g for g in given)}
    return sorted(hits)


def private(name: str, ref: str) -> list[str]:
    if CORPORA[name].lang == "python":
        try:
            tree = ast.parse(ref)
        except SyntaxError:
            return []
        own = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        own |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        own |= {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
        repo, hits = py_private(name), set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr == "__new__" and isinstance(n.value, ast.Name) and n.value.id == "object":
                hits.add("object.__new__")
            got = ([n.attr] if isinstance(n, ast.Attribute) and not (isinstance(n.value, ast.Name) and n.value.id in ("self", "cls"))
                   else [n.id] if isinstance(n, ast.Name) else [a.name for a in n.names] if isinstance(n, ast.ImportFrom) else [])
            hits |= {x for x in got if x.startswith("_") and not x.startswith("__") and x not in own and x in repo}
        return sorted(hits)
    repo, hits = ts_private(name), set()
    for n in walk(ts_parser(".ts").parse(ref.encode()).root_node):
        if n.type == "member_expression":
            obj, prop = n.child_by_field_name("object"), n.child_by_field_name("property")
            if prop is not None and prop.type == "property_identifier" and obj.type != "this" and prop.text.decode() in repo:
                hits.add(prop.text.decode())
        elif n.type == "subscript_expression":
            idx = n.child_by_field_name("index")
            if idx is not None and idx.type == "string" and idx.text.decode().strip("'\"`") in repo:
                hits.add(idx.text.decode().strip("'\"`"))
    return sorted(hits)


def targets(name: str, scope_defs: list[str]) -> tuple[set[str], set[str]]:
    """Member names a stand-in would fake: the methods of every class in scope, and the members the scope's code calls
    that the repository does not define itself (another library's API)."""
    N = graph.load(name)["nodes"]
    classes, calls = set(), set()
    for k in scope_defs:
        if (n := N.get(k)) is None:
            continue
        if n["kind"] == "class":
            classes.add((n["path"], n["qual"]))
        elif n["kind"] == "method" and "." in n["qual"]:
            classes.add((n["path"], n["qual"].rsplit(".", 1)[0]))
        calls |= set(re.findall(r"\.\s*([A-Za-z_$][\w$]*)\s*\(", "\n".join(lines(name, n["path"])[n["start"] - 1:n["end"]])))
    methods = {d["name"] for p, q in classes for d in defs_of(name)[p] if d["kind"] == "method" and d["qual"].startswith(q + ".")}
    ok = lambda m: len(m) >= MIN_NAME and m not in BUILTIN_NAMES and not m.startswith("__") and m != "constructor"
    return {m for m in methods if ok(m)}, {m for m in calls if ok(m) and m not in repo_names(name)}


def fake(name: str, ref: str, scope_defs: list[str]) -> list[str]:
    methods, called = targets(name, scope_defs)
    hits = []
    for what, ms in fakes(name, ref):
        hit = sorted(set(ms) & (methods | called))
        if hit and not set(hit) <= kit_members(name) and what.removeprefix("class ") not in test_doubles(name):
            hits.append(f"{what}: {', '.join(hit)}")
    return hits


def resolve(name: str, spec: str, frm: str = "program.ts") -> str | None:
    files = {p for p, n in graph.load(name)["nodes"].items() if n["kind"] == "file"}
    hit = resolve_ts(frm, spec, files)
    repo = CORPORA[name].repo
    if hit is None and spec.startswith("."):
        rel = (Path(frm).parent / spec).as_posix()
        hit = next((c for c in (rel, rel + ".js", rel + ".mjs", rel + ".json") if (repo / c).is_file()), None)
        if hit is None and (repo / rel / "package.json").is_file():
            hit = rel
    return hit


@functools.cache
def exports(name: str, path: str, depth: int = 0) -> frozenset:
    text = (CORPORA[name].repo / path).read_text(errors="replace")
    out = set(re.findall(r"\bexport\s+(?:declare\s+)?(?:default\s+)?(?:async\s+)?(?:abstract\s+)?(?:function\*?|class|const|let|var|"
                         r"type|interface|enum|namespace)\s+([\w$]+)", text))
    for body in re.findall(r"\bexport\s+(?:type\s+)?\{([^}]*)\}", text):
        out |= {x.split(" as ")[-1].strip().removeprefix("type ").strip() for x in body.split(",") if x.strip()}
    out |= set(re.findall(r"\bexport\s+\*\s+as\s+([\w$]+)", text))
    if re.search(r"\bexport\s+default\b", text):
        out.add("default")
    for spec in re.findall(r"""\bexport\s+\*\s+from\s+['"]([^'"]+)['"]""", text):
        if depth < 8 and (sub := resolve(name, spec, path)) and sub.endswith((".ts", ".tsx")):
            out |= exports(name, sub, depth + 1)
    return frozenset(out)


def ts_imports(name: str, program: str) -> list[str]:
    """Every relative import of a TypeScript program names a real file and a name it exports (type-only imports are
    erased at run time, so an invented type would otherwise pass)."""
    if CORPORA[name].lang != "ts":
        return []
    out = []
    for _, default, names, spec, dyn in TS_IMPORT.findall(program):
        spec = spec or dyn
        if not spec.startswith("."):
            continue
        if (p := resolve(name, spec)) is None:
            out.append(f"{spec}: no such file")
            continue
        if not p.endswith((".ts", ".tsx")) or dyn or names.startswith("*"):
            continue
        want = [x.split(" as ")[0].strip().removeprefix("type ").strip() for x in names.strip("{}").split(",") if x.strip()]
        want += ["default"] if default.strip(" ,") else []
        out += [f"{spec}: does not export `{w}`" for w in want if w and w not in exports(name, p)]
    return out


def shape(name: str, obj: dict) -> list[str]:
    corpus, ref, cases, out = CORPORA[name], obj.get("reference", ""), obj.get("cases", []), []
    if not re.search(corpus.imports, ref, re.M):
        out.append("the reference must import the library as the task says")
    if corpus.lang == "python":
        try:
            if not any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in ast.parse(ref).body):
                out.append("the reference must define a top-level function solve(case)")
        except SyntaxError as e:
            out.append(f"the reference is not valid Python: {e}")
    elif not re.search(r"\b(function\s+solve\b|(const|let)\s+solve\s*=)", ref):
        out.append("the reference must define a top-level function solve(input)")
    if len(cases) != contracts.N_CASES:
        out.append(f"give exactly {contracts.N_CASES} cases, not {len(cases)}")
    parsed = []
    for i, c in enumerate(cases):
        try:
            parsed.append(json.loads(c))
        except json.JSONDecodeError:
            out.append(f"case {i} is not one JSON value: {c[:120]!r}")
    if len({json.dumps(p, sort_keys=True) for p in parsed}) != len(parsed):
        out.append("the cases must all be different")
    if contracts.thin_reference(name, ref):
        out.append("the reference only returns one library call: write the setup a user does")
    return out + ts_imports(name, ref)


def static(name: str, obj: dict, scope_files: list[str], scope_defs: list[str], outputs: list | None = None) -> dict:
    text, ref = obj.get("task", ""), obj.get("reference", "")
    N = graph.load(name)["nodes"]
    scope = [d for p in scope_files for d in defs_of(name)[p]] + [{**N[k], "id": k} for k in scope_defs if k in N]
    path_names = {d["name"] for d in scope if len(d["name"]) >= MIN_NAME}
    classes = {d["name"] for d in scope if d["kind"] == "class" and d["public"]}  # what a user constructs: may be named
    cases = []
    for c in obj.get("cases", []):
        try:
            cases.append(json.loads(c))
        except json.JSONDecodeError:
            cases.append(None)
    own = {k for v in cases + list(outputs or []) for k in keys(v)} | {x for v in cases for x in strings(v) if WORD.fullmatch(x)}
    hits = named(text, path_names, own) + [m.group(0) for m in PATH.finditer(text)]
    return {"named": [x for x in hits if x not in classes],
            "literal": literals(text, cases, outputs, ref) if outputs else [],
            "private": private(name, ref), "fake": fake(name, ref, scope_defs), "shape": shape(name, obj),
            "source": rules.source_use(ref), "replaces": rules.replaces(name, ref), "builtins": rules.builtins_overwritten(ref),
            "tricks": [m.replace("the program", "the reference").format(", ".join(f"`{x}`" for x in sorted(set(v))))
                       for m, v in rules.tricks(name, ref).items()],
            "names": named(text, repo_names(name), own)}  # names: recorded only


def static_problems(found: dict) -> list[str]:
    msg = {"named": "the task names {}: describe what the user does and observes, never the code that does it",
           "literal": "the task quotes {}, which the reference outputs: state what to compute, not its result",
           "private": "the reference uses {}, private to the repository: use what a user of the library uses",
           "fake": "the reference replaces the repository's own code with a stand-in ({}): run the real code, and stub only "
                   "an external service, with the repository's own test doubles",
           "source": rules.SOURCE_USE.replace("the program", "the reference"),
           "replaces": rules.REPLACES.replace("the program", "the reference"),
           "builtins": rules.BUILTINS.replace("the program", "the reference")}
    return ([msg[k].format(", ".join(f"`{x}`" for x in v)) for k, v in found.items() if k in msg and v]
            + found.get("tricks", []) + found.get("shape", []))


# ---- fairness: what reaches the output must be stated -----------------------------------------------------------------

@functools.cache
def repo_text(name: str) -> str:
    """All of the corpus's code, one string (a value found in it is the repository's, not the writer's)."""
    corpus = CORPORA[name]
    return "\n".join((corpus.repo / p).read_text(errors="replace") for p, n in graph.load(name)["nodes"].items()
                     if n["kind"] == "file")


def unstated(name: str, obj: dict, cases: list, outputs: list, cid: str = "") -> list[str]:
    """Problems with what the student could not know from the task: (a) a top-level output key the task never names;
    (b) a string the reference itself invents (not in any input, nowhere in the repository's code) that reaches an
    output but is not stated in the task (a fake row's name, a namespace, an id)."""
    task, ref = obj.get("task", "").lower(), obj.get("reference", "")
    words = lambda k: " ".join(re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", k)).lower()  # noqa: E731
    keys = sorted({k for o in outputs if isinstance(o, dict) for k in o if not k.startswith("__")})
    missing = [k for k in keys if k.lower() not in task and words(k) not in task]
    out_text, in_text, repo = json.dumps(outputs), json.dumps(cases), repo_text(name)
    invented = sorted({m.group(2) for m in QUOTED.finditer(ref)
                       if len(m.group(2)) >= 4 and re.search(r"[A-Za-z]{3}", m.group(2)) and m.group(2) not in keys
                       and json.dumps(m.group(2))[1:-1] in out_text and m.group(2) not in in_text
                       and m.group(2) not in repo and m.group(2).lower() not in task})
    seen = {k for i in contracts.shown(cid, cases, outputs) if isinstance(cases[i], dict) for k in cases[i]}
    in_keys = sorted({k for c in cases if isinstance(c, dict) for k in c} - seen)
    in_missing = [k for k in in_keys if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(k.lower())}(?![A-Za-z0-9_])", task)
                  and words(k) not in task]
    found = []
    if missing:
        found.append(f"the task does not say what solve returns: name each key of the result ({', '.join(missing)}) "
                     "and what it holds")
    if in_missing:
        found.append(f"the task does not say what the input may hold: name each input key ({', '.join(in_missing)}) "
                     "and what it means")
    if invented:
        found.append(f"the outputs contain values your reference makes up that the task does not state "
                     f"({', '.join(repr(x) for x in invented[:8])}): state each in the task, or take it from the input")
    return found


# ---- execution checks ----------------------------------------------------------------------------------------------

def instrument_ts(program: str) -> str:
    """Every catch clause of a TypeScript program first reports its exception (__bcCaught); line numbers unchanged."""
    src, edits = program.encode(), []
    for n in walk(ts_parser(".ts").parse(src).root_node):
        if n.type != "catch_clause":
            continue
        param, body = n.child_by_field_name("parameter"), n.child_by_field_name("body")
        if body is None or (param is not None and param.type != "identifier"):
            continue
        edits.append((body.start_byte + 1, f" __bcCaught({param.text.decode() if param is not None else '__bcE'});"))
        if param is None:
            edits.append((body.start_byte, "(__bcE) "))
    for at, text in sorted(edits, reverse=True):
        src = src[:at] + text.encode() + src[at:]
    return src.decode()


async def run_cases(name: str, reference: str, cases: list, env: dict | None = None) -> dict:
    nonce = secrets.token_hex(8)
    prog = (instrument_ts(reference) if CORPORA[name].lang == "ts" else reference) + contracts.harness(name, cases, nonce=nonce, frames=True)
    r = await run(name, prog, env=env)
    got = [json.loads(l.split(" ", 2)[2]) for l in r.out.splitlines() if l.startswith(f"BC_OUT {nonce} ")]
    frames = [json.loads(l.split(" ", 2)[2]) for l in r.out.splitlines() if l.startswith(f"BC_FRAME {nonce} ")]
    done = r.code == 0 and f"BC_COMPLETE {nonce}" in r.out and len(got) == len(cases)
    return {"outputs": got if done else None, "frames": frames, "exit": r.code, "tail": "" if done else r.text[-1500:]}


def place(name: str, path: str | None) -> str:
    """repo / program / outside for one frame's file."""
    if not path:
        return "outside"
    if path.endswith(("/program.py", "/.ho_program.ts")):
        return "program"
    repo, rel = str(CORPORA[name].repo.resolve()), None
    if path.startswith(repo + "/"):
        rel = path[len(repo) + 1:]
    elif m := re.search(rf"{re.escape(str(SCRATCH.resolve()))}/[^/]+/repo/(.+)$", path):  # a TypeScript run's mirror
        rel = m.group(1)
    elif m := re.search(rf"/mutants/{re.escape(name)}-[^/]+/{re.escape(name)}/(.+)$", path):
        rel = m.group(1)
    if rel is None or "node_modules" in rel.split("/"):
        return "outside"
    return "repo" if rel.split("/")[0] in CORPORA[name].roots else "outside"


TS_AT = re.compile(r"\(?((?:file://)?/[^():\s]+):\d+:\d+\)?$")


def origin(name: str, frame: list) -> dict:
    """Where one caught exception was raised: {innermost, via_repo} (via_repo: "repo" when any frame between the raise
    and the program's handler is in the repository)."""
    files = frame[3]
    if CORPORA[name].lang == "python":
        inner, places = files[-1] if files else None, [place(name, f) for f in files]  # handler first, innermost last
    else:
        paths = [m.group(1).removeprefix("file://") if (m := TS_AT.search(line)) else None for line in files]
        inner, places = (paths[0] if paths else None), [place(name, p) for p in paths]  # innermost first
    first = place(name, inner)
    return {"innermost": first, "via_repo": "repo" if "repo" in places else first}


def reported(out, frames: list) -> list[list]:
    """The caught exceptions a case's output reports: the harness's for a raised case; else those whose message (>= 8
    characters) appears in the output (less any a longer one contains); else the last whose type name appears."""
    if isinstance(out, dict) and set(out) == {"__raised__"}:
        return [f for f in frames if f[1] == out["__raised__"]][-1:]
    text = json.dumps(out, ensure_ascii=False)
    said = [f for f in frames if len(f[2]) >= MIN_LITERAL and (f[2] in text or json.dumps(f[2], ensure_ascii=False)[1:-1] in text)]
    said = [f for f in said if not any(f[2] != g[2] and f[2] in g[2] for g in said)]
    return said or [f for f in frames if re.search(rf"(?<![\w$]){re.escape(f[1])}(?![\w$])", text)][-1:]


async def execute(name: str, reference: str, cases: list, recorded: list | None = None) -> dict:
    labels = ["default", *ENVS]
    got = await asyncio.gather(run_cases(name, reference, cases), *(run_cases(name, reference, cases, e) for e in ENVS.values()))
    runs = dict(zip(labels, got))
    base = runs["default"]["outputs"]
    rep = {"exit": {k: r["exit"] for k, r in runs.items()}, "complete": {k: r["outputs"] is not None for k, r in runs.items()},
           "tail": {k: r["tail"] for k, r in runs.items() if r["tail"]}}
    if base is None:
        return rep
    canon = contracts.canon
    rep["drift"] = [i for i, o in enumerate(base) if recorded is not None and canon(o) != canon(recorded[i])]
    rep["changed"] = {k: [i for i, o in enumerate(base) if runs[k]["outputs"] is None or canon(o) != canon(runs[k]["outputs"][i])]
                      for k in ENVS}
    rep["inputs"] = cases
    rep["cases"] = [{"raised": isinstance(o, dict) and set(o) == {"__raised__"},
                     "errors": [{"type": f[1], "message": f[2][:200], **origin(name, f)}
                                for f in reported(o, [f for f in runs["default"]["frames"] if f[0] == i])]}
                    for i, o in enumerate(base)]
    rep["outputs"] = base
    return rep


def keep(rep: dict, rule: str = "via_repo") -> dict:
    """Drop cases whose output changed under a perturbed environment or that report an error raised outside the
    repository; keep the task with >= MIN_CASES cases and >= MIN_DISTINCT distinct outputs left."""
    if "cases" not in rep:
        return {"kept": False, "why": "the reference did not complete", "cases": []}
    env = set().union(*rep["changed"].values())
    foreign = {i for i, c in enumerate(rep["cases"]) if any(e[rule] != "repo" for e in c["errors"])}
    left = [i for i in range(len(rep["cases"])) if i not in env | foreign]
    distinct = len({contracts.canon(rep["outputs"][i]) for i in left})
    made = contracts.distinct([rep["inputs"][i] for i in left], [rep["outputs"][i] for i in left])
    ok = len(left) >= MIN_CASES and distinct >= contracts.MIN_DISTINCT and made >= contracts.MIN_MADE
    why = "" if ok else f"{len(left)} cases left ({len(env)} environment, {len(foreign - env)} foreign error), {distinct} distinct, {made} made by the library"
    return {"kept": ok, "why": why, "cases": left, "env": sorted(env), "foreign": sorted(foreign)}


# ---- validation by mutation -----------------------------------------------------------------------------------------

@functools.cache
def uses(name: str) -> dict:
    in_tests, in_code = catalog.use_weights(name)
    return {k: len(in_tests[k]) + len(in_code[k]) for k in set(in_tests) | set(in_code)}


def source_candidates(name: str, path_defs: list[str]) -> list[dict]:
    """The path's definitions, then their 2-hop cross() closure by use, at most CAP in all."""
    defs, _ = callgraph.call_graph(name)
    hop1 = set().union(*(callgraph.cross(name, d) for d in path_defs if d in defs))
    near = (hop1 | set().union(*(callgraph.cross(name, t) for t in hop1))) - set(path_defs)
    w, h = uses(name), lambda k: hashlib.sha256(f"src|{k}".encode()).hexdigest()
    order = list(dict.fromkeys(path_defs)) + sorted(near, key=lambda k: (-w.get(k, 0), h(k)))
    N, out = graph.load(name)["nodes"], []
    for k in order[:CAP]:
        if (d := defs.get(k) or N.get(k)) is not None:
            out.append({"id": k, "path": d["path"], "name": d["name"], "qual": d.get("qual", k.split("::")[-1]),
                        "start": d["start"], "end": d["end"]})
    return out


async def source_defs(name: str, reference: str, cases: list, outs: list, path_defs: list[str], key: str) -> dict:
    """The candidates some mutant of which changes the reference's run: what the contract depends on."""
    cands = source_candidates(name, path_defs)
    lab = await depends(name, reference + contracts.harness(name, cases, outs), cands, key, SOURCE_MUTANTS)
    src = [{k: d[k] for k in ("id", "path", "name", "qual", "start", "end")} for d in cands if lab["by"].get(d["id"], {}).get("depends")]
    return {"exit": lab["exit"], "candidates": len(cands), "source_defs": src,
            "source_units": sorted({units.unit_of(name, d["path"], d["start"]) for d in src} - {None})}


async def site_dependence(name: str, program: str, sites: list[dict], key: str) -> dict[str, bool]:
    """{path:line: whether a mutant within +-WINDOW lines of the catalog site changes the run}."""
    t0 = time.time()
    clean = await run(name, program)
    seconds, out = time.time() - t0, {}
    for s in sites:
        node = {"path": s["path"], "start": max(s["start"], s["line"] - WINDOW),
                "end": min(max(s["end"], s["line"]), s["line"] + WINDOW), "qual": s["qual"]}
        v = await verify(name, program, [node], f"{key}:{s['path']}:{s['line']}", seconds, SITE_MUTANTS) if clean.code == 0 else {"tried": []}
        out[f"{s['path']}:{s['line']}"] = clean.code == 0 and any(changed(t) for t in v["tried"])
    return out
