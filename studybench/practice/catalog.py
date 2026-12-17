"""The behaviour catalog: every decision in the source, found from the syntax tree and ranked by use, then probed by
the studied model and kept only when the interpreter confirms it.
  sites   every raise/throw, default parameter, None-or-empty branch, fallback, early return, ordering and module
          constant in a non-test source file, with its enclosing definition and use count. Deterministic.
  probe   per site in use order, the model reads the definition with the decision marked (and the kit) and writes the
          fact, a program driving the real code into the decision, and two questions (one naming the code, one from a
          user's side that cannot). The program is run; a failure goes back to the writer.
  mutate  a probe is `observed` when a mutant within WINDOW lines of the decision changes its run, `verified` when an
          assert catches it.
-> runs/practice/<codebase>/catalog/{sites,probes,verified}.jsonl
"""
import ast
import collections
import functools
import hashlib
import re
import time

from . import graph, kit, records, rules
from .contracts import program_problems, run_checked
from .corpus import CORPORA, header
from .graph import ts_parser
from .model import ask, call_log, writer
from .mutation import changed, verify

PER_DEF, WINDOW, MAX_CHARS, MUTANTS = 4, 2, 9_000, 8
EMPTY = re.compile(r"\b(None|null|undefined)\b|^\s*not\s|^!|\blen\(|\.length\b|\bisinstance\(|\btypeof\b|\bhasattr\(|\bin\b")
DECISION = {"raise": "raises or throws", "default": "sets a default parameter", "branch": "branches on a missing, empty or "
            "typed value", "fallback": "catches an error and falls back", "early": "returns or stops early",
            "order": "fixes an order", "constant": "fixes a constant value"}
WORD = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")

WRITE = """{header}

{kit}

The source of `{qual}` in `{path}` follows, after the file's imports. The line marked `>>>` {decision}.{reach}

```
{imports}

{source}
```

Write what a colleague must know about the marked line. Return JSON with:
- "fact": one or two sentences: which input or state reaches this line, and the outcome someone can observe (the value, the
  exception type and message, the side effect). Name the file and the definition. It says what the code does, never
  what a run of your program did, and every outcome it states is one the program asserts.
- "program": one complete {language} program, runnable offline from {where}. It imports the real code ({imports_how}){module}, replaces only
  external services (a language model, the network, a database, the clock), drives the real code into the marked line,
  prints what it observes, and checks that outcome with at least two assert statements on values the real code produced, so
  that changing the marked line would fail an assert. It must not re-implement the code. Every assert runs on every
  run: take the inputs from the code shown, never try guessed names, argument shapes, headers or option keys, and never
  put the checks in a branch that may not run. Construct every class of the repository for real, through its
  constructor, and stub only external services, each passed through the parameter or option the code actually reads.
  Assert the exact values the real code produced (the whole message or value, written as literals you know from the
  code, not a fragment or pattern of it), never only their type and never by calling the same code again. At most 40
  lines.
- "forward": a question from a developer who names this code: what exactly happens in that situation, and why. It ends by
  asking for a small runnable offline program that shows it.
- "situation": the same behaviour as a user of {lib} would ask about it, knowing the product but not its source: in
  the person's own words, the action they took (with every setting that changes the outcome, in their terms) and the
  result they saw (the exact message or value), then why it happens and a request for a small runnable offline
  program that shows it. No file, function, class, method, parameter, variable, setting or
  environment-variable name from this code, no code value, no code span, and no mention of code they have or have not
  read. When the line's effect is internal (nothing a user would see), the person is an operator or integrator of {lib}
  who observes it.

The program will be run offline after your reply; you will be shown any failure and asked to fix it, and "fact" must
agree with what the run shows."""
PROBE = {"type": "object", "required": ["fact", "program", "forward", "situation"],
         "properties": {k: {"type": "string"} for k in ("fact", "program", "forward", "situation")}}


def path(name: str, file: str):
    return CORPORA[name].out("catalog", file)


def python_sites(src: str) -> list[tuple]:
    tree, lines = ast.parse(src), src.splitlines()
    text = lambda n: lines[n.lineno - 1].strip()[:160]
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = n.args
            if a.defaults or a.kw_defaults:
                pos = (a.posonlyargs + a.args)[-len(a.defaults):] if a.defaults else []
                out.append((n.lineno, "default", ", ".join(ast.unparse(p) + "=" + ast.unparse(d) for p, d in zip(pos, a.defaults))[:160] or text(n)))
        elif isinstance(n, ast.Raise):
            out.append((n.lineno, "raise", text(n)))
        elif isinstance(n, ast.ExceptHandler):
            out.append((n.lineno, "fallback", text(n)))
        elif isinstance(n, ast.If):
            if any(isinstance(b, (ast.Return, ast.Raise)) for b in n.body[:2]):
                out.append((n.lineno, "early", text(n)))
            elif EMPTY.search(ast.unparse(n.test)):
                out.append((n.lineno, "branch", text(n)))
        elif isinstance(n, ast.BoolOp) and isinstance(n.op, ast.Or) and isinstance(n.values[-1], (ast.Constant, ast.List, ast.Dict)):
            out.append((n.lineno, "branch", text(n)))
        elif isinstance(n, ast.IfExp) and EMPTY.search(ast.unparse(n.test)):
            out.append((n.lineno, "branch", text(n)))
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("sorted", "sort"):
            out.append((n.lineno, "order", text(n)))
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.Set)) \
                and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets):
            out.append((n.lineno, "constant", text(n)))
    return out


def ts_sites(src: str, suffix: str) -> list[tuple]:
    lines, out = src.splitlines(), []
    stack = [ts_parser(suffix).parse(src.encode()).root_node]
    while stack:
        n = stack.pop()
        stack.extend(n.children)
        line = n.start_point[0] + 1
        text = lines[n.start_point[0]].strip()[:160] if n.start_point[0] < len(lines) else ""
        if n.type == "throw_statement":
            out.append((line, "raise", text))
        elif n.type == "catch_clause":
            out.append((line, "fallback", text))
        elif n.type in ("required_parameter", "optional_parameter") and n.child_by_field_name("value") is not None:
            out.append((line, "default", n.text.decode()[:160]))
        elif n.type == "if_statement":
            body = n.child_by_field_name("consequence")
            first = body.named_children[:2] if body is not None and body.type == "statement_block" else [body]
            if any(c is not None and c.type in ("return_statement", "throw_statement") for c in first):
                out.append((line, "early", text))
            elif EMPTY.search(n.child_by_field_name("condition").text.decode()):
                out.append((line, "branch", text))
        elif n.type == "binary_expression":
            op = n.child_by_field_name("operator")
            if op is not None and op.text.decode() in ("??", "||") and n.child_by_field_name("right").type in (
                    "string", "number", "true", "false", "array", "object", "null"):
                out.append((line, "branch", text))
        elif n.type == "ternary_expression" and EMPTY.search(n.child_by_field_name("condition").text.decode()):
            out.append((line, "branch", text))
        elif n.type == "call_expression" and n.child_by_field_name("function").text.decode().endswith((".sort", ".toSorted")):
            out.append((line, "order", text))
        elif n.type == "lexical_declaration" and n.parent is not None and n.parent.type in ("program", "export_statement"):
            d = n.named_children[0]
            nm, value = d.child_by_field_name("name"), d.child_by_field_name("value")
            if nm is not None and value is not None and nm.text.decode().isupper() and value.type in (
                    "number", "string", "array", "object", "true", "false", "as_expression", "binary_expression"):
                out.append((line, "constant", text))
    return out


def use_weights(name: str) -> tuple[dict, dict]:
    """Per definition: the test files that really import it, and the other non-test files that reference it."""
    G, repo = graph.load(name), CORPORA[name].repo
    N = G["nodes"]
    tests = {n["path"] for n in N.values() if n["test"]}
    names = {t: kit.imported(name, (repo / t).read_text(errors="replace")) for t in tests}
    in_tests, in_code = collections.defaultdict(set), collections.defaultdict(set)
    for src, dst, _ in G["edges"].get("refs", []):
        f = src.split("::")[0]
        if dst not in N or N[dst]["path"] == f:
            continue
        if f in names:
            if N[dst]["name"] in names[f]:
                in_tests[dst].add(f)
        elif f not in tests:
            in_code[dst].add(f)
    return in_tests, in_code


def sites(name: str) -> list[dict]:
    G, repo = graph.load(name), CORPORA[name].repo
    N = G["nodes"]
    defs = collections.defaultdict(list)
    for k, n in N.items():
        if not n["test"] and n["kind"] in ("class", "function", "method"):
            defs[n["path"]].append(k)
    in_tests, in_code = use_weights(name)
    use = lambda k: len(in_tests[k]) + len(in_code[k]) if k else 0
    rows, seen = [], set()
    for p in sorted({n["path"] for n in N.values() if not n["test"]}):
        src = (repo / p).read_text(errors="replace")
        try:
            found = python_sites(src) if p.endswith(".py") else ts_sites(src, p[p.rfind("."):])
        except SyntaxError:
            continue
        for line, kind, text in found:
            if (p, line, kind) in seen:
                continue
            seen.add((p, line, kind))
            owner = [k for k in defs[p] if N[k]["start"] <= line <= N[k]["end"]]
            k = max(owner, key=lambda k: N[k]["start"]) if owner else None  # the innermost definition
            cls = max((c for c in owner if N[c]["kind"] == "class"), key=lambda c: N[c]["start"], default=None)
            n = N[k] if k else None
            rows.append({"path": p, "line": line, "kind": kind, "text": text, "def": k, "qual": n["qual"] if n else None,
                         "start": n["start"] if n else line, "end": n["end"] if n else line,
                         "public": bool(n and n["public"]), "use": use(k) + (use(cls) if cls else 0)})
    records.write(path(name, "sites.jsonl"), rows)
    return rows


def rank(rows: list[dict]) -> list[dict]:
    """Use order: highest use first, at most PER_DEF sites per definition per pass, hash order within a tier."""
    h = lambda r: hashlib.sha256(f"cat|{r['path']}|{r['line']}|{r['kind']}".encode()).hexdigest()
    by_def = collections.defaultdict(list)
    for r in sorted(rows, key=h):
        by_def[r["def"] or r["path"]].append(r)
    tiers = [(i // PER_DEF, -r["use"], h(r), r) for rs in by_def.values() for i, r in enumerate(rs)]
    return [t[-1] for t in sorted(tiers, key=lambda t: t[:3])]


ECHO = re.compile(r"(never|not|n't) (seen|read|looked at) (this|the) code|what did (I|they) (do|send|see)|what I did was"
                  r"|what (they|I) observed", re.I)
CODE_WORDS = re.compile(r"\b(?:helper|function|method|boolean|true|false)s?\b", re.I)
VALUE = re.compile(r"\b(?:null|undefined|NaN)\b|\b(?:as|is|was|were|be|returns?|returned|got|gives|gave|to)\s+(?:None|True|False)\b")
CONSTANT = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")


def words(identifier: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", identifier)]


def leaks(question: str, names: set[str], constants: set[str] = frozenset()) -> list[str]:
    """The situation form may not name the code: code spans, file paths, capitalised, snake_case, hyphen-joined or
    called names of the file's definitions, the file's constants and environment variables, code values (None, null),
    or echoes of the prompt's own wording."""
    found = sorted(set(re.findall(r"`[^`]+`", question)))
    if re.search(r"[\w-]+/[\w./-]+|\b[\w-]+\.(py|ts|tsx|js)\b", question):
        found.append("a file path")
    for m in WORD.finditer(question):
        w = m.group()
        if w in names and (w != w.lower() or "_" in w or question[m.end():m.end() + 1] == "("):
            found.append(w)
    low = question.lower()
    found += sorted(n for n in names if len(words(n)) >= 2 and "-".join(words(n)) in low)
    found += sorted({c for c in CONSTANT.findall(question) if c in constants})
    found += [m.group(0) for m in VALUE.finditer(question)] + [m.group(0) for m in CODE_WORDS.finditer(question)]
    if ECHO.search(question):
        found.append("the prompt's wording")
    return found


def source_of(name: str, r: dict) -> tuple[str, str]:
    lines = (CORPORA[name].repo / r["path"]).read_text(errors="replace").splitlines()
    head = [ln for ln in lines[:80] if re.match(r"\s*(import|from)\b", ln)]
    lo, hi = r["start"] - 1, r["end"]
    if r["end"] - r["start"] > 160:  # a long definition: the part around the decision
        lo, hi = max(r["start"] - 1, r["line"] - 100), min(r["end"], r["line"] + 60)
    body = [(">>> " if i + 1 == r["line"] else "    ") + lines[i] for i in range(lo, hi)]
    return "\n".join(head)[:1500], "\n".join(body)[:MAX_CHARS]


@functools.cache
def top_level(name: str) -> dict[str, str]:
    """{definition: its outermost containing definition} (a method -> its class or factory function)."""
    G = graph.load(name)
    N, up = G["nodes"], {}
    for src, dst, _ in G["edges"].get("contains", []):
        if src in N and N[src]["kind"] != "file":
            up[dst] = src
    out = {}
    for d in N:
        t = d
        while t in up:
            t = up[t]
        out[d] = t
    return out


@functools.cache
def callers(name: str) -> dict[str, set[str]]:
    """{top-level definition: the top-level non-test functions and classes whose code references its name}."""
    G, top = graph.load(name), top_level(name)
    N, out = G["nodes"], collections.defaultdict(set)
    for src, dst, _ in G["edges"].get("refs", []):
        if src in N and dst in N and N[src]["kind"] in ("function", "method", "class") and not N[src]["test"] \
                and top.get(dst) == dst:  # only references to a top-level name: a method name resolves too loosely
            if (s := top.get(src, src)) != dst and N[s]["kind"] in ("function", "class"):
                out[dst].add(s)
    return out


def entry_points(name: str, def_id: str, k: int = 3, depth: int = 3) -> list[str]:
    """The nearest exported top-level functions and classes that reach an internal definition: its outermost owner,
    then, breadth first, the top-level definitions that reference it."""
    N, up, top = graph.load(name)["nodes"], callers(name), top_level(name)
    start = top.get(def_id, def_id)
    if N[start]["public"] and N[start]["kind"] in ("function", "class"):
        return [start]
    seen, frontier = {start}, [start]
    for _ in range(depth):
        found, nxt = [], []
        for d in frontier:
            for c in sorted(up.get(d, ())):
                if c not in seen:
                    seen.add(c)
                    (found if N[c]["public"] else nxt).append(c)
        if found:
            return found[:k]
        frontier = nxt
    return []


def reach(name: str, r: dict) -> str:
    """For a decision in an internal definition: how a program gets to it (code-derived)."""
    if r["public"] or not r["def"]:
        return ""
    N = graph.load(name)["nodes"]
    if eps := entry_points(name, r["def"]):
        via = ", ".join(f"`{N[e]['qual']}` ({N[e]['path']})" for e in eps)
        return f" `{r['qual']}` is internal (not exported): a program reaches it through {via}."
    return f" `{r['qual']}` is internal (not exported): reach it the way the repository's own code does."


def prompt(name: str, r: dict) -> str:
    c = CORPORA[name]
    imports, source = source_of(name, r)
    return WRITE.format(header=header(name), kit=kit.note(name), qual=r["qual"] or "this module", path=r["path"],
                        decision=DECISION[r["kind"]], reach=reach(name, r), imports=imports, source=source,
                        language=c.language, where=c.where, lib=c.title, imports_how=c.import_hint,
                        module=module_of(name, r["path"]))


def module_of(name: str, path: str) -> str:
    """Python: how a program names this file, from the directories the code is imported from (e.g. commerce's
    `examples/telecom/api/mock_merchant.py` is `telecom.api.mock_merchant`)."""
    if CORPORA[name].lang != "python":
        return ""
    names = sorted((m for m, p in rules.py_modules(name).items() if p == path), key=len)
    return f"; this file is the module `{names[0]}`" if names else ""


def todo_sites(name: str, limit: int = 0, order: str = "use") -> list[dict]:
    """The sites to probe: in use order (the full pass), or in hash order (an unbiased sample for a pilot)."""
    rows = [r for r in rank(records.read(path(name, "sites.jsonl"))) if not r["path"].endswith("__init__.py")]
    if order == "hash":
        rows.sort(key=lambda r: hashlib.sha256(f"sample|{r['path']}|{r['line']}|{r['kind']}".encode()).hexdigest())
    return rows[:limit] if limit else rows


async def probe(name: str, concurrency: int, limit: int = 0, dry_run: bool = False, order: str = "use"):
    log = path(name, "probes.jsonl")
    done = records.keys(log, lambda r: (r["path"], r["line"], r["kind"]))
    todo = [r for r in todo_sites(name, limit, order) if (r["path"], r["line"], r["kind"]) not in done]
    print(f"{name}: {len(todo)} sites to probe", flush=True)
    if dry_run:
        for r in todo[:1]:
            print(prompt(name, r))
        return
    names, constants = collections.defaultdict(set), {}
    for n in graph.load(name)["nodes"].values():
        if n["kind"] != "file" and len(n["name"]) >= 3:
            names[n["path"]].add(n["name"])
    for p in {r["path"] for r in todo}:
        constants[p] = set(CONSTANT.findall((CORPORA[name].repo / p).read_text(errors="replace")))
    llm, calls = writer(concurrency), call_log(CORPORA[name].out("calls.jsonl"), "catalog.probe")

    async def one(r):
        async def check(obj):
            found = program_problems(name, obj["program"])
            if bad := leaks(obj["situation"], names[r["path"]], constants[r["path"]]):
                found.append(f"the situation question names the code: {bad[:8]}")
            if found:
                return found
            code, text = await run_checked(name, obj["program"], coverage=True)
            return [] if code == 0 else [f"the program failed (exit {code}); the end of its output:\n{text[-1800:]}"]
        obj, problems = await ask(llm, prompt(name, r), PROBE, check, calls, f"{r['path']}:{r['line']}:{r['kind']}")
        records.append(log, {**r, **(obj or {}), "problems": problems})
        print(f"{r['path']}:{r['line']} {r['kind']}: {'ok' if not problems else 'failed: ' + problems[0][:110]!r}", flush=True)
    await records.each(todo, one, concurrency)


def decision_lines(name: str, r: dict) -> set[int]:
    """The lines that make the decision at a site: the marked line, its statement (when short), the condition of the
    `if` that controls it, or the whole handler of an except/catch. A probe is decisive when an assert of its program
    catches a mutant on one of these lines, not only on a neighbouring line (independent review, 2026-11-26)."""
    src, line = (CORPORA[name].repo / r["path"]).read_text(errors="replace"), r["line"]
    out = {line}
    span = lambda a, b: set(range(a, b + 1))  # noqa: E731
    if r["path"].endswith(".py"):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return out
        parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        found = [n for n in ast.walk(tree) if isinstance(n, (ast.stmt, ast.ExceptHandler)) and n.lineno <= line <= n.end_lineno]
        if not found:
            return out
        node = max(found, key=lambda n: (n.lineno, n.lineno - n.end_lineno))
        handler = node if isinstance(node, ast.ExceptHandler) else None
        while handler is None and node in parent and r["kind"] == "fallback":
            node = parent[node]
            handler = node if isinstance(node, ast.ExceptHandler) else None
        if handler is not None:
            return out | span(handler.lineno, handler.end_lineno)
        if isinstance(node, (ast.If, ast.While)) and node.lineno == line:  # the condition, and a short body (an exit)
            out |= span(node.test.lineno, node.test.end_lineno)
            if node.body and node.body[-1].end_lineno - node.body[0].lineno <= 2:
                out |= span(node.body[0].lineno, node.body[-1].end_lineno)
            return out
        if node.end_lineno - node.lineno <= 4:
            out |= span(node.lineno, node.end_lineno)
        if isinstance(p := parent.get(node), ast.If) and (node in p.body or node in p.orelse):
            out |= span(p.test.lineno, p.test.end_lineno)
        return out
    tree = ts_parser(r["path"][r["path"].rfind("."):]).parse(src.encode())
    kinds = lambda n: n.type.endswith("_statement") or n.type in ("catch_clause", "lexical_declaration", "variable_declaration")  # noqa: E731
    found = [n for n in graph.descendants(tree.root_node) if kinds(n) and n.start_point[0] + 1 <= line <= n.end_point[0] + 1]
    if not found:
        return out
    node = max(found, key=lambda n: (n.start_point[0], n.start_point[0] - n.end_point[0]))
    lines = lambda n: span(n.start_point[0] + 1, n.end_point[0] + 1)  # noqa: E731
    up = node
    while up is not None and up.type != "catch_clause" and r["kind"] == "fallback":
        up = up.parent
    if node.type == "catch_clause" or up is not None and up.type == "catch_clause":
        return out | lines(node if node.type == "catch_clause" else up)
    if node.type in ("if_statement", "while_statement") and node.start_point[0] + 1 == line:  # condition + short body
        out |= lines(node.child_by_field_name("condition"))
        body = node.child_by_field_name("consequence") or node.child_by_field_name("body")
        if body is not None and body.end_point[0] - body.start_point[0] <= 3:
            out |= lines(body)
        return out
    if node.end_point[0] - node.start_point[0] <= 4:
        out |= lines(node)
    p = node.parent
    if p is not None and p.type in ("statement_block", "else_clause"):
        p = p.parent if p.type == "statement_block" else p
        p = p.parent if p is not None and p.type == "else_clause" else p
    if p is not None and p.type == "if_statement":
        out |= lines(p.child_by_field_name("condition"))
    return out


async def mutate(name: str, concurrency: int):
    rows = [r for r in records.read(path(name, "probes.jsonl")) if not r["problems"]]
    log = path(name, "verified.jsonl")
    done = records.keys(log, lambda r: (r["path"], r["line"], r["kind"]))
    todo = [r for r in rows if (r["path"], r["line"], r["kind"]) not in done]
    print(f"{name}: {len(todo)} probes to mutate", flush=True)

    async def one(r):
        t0 = time.time()
        code, _ = await run_checked(name, r["program"])
        v = {"verified": False, "tried": [], "candidates": 0}
        decides = decision_lines(name, r)
        if code == 0:
            node = {"path": r["path"], "start": max(r["start"], min(decides) - WINDOW),
                    "end": min(max(r["end"], r["line"]), max(decides) + WINDOW), "qual": r["qual"]}
            v = await verify(name, r["program"], [node], f"cat:{r['path']}:{r['line']}", time.time() - t0, MUTANTS,
                             first=decides)
        moved = [t for t in v["tried"] if changed(t)]
        # decisive: an assert caught a mutant on the decision's lines, and no mutant that flips the decision left the
        # run passing: the program would not pass were the decision made the other way
        # flips: the condition negated (any kind), or for an early exit or raise, forced false (the exit never taken):
        # either leaving the run passing means the inputs that reach the decision do not depend on it
        flip = ("(not (", "(!(") + (("(False)", "(false)") if r["kind"] in ("early", "raise") else ())
        flips = [t for t in v["tried"] if t["line"] in decides and t["after"].startswith(flip)]
        decisive = any(t["at"] == "caught" and t["line"] in decides for t in v["tried"]) \
            and not any(t["at"] == "exit 0" for t in flips)
        records.append(log, {**r, "exit": code, "observed": bool(moved), "verified": v["verified"], "decisive": decisive,
                             "decision_lines": sorted(decides),
                             "candidates": v["candidates"], "tried": len(v["tried"]),
                             "kills": [{k: t[k] for k in ("line", "before", "after", "at")} for t in moved]})
        print(f"{r['path']}:{r['line']} {r['kind']}: exit {code} observed {bool(moved)} asserted {v['verified']} "
              f"decisive {decisive}", flush=True)
    await records.each(todo, one, concurrency)
