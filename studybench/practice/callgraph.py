"""The call graph over the definitions that lie wholly inside one unit, for multi-file practice tasks.

A definition uses a name in value position (Python: loaded names and called attributes; TypeScript: identifiers outside
type positions and called members); the use links to that name's definitions in the user's own file or a file it
imports, when there are at most MAX_TARGETS of them. `cross(d)`: the definitions in other files that d reaches directly
or through definitions of its own unit.
"""
import ast
import collections
import os
import re
from functools import cache

from . import units as U
from .corpus import CORPORA
from .graph import BUILTIN_NAMES, descendants, ts_parser

MAX_TARGETS = 2
TS_TYPE_POS = {"type_annotation", "type_arguments", "type_parameters", "type_alias_declaration", "interface_declaration",
               "implements_clause", "type_predicate_annotation", "opt_type_annotation", "asserts_annotation"}
TS_DEFS = {"function_declaration", "generator_function_declaration", "class_declaration", "abstract_class_declaration",
           "method_definition", "enum_declaration"}
TS_BINDING = {"variable_declarator": "name", "required_parameter": "pattern", "optional_parameter": "pattern",
              "arrow_function": "parameter", "catch_clause": "parameter", "for_in_statement": "left"}


def py_defs(path: str, text: str) -> list[dict]:
    """Every def / class (any depth) with the names its own body uses as values, less its locals; nested defs record
    their own; annotations, imports and `if TYPE_CHECKING:` blocks are skipped."""
    out = []

    def scan(nodes):
        c, local, stack = collections.Counter(), set(), list(nodes)
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            if isinstance(n, ast.If) and "TYPE_CHECKING" in ast.unparse(n.test):
                stack.extend(n.orelse)
                continue
            if isinstance(n, ast.AnnAssign):
                stack.extend(x for x in (n.target, n.value) if x is not None)
                continue
            if isinstance(n, ast.arguments):
                local |= {x.arg for x in [*n.posonlyargs, *n.args, *n.kwonlyargs, n.vararg, n.kwarg] if x is not None}
                stack.extend(d for d in n.defaults + n.kw_defaults if d is not None)
                continue
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):  # `obj.m(...)` counts; `obj.field` is data
                c[n.func.attr] += 1
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                c[n.id] += 1
            elif isinstance(n, ast.Name):
                local.add(n.id)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                local.add(n.name)
            stack.extend(ast.iter_child_nodes(n))
        return c, local

    def visit(node, prefix, outer, in_fn):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                cls = isinstance(ch, ast.ClassDef)
                c, local = scan(ch.decorator_list + ([*ch.bases, *ch.keywords] if cls else [ch.args]) + ch.body)
                out.append({"id": f"{path}::{prefix}{ch.name}", "path": path, "name": ch.name, "start": ch.lineno,
                            "end": ch.end_lineno, "private": in_fn or ch.name.startswith("_") and not ch.name.endswith("__"),
                            "uses": {n: k for n, k in c.items() if n not in local | outer}})
                visit(ch, f"{prefix}{ch.name}.", outer if cls else outer | local, in_fn or not cls)
            else:
                visit(ch, prefix, outer, in_fn)
    visit(ast.parse(text), "", frozenset(), False)
    return out


def ts_defs(path: str, data: bytes, parser) -> list[dict]:
    """Every function / class / method / enum and module-level `const x = ...` (any depth) with the names its subtree
    uses as values, less its locals; nested definitions record their own."""
    text = lambda n: data[n.start_byte:n.end_byte].decode("utf-8", "replace")  # noqa: E731
    out = []

    def is_def(n):
        if n.type in TS_DEFS:
            return n.child_by_field_name("name")
        if n.type == "variable_declarator" and n.child_by_field_name("value") is not None:
            value, name, decl = n.child_by_field_name("value"), n.child_by_field_name("name"), n.parent
            module = decl is not None and decl.parent is not None and (
                decl.parent.type == "program" or decl.parent.type == "export_statement" and decl.parent.parent.type == "program")
            fn = value.type in ("arrow_function", "function_expression", "function", "generator_function", "class")
            return name if name is not None and name.type == "identifier" and (module or fn) else None
        return None

    def scan(root):
        c, local, stack = collections.Counter(), set(), list(root.children)
        while stack:
            n = stack.pop()
            if n.type in TS_TYPE_POS or n.type in ("import_statement", "comment") or is_def(n) is not None:
                continue
            if n.type in TS_BINDING and (b := n.child_by_field_name(TS_BINDING[n.type])) is not None:
                local |= {text(x) for x in descendants(b) if x.type in ("identifier", "shorthand_property_identifier_pattern")}
            par = n.parent
            called = par is not None and par.type == "member_expression" and par.child_by_field_name("property") == n \
                and par.parent is not None and (par.parent.type == "call_expression" and par.parent.child_by_field_name(
                    "function") == par or par.parent.type == "new_expression" and par.parent.child_by_field_name("constructor") == par)
            if n.type in ("identifier", "shorthand_property_identifier") or n.type == "property_identifier" and called:
                c[(n.type == "property_identifier", text(n))] += 1
            stack.extend(n.children)
        return c, local

    root = parser.parse(data).root_node
    listed = {text(x.child_by_field_name("name")) for x in descendants(root)  # `export { a, b as c }`
              if x.type == "export_specifier" and x.child_by_field_name("name") is not None}

    def private(n, name, in_fn):
        if n.type == "method_definition":
            return name.type == "private_property_identifier" or any(
                ch.type == "accessibility_modifier" and text(ch) == "private" for ch in n.children)
        if in_fn:
            return True
        holder = n.parent if n.type == "variable_declarator" else n
        top = holder is not None and holder.parent is not None and holder.parent.type in ("program", "export_statement")
        return top and holder.parent.type != "export_statement" and text(name) not in listed

    def walk(n, prefix, outer, in_fn):
        name = is_def(n)
        if name is not None:
            c, local = scan(n)
            used = collections.Counter()
            for (member, w), k in c.items():
                if member or w not in local | outer:
                    used[w] += k
            out.append({"id": f"{path}::{prefix}{text(name)}", "path": path, "name": text(name), "start": n.start_point[0] + 1,
                        "end": n.end_point[0] + 1, "private": private(n, name, in_fn), "uses": dict(used)})
            prefix, outer = f"{prefix}{text(name)}.", outer | local
            in_fn = in_fn or n.type not in ("class_declaration", "abstract_class_declaration", "enum_declaration")
        for ch in n.children:
            walk(ch, prefix, outer, in_fn)
    walk(root, "", frozenset(), False)
    return out


def import_targets(path: str, src: str, files: set, dirs: set, suffix: dict) -> set[str]:
    """The repository files one file imports. A relative specifier resolves against the file's directory; any other
    resolves by path suffix to the candidate nearest the file, and only if first-party (a Python module whose first
    segment is a repository directory, a TypeScript `@/x` or `~/x` alias). `from m import n` also counts `m/n.py`."""
    here = path.split("/")[:-1]
    near = lambda c: next((i for i, (x, y) in enumerate(zip(c.split("/")[:-1], here)) if x != y), min(len(c.split("/")) - 1, len(here)))
    hits = set()

    def add(cands, exact):
        for c in cands:
            found = ([c] if c in files else []) if exact else sorted(suffix.get(c, []))
            if found:
                if (t := max(found, key=near)) != path:
                    hits.add(t)
                return
    if path.endswith(".py"):
        for m in re.finditer(r"^[ \t]*from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", src, re.M):
            dots, mod = m.group(1), m.group(2)
            names = [w[0] for n in m.group(3).strip("()").split(",") if (w := n.split()) and w[0].isidentifier()]
            if dots:
                base = os.path.dirname(path)
                for _ in range(len(dots) - 1):
                    base = os.path.dirname(base)
                stem = (base + "/" + mod.replace(".", "/")).strip("/") if mod else base
            elif mod.split(".")[0] in dirs:
                stem = mod.replace(".", "/")
            else:
                continue
            add([stem + ".py", stem + "/__init__.py"], exact=bool(dots))
            for n in names:
                add([f"{stem}/{n}.py"], exact=bool(dots))
        for m in re.finditer(r"^[ \t]*import[ \t]+([\w.]+)", src, re.M):
            if m.group(1).split(".")[0] in dirs:
                add([m.group(1).replace(".", "/") + ".py", m.group(1).replace(".", "/") + "/__init__.py"], exact=False)
        return hits
    for m in re.finditer(r"from\s+[\"']([^\"']+)[\"']", src):
        spec = m.group(1)
        if spec.startswith("."):
            rel, exact = os.path.normpath(os.path.join(os.path.dirname(path), spec)), True
        elif spec[:2] in ("@/", "~/"):
            rel, exact = spec[2:], False
        else:
            continue
        base = rel.removesuffix(".js")
        add([rel, base + ".ts", base + ".tsx", base + "/index.ts", base + "/index.tsx"], exact)
    return hits


@cache
def call_graph(name: str) -> tuple[dict, dict]:
    """(defs, edges): every definition lying wholly inside one unit, with its unit; {def: {def: uses}}."""
    repo = CORPORA[name].repo
    by_path = collections.defaultdict(list)
    for u in U.load(name):
        by_path[u["path"]].append(u)
    files = set(by_path)
    dirs = {d for p in files for d in p.split("/")[:-1]}
    suffix = collections.defaultdict(list)
    for p in files:
        parts = p.split("/")
        for i in range(len(parts)):
            suffix["/".join(parts[i:])].append(p)
    parsers = {".ts": ts_parser(".ts"), ".tsx": ts_parser(".tsx")}
    defs, imports = {}, {}
    for p, us in by_path.items():
        raw = (repo / p).read_bytes()
        try:
            found = py_defs(p, raw.decode("utf-8", "replace")) if p.endswith(".py") else ts_defs(p, raw, parsers.get(p[p.rfind("."):], parsers[".ts"]))
        except SyntaxError:
            found = []
        for d in found:
            unit = next((u for u in us if u["lines"][0] <= d["start"] <= u["lines"][1]), None)
            if unit and d["end"] <= unit["lines"][1]:  # a definition the writer sees end to end
                defs[d["id"]] = {**d, "unit": unit["id"]}
        imports[p] = import_targets(p, raw.decode("utf-8", "replace"), files, dirs, suffix) | {p}
    named = collections.defaultdict(list)
    for d in defs.values():
        named[(d["path"], d["name"])].append(d["id"])
    edges = {}
    for d in defs.values():
        out = collections.Counter()
        for n, k in d["uses"].items():
            if n in BUILTIN_NAMES or n.startswith("__"):
                continue
            ts = [t for f in imports[d["path"]] for t in named.get((f, n), ()) if t != d["id"] and not d["id"].startswith(t + ".")]
            ts = [t for t in ts if defs[t]["path"] == d["path"]] or ts  # the user's own file shadows imports
            if 0 < len(ts) <= MAX_TARGETS:
                out.update({t: k for t in ts})
        edges[d["id"]] = dict(out)
    return defs, edges


@cache
def cross(name: str, d: str) -> frozenset:
    """Definitions in other files that d reaches directly or through definitions of its own unit."""
    defs, edges = call_graph(name)
    seen, stack, out = {d}, [d], set()
    while stack:
        x = stack.pop()
        for t in edges.get(x, {}):
            if defs[t]["path"] != defs[d]["path"]:
                out.add(t)
            elif defs[t]["unit"] == defs[d]["unit"] and t not in seen:
                seen.add(t)
                stack.append(t)
    return frozenset(out)
