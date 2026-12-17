"""A typed code graph of one pinned codebase (Python via `ast`, TypeScript/TSX via tree-sitter).

Nodes: files, classes/types and functions/methods, each with path, qualified name, line span, public and test flags.
Edges: contains (file -> top-level def, class -> method), imports (file -> file, within the code roots), refs (the
enclosing def or file -> the definition of a name it uses), inherits (class -> base). References resolve by name
(Aider repo-map style): a used name links to its definitions, preferring files the user imports; a name defined in more
than MAX_DEFS places carries no location and is dropped. Derived from the code alone.
"""
import ast
import builtins
import json
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from .corpus import CORPORA

MAX_DEFS = 5
PY, TS = {".py"}, {".ts", ".tsx", ".mts", ".cts"}
SKIP_DIRS = {"node_modules", "dist", "build", ".git", "__pycache__", "vendor", "generated"}
# Builtin functions and builtin-type methods: `x.append(...)`, `arr.map(...)` almost always mean the builtin, so
# resolving them to a same-named repository method would invent edges.
BUILTIN_NAMES = set(dir(builtins)) | {n for t in (list, dict, str, set, tuple, bytes, int, float, object) for n in dir(t)} | {
    "map", "filter", "reduce", "forEach", "find", "findIndex", "some", "every", "includes", "indexOf", "push", "pop",
    "shift", "unshift", "slice", "splice", "concat", "join", "sort", "reverse", "flat", "flatMap", "keys", "values",
    "entries", "has", "get", "set", "delete", "clear", "add", "size", "length", "then", "catch", "finally", "resolve",
    "reject", "all", "allSettled", "race", "toString", "valueOf", "trim", "split", "replace", "replaceAll", "startsWith",
    "endsWith", "toLowerCase", "toUpperCase", "padStart", "padEnd", "match", "matchAll", "test", "exec", "stringify",
    "parse", "assign", "freeze", "fromEntries", "log", "warn", "error", "info", "debug", "now", "max", "min", "floor",
    "ceil", "round", "abs", "isArray", "from", "of", "apply", "call", "bind", "emit", "on", "off", "once", "toJSON", "at",
    "fill", "constructor"}
TS_DEF = {"function_declaration": "function", "generator_function_declaration": "function", "class_declaration": "class",
          "abstract_class_declaration": "class", "method_definition": "method", "interface_declaration": "type",
          "type_alias_declaration": "type", "enum_declaration": "type"}
TS_USE = {"identifier", "type_identifier", "property_identifier", "shorthand_property_identifier"}


def is_test_path(path: str) -> bool:
    p = path.lower()
    return bool(re.search(r"(^|/)(tests?|__tests__|test-utils|testing)(/|$)", p)
                or re.search(r"\.(test|spec|e2e)\.[cm]?tsx?$", p)
                or re.search(r"(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$", p))


def code_files(name: str) -> list[str]:
    """The code files of the corpus's own language only: a program of that language must be able to run them
    (commerce's React frontends, which have no tests, and OpenBot's one Python file are left out)."""
    corpus = CORPORA[name]
    own, out = PY if corpus.lang == "python" else TS, []
    for root in corpus.roots:
        for f in sorted((corpus.repo / root).rglob("*")):
            rel = f.relative_to(corpus.repo)
            if f.is_file() and not SKIP_DIRS & set(rel.parts) and f.suffix in own and not f.name.endswith(".d.ts"):
                out.append(rel.as_posix())
    return out


def ts_parser(suffix: str):
    import tree_sitter
    import tree_sitter_typescript as tst
    return tree_sitter.Parser(tree_sitter.Language(tst.language_tsx() if suffix == ".tsx" else tst.language_typescript()))


def descendants(n):
    stack = [n]
    while stack:
        x = stack.pop()
        yield x
        stack.extend(x.children)


def resolve_ts(path: str, spec: str, files: set[str]) -> str | None:
    """The repository file a relative TypeScript specifier names (extension and index files tried)."""
    if not spec.startswith("."):
        return None
    parts: list[str] = []
    for seg in (Path(path).parent / spec).as_posix().split("/"):
        if seg == "..":
            parts and parts.pop()
        elif seg != ".":
            parts.append(seg)
    base = "/".join(parts)
    stem = re.sub(r"\.(js|mjs|cjs|jsx)$", "", base)
    return next((c for c in [base, stem + ".ts", stem + ".tsx", stem + ".mts", stem + "/index.ts", stem + "/index.tsx"]
                 if c in files), None)


class Graph:
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.edges: dict[str, Counter] = defaultdict(Counter)
        self.uses: dict[str, Counter] = defaultdict(Counter)
        self.imports: dict[str, set[str]] = defaultdict(set)
        self.bases: dict[str, list[str]] = {}

    def add(self, nid, **attrs):
        self.nodes[nid] = attrs

    def parse_python(self, path: str, text: str, module_index: dict[str, str]):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return

        def record_uses(defn, nid):  # uses directly inside this def; nested defs record their own
            stack = list(ast.iter_child_nodes(defn))
            while stack:
                n = stack.pop()
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(n, ast.Name):
                    self.uses[nid][n.id] += 1
                elif isinstance(n, ast.Attribute):
                    self.uses[nid][n.attr] += 1
                stack.extend(ast.iter_child_nodes(n))

        def visit(node, parent_id, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    qual, cls = f"{prefix}{child.name}", isinstance(child, ast.ClassDef)
                    nid = f"{path}::{qual}"
                    kind = "class" if cls else ("method" if self.nodes[parent_id]["kind"] == "class" else "function")
                    dunder = child.name.startswith("__") and child.name.endswith("__")
                    self.add(nid, kind=kind, path=path, name=child.name, qual=qual, start=child.lineno, end=child.end_lineno,
                             public=not child.name.startswith("_") or dunder)
                    self.edges["contains"][(parent_id, nid)] += 1
                    if cls:
                        self.bases[nid] = [b.id if isinstance(b, ast.Name) else b.attr for b in child.bases
                                           if isinstance(b, (ast.Name, ast.Attribute))]
                    record_uses(child, nid)
                    visit(child, nid, qual + ".")
                else:
                    visit(child, parent_id, prefix)

        self.add(path, kind="file", path=path, name=Path(path).name, qual=path, start=1, end=text.count("\n") + 1, public=True)
        for n in tree.body:  # module-level uses
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for m in ast.walk(n):
                    if isinstance(m, ast.Name):
                        self.uses[path][m.id] += 1
                    elif isinstance(m, ast.Attribute):
                        self.uses[path][m.attr] += 1
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    pkg = Path(path).parent.as_posix().replace("/", ".").split(".")
                    pkg = pkg[: len(pkg) - (n.level - 1)] if n.level > 1 else pkg
                    base = ".".join(pkg + ([base] if base else []))
                mods = [base] + [f"{base}.{a.name}" for a in n.names]
                for a in n.names:
                    self.uses[path][a.name] += 1
            self.imports[path] |= {module_index[m] for m in mods if m in module_index}
        visit(tree, path, "")

    def parse_ts(self, path: str, data: bytes, files: set[str], parsers: dict):
        tree = parsers.setdefault(Path(path).suffix, ts_parser(Path(path).suffix)).parse(data)
        text = lambda n: data[n.start_byte:n.end_byte].decode("utf-8", "replace")  # noqa: E731
        self.add(path, kind="file", path=path, name=Path(path).name, qual=path, start=1, end=data.count(b"\n") + 1, public=True)

        def walk(n, owner, prefix, exported):
            kind, nid = TS_DEF.get(n.type), None
            if n.type == "variable_declarator":  # const f = () => ... / function expression / class expression
                value = n.child_by_field_name("value")
                if value is not None and value.type in {"arrow_function", "function_expression", "function", "class"}:
                    kind = "class" if value.type == "class" else "function"
            if kind and (name_node := n.child_by_field_name("name")) is not None:
                name = text(name_node)
                qual = f"{prefix}{name}"
                nid = f"{path}::{qual}"
                # public: reachable by a user, i.e. exported (a method: its owner is exported, and it is not private)
                self.add(nid, kind=kind, path=path, name=name, qual=qual, start=n.start_point[0] + 1, end=n.end_point[0] + 1,
                         public=exported and not (kind == "method" and name.startswith(("#", "_"))))
                self.edges["contains"][(owner, nid)] += 1
                if kind == "class":
                    self.bases[nid] = [text(i) for h in n.children if h.type == "class_heritage" for i in descendants(h)
                                       if i.type in {"identifier", "type_identifier"}]
                owner, prefix = nid, qual + "."
            is_def_name = nid is None and n.parent is not None and TS_DEF.get(n.parent.type) and n.parent.child_by_field_name("name") == n
            if n.type in TS_USE and not is_def_name:
                self.uses[owner][text(n)] += 1
            if n.type == "export_statement" and n.child_by_field_name("source") is None:  # `export { a, b as c }`
                listed.update(text(x.child_by_field_name("name")) for x in descendants(n)
                              if x.type == "export_specifier" and x.child_by_field_name("name") is not None)
            if n.type in {"import_statement", "export_statement"} and (src := n.child_by_field_name("source")) is not None:
                if target := resolve_ts(path, text(src).strip("'\"`"), files):
                    self.imports[path].add(target)
            if n.type == "call_expression":  # dynamic import("./x")
                fn, args = n.child_by_field_name("function"), n.child_by_field_name("arguments")
                if fn is not None and fn.type == "import" and args is not None and args.named_child_count:
                    if target := resolve_ts(path, text(args.named_children[0]).strip("'\"`"), files):
                        self.imports[path].add(target)
            for c in n.children:
                walk(c, owner, prefix, exported or n.type == "export_statement")

        listed: set[str] = set()
        walk(tree.root_node, path, "", False)
        for nid, a in self.nodes.items():
            if a["path"] == path and a["qual"] in listed:  # a top-level definition exported by an export list
                a["public"] = True


def build(name: str, files: list[str] | None = None) -> dict:
    corpus = CORPORA[name]
    if files is None:
        files = code_files(name)
    module_index = {}
    for f in files:
        if f.endswith(".py"):
            mod = f[:-3].replace("/", ".")
            module_index[mod] = f
            if mod.endswith(".__init__"):
                module_index[mod.removesuffix(".__init__")] = f
    g, parsers = Graph(), {}
    for f in files:
        raw = (corpus.repo / f).read_bytes()
        if f.endswith(".py"):
            g.parse_python(f, raw.decode("utf-8", "replace"), module_index)
        else:
            g.parse_ts(f, raw, set(files), parsers)
    for src, targets in g.imports.items():
        for dst in sorted(targets):
            g.edges["imports"][(src, dst)] += 1
    by_name = defaultdict(list)
    for nid, a in g.nodes.items():
        if a["kind"] != "file":
            by_name[a["name"]].append(nid)
    for user, names in g.uses.items():
        near = g.imports.get(g.nodes[user]["path"], set()) | {g.nodes[user]["path"]}
        for used, count in names.items():
            defs = [d for d in by_name.get(used, ()) if d != user]
            if not defs or used.startswith("__") or used in BUILTIN_NAMES:
                continue
            local = [d for d in defs if g.nodes[d]["path"] in near]
            targets = local or (defs if len(defs) <= MAX_DEFS else [])
            for d in targets:
                g.edges["refs"][(user, d)] += count / len(targets)
    for cls, bases in g.bases.items():
        for b in bases:
            for d in by_name.get(b, ()):
                if g.nodes[d]["kind"] in {"class", "type"} and d != cls:
                    g.edges["inherits"][(cls, d)] += 1
    for a in g.nodes.values():
        a["test"] = is_test_path(a["path"])
    return {"codebase": name, "nodes": g.nodes, "edges": {k: [[s, t, w] for (s, t), w in c.items()] for k, c in g.edges.items()}}


def write(name: str) -> dict:
    graph = build(name)
    CORPORA[name].out("graph.json").write_text(json.dumps(graph))
    load.cache_clear()
    return graph


@cache
def load(name: str) -> dict:
    return json.loads(CORPORA[name].out("graph.json").read_text())
