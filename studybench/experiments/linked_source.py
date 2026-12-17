"""Select complete, statically linked application operations for multi-site studying."""

import argparse
import ast
import re
import subprocess
import textwrap
from collections import defaultdict
from pathlib import Path

from ..config import CODEBASES, MODEL, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from . import agreement, coverage_source, rule_dspy, rule_guides, source_notes
from ..train import render
from .explanation_pool import read
from .opening_query import freeze

OUT = ROOT / "runs/train/linked-source-study-v1"
REPOS = (*agreement.REPOS, "dspy")
OMIT = re.compile(
    r"\b(eval|exec|unlink|rmtree|pickle|importlib|requests|socket|subprocess|environ|password|permissions?|trust_boundary|login|encrypt|decrypt|spawn|ownership|owner_id|ownerId|sessionToken)\b|\b(db|tx)\.|\.write_(text|bytes)|writeFile|\.execute\(|localStorage\.remove|os\.system|private.?key|child_process|shell command|token.exfil|\b(makedirs|mkdir|openai|anthropic|api_client)\b|\.(write|save|send|emit)\(|localStorage\.set|\.messages\.create",
    re.IGNORECASE,
)
NAME = re.compile(
    r"__|^(save_|load_state|dump_state|resolve_name|_parse_type|.*\.(delete|remove|revoke|purge|reap|clear|reset|authorize|loadOwned))|release_hold|issue_ticket|claim_offer|saveVoiceSession|loadVoiceArchive|VoiceSession\.|ChannelChat\.pull|^run_presentation$",
    re.IGNORECASE,
)
AUTHOR = """Study the actual caller and the implementations it refers to below. Write a short reusable behavior note joining two source sites: explain when the caller takes this path, what the called operation does under a meaningful condition, and the observable outcome. Avoid narrating source structure, repeating names or giving generic advice. Do not invent missing steps or assume other callers behave identically. Also give a short natural lookup question about the product situation. Return JSON with note, question, root_quote and callee_quote. Each quote must be a separate verbatim 5–150-character fragment, one from the caller and one from a displayed callee. Keep the note under 180 tokens and the question under 65."""


def scope(n):
    paths = set(read(source_notes.OUT / n / "config.json")["paths"])
    if n == "dspy":
        paths.update(p for p, _ in rule_dspy.OPERATIONS.values())
    else:
        paths.update(coverage_source.files(n))
        paths.update(
            v["path"]
            for v in read(rule_guides.OUT / n / "study.json")["sources"].values()
        )
    return sorted(paths)


def py_imports(path, source, paths):
    imports = {}
    for stmt in ast.parse(source).body:
        if not isinstance(stmt, ast.ImportFrom) or not stmt.module:
            continue
        mod = stmt.module.replace(".", "/")
        if stmt.level:
            stem = Path(path).parent
            for _ in range(stmt.level - 1):
                stem = stem.parent
            possible = [str(stem / (mod + ".py")), str(stem / mod / "__init__.py")]
            resolved = [p for p in paths if p in possible]
        else:
            resolved = [
                p
                for p in paths
                if ("/" + p).endswith(("/" + mod + ".py", "/" + mod + "/__init__.py"))
            ]
        if len(resolved) == 1:
            for alias in stmt.names:
                imports[alias.asname or alias.name] = resolved[0] + "::" + alias.name
    return imports


def ts_imports(path, source, paths):
    imports = {}
    tree = graph.ts_parser(Path(path).suffix).parse(source.encode())
    for stmt in tree.root_node.named_children:
        if stmt.type != "import_statement":
            continue
        node = stmt.child_by_field_name("source")
        if node is None:
            continue
        spec = node.text.decode().strip("'\x22")
        if spec.startswith("@/") and path.startswith("app/"):
            base = "app/src/" + spec[2:]
            target = next(
                (
                    p
                    for p in (base + ".ts", base + ".tsx", base + "/index.ts")
                    if p in paths
                ),
                None,
            )
        else:
            target = graph.resolve_ts(path, spec, paths)
        if not target:
            continue
        for name in graph.descendants(stmt):
            if name.type != "import_specifier":
                continue
            src = name.child_by_field_name("name")
            alias = name.child_by_field_name("alias") or src
            if src is not None:
                imports[alias.text.decode()] = target + "::" + src.text.decode()
    return imports


def calls(site):
    src = site["excerpt"]
    if site["path"].endswith(".py"):
        root = ast.parse(textwrap.dedent(src)).body[0]
        todo = [root]
        found = set()
        while todo:
            node = todo.pop()
            if node is not root and isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name):
                    found.add((False, f.id))
                elif (
                    isinstance(f, ast.Attribute)
                    and isinstance(f.value, ast.Name)
                    and f.value.id in ("self", "cls")
                ):
                    found.add((True, f.attr))
            todo.extend(ast.iter_child_nodes(node))
        return found
    # Parse the original definition in a class wrapper if it is a method; only actual
    # call expressions count (names in comments, annotations, and declarations do not).
    wrapped = ("class Source {\n" + src + "\n}") if site["kind"] == "method" else src
    tree = graph.ts_parser(Path(site["path"]).suffix).parse(wrapped.encode())
    found = set()
    boundaries = {
        "function_declaration",
        "method_definition",
        "arrow_function",
        "function_expression",
    }
    owner = next(
        (node for node in graph.descendants(tree.root_node) if node.type in boundaries),
        None,
    )
    if owner is None:
        return found
    todo = [owner]
    while todo:
        call = todo.pop()
        if call != owner and call.type in boundaries:
            continue
        todo.extend(call.named_children)
        if call.type != "call_expression":
            continue
        fn = call.child_by_field_name("function")
        if fn is None:
            continue
        if fn.type == "identifier":
            found.add((False, fn.text.decode()))
        elif fn.type == "member_expression":
            obj = fn.child_by_field_name("object")
            prop = fn.child_by_field_name("property")
            if obj and prop and obj.text == b"this":
                found.add((True, prop.text.decode()))
    return found


def blocked_source(path, src, *, allow_literal_regex=False):
    if not allow_literal_regex or path.endswith(".py") or ".exec" not in src:
        return bool(OMIT.search(src))
    data = bytearray(src.encode())
    tree = graph.ts_parser(Path(path).suffix).parse(bytes(data))
    for call in graph.descendants(tree.root_node):
        if call.type != "call_expression":
            continue
        fn = call.child_by_field_name("function")
        if fn is None or fn.type != "member_expression":
            continue
        owner, prop = (
            fn.child_by_field_name("object"),
            fn.child_by_field_name("property"),
        )
        if (
            owner is not None
            and owner.type == "regex"
            and prop is not None
            and prop.text == b"exec"
        ):
            data[prop.start_byte : prop.end_byte] = b"test"
    return bool(OMIT.search(data.decode()))


def make(n, *, allow_literal_regex=False):
    repo = CORPORA[n].repo
    paths = scope(n)
    if not subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip().startswith(CODEBASES[n].commit) or subprocess.check_output(
        ["git", "diff", "HEAD", "--", *paths], cwd=repo
    ):
        raise ValueError("Source frame differs from the pinned checkout")
    sources = {p: (repo / p).read_text() for p in paths}
    imports = {}
    constants = {}
    defs = {}
    index = graph.Graph()
    parsers = {}
    frame = set(paths)
    for p, src in sources.items():
        if p.endswith(".py"):
            index.parse_python(p, src, {})
        else:
            index.parse_ts(p, src.encode(), frame, parsers)
        imports[p] = (py_imports if p.endswith(".py") else ts_imports)(
            p, src, set(paths)
        )
        constants[p] = coverage_source.contexts(
            "commerce" if p.endswith(".py") else "openbot", src, p
        )
    nodes = index.nodes
    if not frame.issubset(nodes):
        raise ValueError("Could not parse the complete registered file frame")
    for key, node in nodes.items():
        p = node["path"]
        if (
            p not in sources
            or node["kind"] not in ("function", "method")
            or graph.is_test_path(p)
            or p.endswith(("/memory.py", "/streaming.py", "/turn.py"))
        ):
            continue
        qual = node["qual"]
        if p.endswith("/routines/store.ts") and qual not in {
            "nextRunFor",
            "validInstruction",
            "nameThem",
        }:
            continue
        if p.endswith("/routines/sweep.ts") and qual != "minuteKey":
            continue
        if NAME.search(qual) or coverage_source.DROP_NAME.search(qual):
            continue
        lo, hi = node["start"], node["end"]
        src = "\n".join(sources[p].splitlines()[lo - 1 : hi])
        if (
            coverage_source.SKIP.search(src)
            or blocked_source(p, src, allow_literal_regex=allow_literal_regex)
            or not 15 <= len(render.TOKENIZER.encode_ordinary(src)) <= 2200
        ):
            continue
        if re.search(r"(?m)^\s*(pass|\.\.\.|raise NotImplementedError)\s*$", src):
            continue
        defs[key] = {
            "path": p,
            "qual": qual,
            "kind": node["kind"],
            "start": lo,
            "end": hi,
            "excerpt": src,
        }
    groups = defaultdict(list)
    for key, site in defs.items():
        p, qual = site["path"], site["qual"]
        hits = set()
        for method, name in calls(site):
            if method:
                parent = qual.rpartition(".")[0]
                target = p + "::" + parent + "." + name if parent else None
            else:
                target = imports[p].get(name, p + "::" + name)
            if target in defs and target != key:
                hits.add(target)
        if not hits:
            continue
        order = sorted(
            hits,
            key=lambda t: (
                defs[t]["path"] == p,
                agreement.seed("linked-callee-v1", n, key, t),
                t,
            ),
        )
        pack = [key]
        for t in order:
            # Avoid including the same nested source span twice.
            v = defs[t]
            if any(
                v["path"] == defs[d]["path"]
                and not (v["end"] < defs[d]["start"] or v["start"] > defs[d]["end"])
                for d in pack
            ):
                continue
            candidate = "\n\n".join(defs[d]["excerpt"] for d in [*pack, t])
            if len(render.TOKENIZER.encode_ordinary(candidate)) <= 3800:
                pack.append(t)
            if len(pack) == 3:
                break
        if len(pack) < 2:
            continue
        extra = []
        for d in pack:
            s = defs[d]
            words = set(re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", s["excerpt"]))
            for k, v in sorted(constants[s["path"]].items()):
                if (
                    k in words
                    and not OMIT.search(v)
                    and v not in extra
                    and len(render.TOKENIZER.encode_ordinary("\n\n".join([*extra, v])))
                    <= 500
                ):
                    extra.append(v)
        cross = sum(defs[t]["path"] != p for t in pack[1:])
        groups[p].append(
            (
                key,
                {
                    "caller": site,
                    "callees": {t: defs[t] for t in pack[1:]},
                    "constants": "\n\n".join(extra),
                    "cross_file": cross,
                },
            )
        )
    by_file = [
        sorted(
            groups[p],
            key=lambda e: (
                -bool(e[1]["cross_file"]),
                -len(e[1]["callees"]),
                -int(nodes[e[0]]["public"]),
                agreement.seed("linked-site-v1", n, e[0]),
                e[0],
            ),
        )
        for p in sorted(
            groups, key=lambda p: (agreement.seed("linked-file-v1", n, p), p)
        )
    ]
    selected = [
        v[i]
        for i in range(max(map(len, by_file), default=0))
        for v in by_file
        if i < len(v)
    ][:50]
    cfg = {
        "model": MODEL,
        "commit": CODEBASES[n].commit,
        "paths": paths,
        "prompt": AUTHOR,
        "eligible": sum(map(len, by_file)),
        "roots_by_file": {p: len(v) for p, v in groups.items()},
        "selected": dict(selected),
    }
    out = (
        OUT.with_name("linked-source-regex-preflight-v1")
        if allow_literal_regex
        else OUT
    )
    freeze(out / n / "config.json", cfg)
    print(
        n,
        cfg["eligible"],
        "eligible",
        len(selected),
        "selected",
        sum(bool(v["cross_file"]) for _, v in selected),
        "cross-file",
        flush=True,
    )


def display(v):
    parts = [v["caller"], *v["callees"].values()]
    body = "\n\n".join(
        s["path"] + " — " + s["qual"] + "\n" + s["excerpt"] for s in parts
    )
    if v["constants"]:
        body += "\n\nLocal constants:\n" + v["constants"]
    return body


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="*", default=REPOS)
    ap.add_argument("--allow-literal-regex", action="store_true")
    args = ap.parse_args()
    for n in args.repos:
        make(n, allow_literal_regex=args.allow_literal_regex)
