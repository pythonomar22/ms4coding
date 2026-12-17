"""Build a question-blind, source-pinned lexical index of short repository usage examples."""

import argparse
import ast
import hashlib
import re
import sqlite3
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

from ..config import CODEBASE_DIR, CODEBASES, ROOT
from ..practice import graph
from . import practice_memory
from ..train import dependence, render
from .opening_query import freeze

OUT = ROOT / "runs/usage-example-exam"
VERSION = 1
SKIP = {
    "vendor",
    "node_modules",
    "dist",
    "coverage",
    "snapshots",
    "__snapshots__",
    "fixtures",
    "test-fixtures",
    "third_party",
    "generated",
    "__pycache__",
    ".git",
}
EXCLUDE = re.compile(
    r"(?:exploit|vulnerab|(?:malicious|adversarial|crafted).payload|penetration|jailbreak|exfiltrat|shellcode|injection|privilege.escalat|path.traversal|symlink.escape|credential.theft|auth.bypass|malware|ransomware|sandbox.escape|attack.fixture|bypass.approval|weaponiz)",
    re.IGNORECASE,
)
TEST = re.compile(
    r"""^\s*(?:it|test)(?:\.(?:concurrent|only|serial))?\(\s*(?P<quote>["'`])(?P<title>[^\n]{2,500}?)(?P=quote)\s*,"""
)
JS_IMPORT = re.compile(
    r"""^\s*import\s+(?!type\s+)([^;'"\n]*(?:\{[^{};]{1,900}\}[^;'"\n]*)?)\s+from\s+['"]([^'"\n]+)['"]\s*;?""",
    re.MULTILINE,
)
STOP = {
    "a",
    "an",
    "the",
    "for",
    "to",
    "if",
    "in",
    "and",
    "or",
    "of",
    "with",
    "what",
    "how",
    "do",
    "i",
    "that",
    "this",
    "is",
    "it",
    "on",
    "be",
    "as",
    "at",
    "my",
    "me",
    "can",
    "would",
    "should",
    "we",
    "you",
    "your",
    "please",
    "from",
    "by",
    "there",
    "when",
    "where",
    "which",
    "who",
    "are",
    "into",
    "using",
    "use",
    "need",
    "want",
    "small",
    "program",
    "write",
    "give",
    "real",
    "repository",
    "code",
    "complete",
    "runnable",
    "example",
    "api",
    "instead",
    "each",
    "both",
    "then",
    "they",
    "so",
    "also",
    "all",
    "some",
    "without",
    "finally",
    "after",
    "before",
    "same",
    "while",
    "only",
    "return",
    "print",
}


def tokens(text):
    return " ".join(
        w for w in practice_memory.terms(text) if w not in STOP and len(w) > 1
    )


def git(n, *args, **kwargs):
    return subprocess.check_output(
        ["git", "-C", str(CODEBASE_DIR / n), *args], **kwargs
    )


def files(n):
    commit = CODEBASES[n].commit
    listing = git(n, "ls-tree", "-r", "-z", commit)
    chosen = []
    for line in listing.split(b"\0"):
        if not line:
            continue
        meta, path = line.split(b"\t", 1)
        mode, kind, sha = meta.decode().split()
        name = path.decode()
        p = PurePosixPath(name)
        if (
            kind == "blob"
            and mode.startswith("100")
            and graph.is_test_path(name)
            and p.suffix in (".py", ".ts", ".tsx", ".js", ".mjs", ".cjs", ".mts")
            and not SKIP.intersection(p.parts)
            and p.parts[0] not in CODEBASES[n].hidden
            and not EXCLUDE.search(name)
        ):
            chosen.append((name, sha))
    blobs = git(
        n,
        "cat-file",
        "--batch",
        input="".join(sha + "\n" for _, sha in chosen).encode(),
    )
    offset = 0
    for name, sha in chosen:
        end = blobs.index(b"\n", offset)
        digest, typ, size = blobs[offset:end].decode().split()
        length = int(size)
        if digest != sha or typ != "blob":
            raise ValueError("Git object mismatch")
        source = blobs[end + 1 : end + 1 + length]
        offset = end + length + 2
        if length <= 2_000_000:
            yield name, source.decode("utf-8", "replace")
    if offset != len(blobs):
        raise ValueError("Unconsumed git data")


def imports_and_cases(path, source, lines):
    if path.endswith(".py"):
        try:
            tree = ast.parse(source)
        except (ValueError, SyntaxError):
            return [], []
        imports = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                text = " ".join(
                    l.strip() for l in lines[node.lineno - 1 : node.end_lineno]
                )
                names = [v.asname or v.name.split(".")[0] for v in node.names]
                imports.append((names, text))
        cases = [
            (n.name, n.lineno, n.end_lineno)
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test_")
        ]
    else:
        imports = []
        for m in JS_IMPORT.finditer(source):
            if m[2] in ("vitest", "bun:test", "node:test", "jest", "@jest/globals"):
                continue
            names = re.findall(r"[A-Za-z_$][\w$]*", m[1])
            imports.append((names, " ".join(m[0].strip().splitlines())))
        starts = [
            (match["title"], i)
            for i, line in enumerate(lines, 1)
            if (match := TEST.match(line))
        ]
        cases = []
        for j, (title, i) in enumerate(starts):
            end = starts[j + 1][1] - 1 if j + 1 < len(starts) else len(lines)
            indent = len(lines[i - 1]) - len(lines[i - 1].lstrip())
            for k in range(i, min(end, i + 31)):
                if re.fullmatch(r"\s{" + str(indent) + r"}\}\s*\)\s*;?\s*", lines[k]):
                    end = k + 1
                    break
            cases.append((title, i, end))
    return imports, cases


def snippet(lines, lo, hi):
    used = []
    for line in lines[lo - 1 : min(hi, lo + 31)]:
        if len(line) > 1600:
            break
        if len(render.TOKENIZER.encode_ordinary("\n".join([*used, line]))) > 280:
            break
        used.append(line.rstrip())
    return "\n".join(used).rstrip()


def build(n):
    root = OUT / "index" / n
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "examples.sqlite"
    if dest.exists():
        with sqlite3.connect(dest) as db:
            info = db.execute("select commit_hash, version from meta").fetchone()
        if info != (CODEBASES[n].commit, VERSION):
            raise ValueError("Stale usage index")
        return
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp) / "examples.sqlite"
        with sqlite3.connect(temp) as db:
            db.execute("create table meta(commit_hash text,version integer)")
            db.execute("insert into meta values(?,?)", (CODEBASES[n].commit, VERSION))
            db.execute(
                "create table examples(id integer primary key, path text, line integer, title text, imports text, body text)"
            )
            db.execute("create virtual table terms using fts5(title, path, body)")
            counts = {}
            canonical = hashlib.sha256()
            for path, source in files(n):
                lines = source.splitlines()
                imports, cases = imports_and_cases(path, source, lines)
                for title, lo, hi in sorted(cases, key=lambda c: c[1]):
                    if EXCLUDE.search(title):
                        continue
                    body = snippet(lines, lo, hi)
                    if len(body.splitlines()) < 2 or EXCLUDE.search(body):
                        continue
                    words = set(re.findall(r"[\w$]+", body))
                    matches = [
                        t
                        for names, t in imports
                        if words.intersection(names)
                        and len(render.TOKENIZER.encode_ordinary(t)) <= 85
                        and not EXCLUDE.search(t)
                    ]
                    context = "\n".join(matches[:2])
                    row = (path, lo, title, context, body)
                    pk = db.execute(
                        "insert into examples(path,line,title,imports,body) values(?,?,?,?,?)",
                        row,
                    ).lastrowid
                    db.execute(
                        "insert into terms(rowid,title,path,body) values(?,?,?,?)",
                        (pk, tokens(title), tokens(path), tokens(body)),
                    )
                    counts[path] = counts.get(path, 0) + 1
                    for field in row:
                        canonical.update(str(field).encode() + b"\0")
        freeze(
            root / "manifest.json",
            {
                "commit": CODEBASES[n].commit,
                "version": VERSION,
                "examples": sum(counts.values()),
                "files": len(counts),
                "contents_sha256": canonical.hexdigest(),
                "storage": "SQLite FTS5 BM25, title=5 path=2 body=1",
            },
        )
        temp.replace(dest)
    print(n, len(counts), "files", sum(counts.values()), "examples", flush=True)


def retrieve(n, q):
    words = sorted(set(tokens(q).split()))
    if not words:
        return None, None
    with sqlite3.connect(OUT / "index" / n / "examples.sqlite") as db:
        row = db.execute(
            "select e.path,e.line,e.title,e.imports,e.body from terms join examples e on e.id=terms.rowid where terms match ? order by bm25(terms,5.0,2.0,1.0),e.path,e.line limit 1",
            (" OR ".join('"' + w + '"' for w in words),),
        ).fetchone()
    if row is None:
        return None, None
    path, line, title, imports, body = row
    note = (
        f"Repository usage example from {path}, line {line}.\n"
        + (imports + "\n" if imports else "")
        + body
    )
    return note, {
        "path": path,
        "line": line,
        "title": title,
        "sha256": dependence.digest(note),
        "tokens": len(render.TOKENIZER.encode_ordinary(note)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repository", choices=CODEBASES)
    build(p.parse_args().repository)
