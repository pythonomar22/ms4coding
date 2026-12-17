"""Question-blind BM25 index of pinned, exam-visible source for the evidence pilot."""

import argparse
import sqlite3
import subprocess
import tempfile
from functools import cache
from pathlib import Path, PurePosixPath

from ..config import CODEBASE_DIR, CODEBASES, ROOT
from .usage_example_index import SKIP, git, tokens

OUT = ROOT / "runs/train/four-repo-evidence-pilot"
EXTENSIONS = {".ts", ".tsx", ".js", ".mjs", ".cjs", ".mts", ".jsx", ".py"}
VERSION = "bm25-lines-v1"


@cache
def lines(name, path):
    return (
        git(name, "show", CODEBASES[name].commit + ":" + path)
        .decode("utf-8", errors="replace")
        .splitlines()
    )


def build(name):
    root = OUT / name
    root.mkdir(exist_ok=True, parents=True)
    dest = root / "passages.sqlite"
    commit = CODEBASES[name].commit
    if dest.exists():
        with sqlite3.connect(dest) as db:
            if db.execute("select commit_id,version from manifest").fetchone() != (
                commit,
                VERSION,
            ):
                raise ValueError("Stale retrieval index")
        return
    listing = git(name, "ls-tree", "-r", "-z", commit)
    with tempfile.TemporaryDirectory(dir=root) as work:
        temp = Path(work) / "index.sqlite"
        with (
            sqlite3.connect(temp) as db,
            subprocess.Popen(
                ["git", "-C", str(CODEBASE_DIR / name), "cat-file", "--batch"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            ) as blobs,
        ):
            db.executescript(
                "create table manifest(commit_id,version);create table chunks(path text,lo integer,hi integer);create virtual table words using fts5(p,c,content='');"
            )
            db.execute("insert into manifest values(?,?)", (commit, VERSION))
            count = 0
            for item in listing.split(b"\0"):
                if not item:
                    continue
                info, path = item.decode().split("\t", 1)
                mode, kind, sha = info.split()
                parts = PurePosixPath(path)
                if (
                    not mode.startswith("100")
                    or kind != "blob"
                    or parts.suffix not in EXTENSIONS
                    or parts.parts[0] in CODEBASES[name].hidden
                    or SKIP.intersection(parts.parts)
                    or path.endswith(".d.ts")
                ):
                    continue
                blobs.stdin.write(sha.encode() + b"\n")
                blobs.stdin.flush()
                header = blobs.stdout.readline().split()
                if header[:2] != [sha.encode(), b"blob"]:
                    raise ValueError("Unexpected git object")
                body = blobs.stdout.read(int(header[2]))
                if blobs.stdout.read(1) != b"\n":
                    raise ValueError("Incomplete source blob")
                lines = body.decode("utf-8", errors="replace").splitlines()
                pterms = tokens(path)
                for start in range(0, len(lines), 28):
                    chunk = lines[start : start + 36]
                    words = tokens("\n".join(chunk))
                    if not words:
                        continue
                    idx = db.execute(
                        "insert into chunks values(?,?,?)",
                        (path, start + 1, start + len(chunk)),
                    ).lastrowid
                    db.execute(
                        "insert into words(rowid,p,c) values(?,?,?)",
                        (idx, pterms, words),
                    )
                    count += 1
            blobs.stdin.close()
            if blobs.wait() != 0:
                raise ValueError("git blob reader failed")
            db.commit()
        temp.replace(dest)
    print(name, count, "BM25 passages", flush=True)


def ranked(name, question, limit=32):
    query = " OR ".join(
        '"' + word + '"' for word in sorted(set(tokens(question).split()))
    )
    if not query:
        return []
    with sqlite3.connect(OUT / name / "passages.sqlite") as db:
        return db.execute(
            "select path,lo,hi from chunks join words on chunks.rowid=words.rowid where words match ? order by rank, chunks.rowid limit ?",
            (query, limit),
        ).fetchall()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", choices=CODEBASES)
    build(p.parse_args().repo)
