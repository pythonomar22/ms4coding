"""The symbol index: every public definition of a codebase, where it is, how it opens and how a program imports it.

usage: python -m studybench.train.study_index <codebase> [--units N]
-> runs/study/<codebase>/index.jsonl: {"qual", "name", "kind", "path", "start", "end", "header", "import"}

No model writes any of it: the definitions are the code graph's (practice/graph.py), outside the tests; `header` is
the source as written (a function's or method's lines up to the end of its signature, a class's or type's first
lines); `import` is the line a program at the repository root imports a top-level definition with, kept only if
running it works (one sandbox run per file lists what the module really exports; a TypeScript type is erased at run
time, so its line rests on the `export` the graph saw).
Why: asked closed book where a name is defined, a studied adapter named the right file for 75% of the names its
notes are about and 28% of the rest, and the commonest reason its answers' programs do not run is an import of a
real name from the wrong module (NOTES.md, 2026-11-29). study_set (`--sources ...,index`) turns each row into a
short example: where is it, how does it open, how is it imported.
`--units N`: only the files of the N most-referenced units (a codebase too large to index whole).
"""
import argparse
import asyncio
import json
import re

from ..practice import contracts, graph, units
from ..practice.corpus import CORPORA
from . import study_notes

HEAD = 12        # lines of a class or type that are its header
SIGNATURE = 8    # the most lines a function's signature is followed for
OPENS = {"python": re.compile(r":\s*(#.*)?$"), "ts": re.compile(r"(\{|=>|;)\s*(//.*)?$")}
EXPORTS = {
    "python": "import importlib, json\ntry:\n    m = importlib.import_module({module!r})\n"
              "    print(json.dumps([n for n in {names!r} if hasattr(m, n)]))\nexcept Exception:\n    print('[]')\n",
    "ts": "let names: string[] = [];\ntry {{ names = Object.keys(await import({module})); }} catch {{}}\n"
          "console.log(JSON.stringify(names));\n",
}


def header(name: str, d: dict) -> str:
    """The definition's opening lines as written."""
    lines = units.lines_of(name, d["path"])[d["start"] - 1:d["end"]]
    if d["kind"] in ("class", "type"):
        return "\n".join(lines[:HEAD]).rstrip()
    depth, kept = 0, []
    for line in lines[:SIGNATURE]:
        kept.append(line)
        depth += sum(line.count(c) for c in "([") - sum(line.count(c) for c in ")]")
        if depth <= 0 and OPENS[CORPORA[name].lang].search(line):
            break
    return "\n".join(kept).rstrip()


def module(name: str, path: str) -> str:
    """What a program at the repository root imports the file as: a Python file's dotted name from its outermost
    package (the directories that hold an __init__.py), a TypeScript file's relative path without its extension."""
    if CORPORA[name].lang == "ts":
        return "./" + re.sub(r"\.(ts|tsx|mts|js|mjs)$", "", path)
    parts = path[:-3].split("/")
    first = len(parts) - 1
    while first > 0 and (CORPORA[name].repo.joinpath(*parts[:first], "__init__.py")).exists():
        first -= 1
    return ".".join(p for p in parts[first:] if p != "__init__")


def import_line(name: str, mod: str, names: list[str]) -> str:
    if CORPORA[name].lang == "ts":
        return f'import {{ {", ".join(names)} }} from "{mod}";'
    return f"from {mod} import {', '.join(names)}"


async def exported(name: str, path: str, names: list[str], gate: asyncio.Semaphore) -> set[str]:
    """Which of the file's top-level names a program can really import from it (one run in the practice sandbox)."""
    lang, mod = CORPORA[name].lang, module(name, path)
    program = EXPORTS[lang].format(module=mod if lang == "python" else json.dumps(mod), names=names)
    async with gate:
        code, printed = await contracts.run_checked(name, program, stdout_only=True)
    try:
        return set(json.loads(printed.strip().splitlines()[-1])) if code == 0 else set()
    except (ValueError, IndexError):
        return set()


async def main(a) -> None:
    name = a.codebase
    files = {u["path"] for u in study_notes.ordered(name)[:a.units]} if a.units else None
    nodes = [n for n in graph.load(name)["nodes"].values() if n["kind"] != "file" and n["public"] and not n["test"]
             and (files is None or n["path"] in files)]
    top: dict[str, list[str]] = {}
    for n in nodes:
        if n["kind"] != "method":
            top.setdefault(n["path"], []).append(n["name"])
    gate = asyncio.Semaphore(a.concurrency)
    found = dict(zip(top, await asyncio.gather(*(exported(name, p, ns, gate) for p, ns in top.items()))))
    rows = []
    for n in sorted(nodes, key=lambda n: (n["path"], n["start"])):
        can = n["kind"] != "method" and (n["name"] in found[n["path"]] or (n["kind"] == "type" and bool(found[n["path"]])))
        rows.append({k: n[k] for k in ("qual", "name", "kind", "path", "start", "end")} | {
            "header": header(name, n), "import": import_line(name, module(name, n["path"]), [n["name"]]) if can else ""})
    out = study_notes.OUT / name / "index.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[{name}] index: {len(rows)} definitions in {len({r['path'] for r in rows})} files; "
          f"{sum(bool(r['import']) for r in rows)} of {sum(r['kind'] != 'method' for r in rows)} top-level ones import; "
          f"{sum(not v for v in found.values())} of {len(found)} files export nothing a program can import", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    p.add_argument("--units", type=int, default=0, help="only the files of this many most-referenced units (0: all)")
    p.add_argument("--concurrency", type=int, default=6, help="sandbox runs at once")
    asyncio.run(main(p.parse_args()))
