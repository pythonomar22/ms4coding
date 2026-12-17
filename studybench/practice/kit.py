"""The kit: how to run this codebase's code offline, mined from its own tests by the studied model and checked by
the interpreter. Practice programs fail on setup (the test double, the construction, the import) more than on logic,
and that knowledge recurs in tests.
  inventory  per source directory: the test files that really import it, and the helpers the test suite leans on most
  write      per directory, K recipes: a complete offline program that drives the package the way its tests do (run;
             failures go back to the writer)
  verify     a recipe is verified when a mutant of one of the directory's definitions it uses is caught by its asserts
  note       the note every later prompt carries: the strongest verified recipes, one per directory, copied whole (at
             most NOTE_CHARS). Deterministic: a model-written summary of the recipes lost lines
             and gave advice that failed when followed (an independent review ran its snippets), so nothing in the note
             is a model's paraphrase; every program in it ran offline and was caught by mutation.
-> runs/practice/<codebase>/kit/{inventory.json, recipes.jsonl, verified.jsonl, kit.md}
"""
import collections
import json
import re

from . import graph, records
from .contracts import program_problems, run_checked
from .corpus import CORPORA, header
from .model import ask, call_log, writer
from .mutation import depends

K, TESTS_PER_DIR, TEST_CHARS, HELPERS, HELPER_LINES, MUT_DEFS, MUTANTS, NOTE_CHARS = 3, 3, 24_000, 10, 60, 8, 6, 6_000

WRITE = """{header}

A colleague must write small runnable programs against this repository's real code, offline, and asks how to drive the
package `{dir}`. Below are the test doubles and helpers the repository's test suite leans on most, then tests that
exercise this package.

{helpers}

{tests}

Write one recipe. Return JSON with:
- "title": one line saying what the recipe lets you do.
- "when": one line saying when you need it.
- "program": one complete {language} program, runnable offline from {where}. It imports the real code, constructs the
  component the way these tests do, replaces only external services (a language model, the network, a database, the
  clock) the way these tests do, drives one real behaviour of `{dir}` end to end, prints what it observes, and checks the
  outcome with at least two assert statements on values the real code produced. It must not re-implement the package's
  logic. Every assert runs on every run and compares against literal expected values, every class of the repository
  is constructed for real, and each stand-in is passed through the parameter or option the code actually reads, as
  these tests do. At most 40 lines.

The program will be run offline after your reply; you will be shown any failure and asked to fix it."""

RECIPE = {"type": "object", "required": ["title", "when", "program"],
          "properties": {"title": {"type": "string"}, "when": {"type": "string"}, "program": {"type": "string"}}}


def path(name: str, file: str):
    return CORPORA[name].out("kit", file)


def note(name: str) -> str:
    """The compact kit, or "" before it exists."""
    p = path(name, "kit.md")
    return p.read_text() if p.exists() else ""


def imported(name: str, text: str) -> set[str]:
    """The names a test file takes from the repository."""
    if CORPORA[name].lang == "ts":
        blocks = re.findall(r"""import\s+(?:type\s+)?\{([^}]+)\}\s+from\s+["']\.""", text)
        return {x.replace("type ", "").split(" as ")[0].strip() for b in blocks for x in b.split(",")}
    out = set(re.findall(r"\b(?:dspy|commerce_common|shopping_agent|merchant_agent)\w*\.(?:\w+\.)*?(\w+)\b", text))
    for line in re.findall(r"^\s*from\s+[\w.]+\s+import\s+\(?([^)\n]+)", text, re.M):
        out |= {x.split(" as ")[0].strip() for x in line.split(",")}
    return out


def inventory(name: str) -> dict:
    G, repo = graph.load(name), CORPORA[name].repo
    N = G["nodes"]
    tests = {n["path"] for n in N.values() if n["test"]}
    names = {t: imported(name, (repo / t).read_text(errors="replace")) for t in tests}
    by_dir, used = collections.defaultdict(collections.Counter), collections.defaultdict(set)
    for src, dst, w in G["edges"].get("refs", []):
        f = src.split("::")[0]
        if f not in names or dst not in N or N[dst]["path"] == f or N[dst]["name"] not in names[f]:
            continue  # references resolve by name: keep what the test really imports
        by_dir[N[dst]["path"].rsplit("/", 1)[0]][f] += w
        used[dst].add(f)
    source_dirs = {n["path"].rsplit("/", 1)[0] for n in N.values() if not n["test"]}
    test_dirs = {n["path"].rsplit("/", 1)[0] for n in N.values() if n["test"]}  # a directory holding tests is not a package
    dirs = {}
    for d, ts in by_dir.items():
        if d in source_dirs and d not in test_dirs:
            ranked = sorted([t for t, _ in ts.most_common(10)], key=lambda t: (repo / t).stat().st_size)
            dirs[d] = {"n_tests": len(ts), "tests": ranked[:TESTS_PER_DIR]}
    helpers = sorted(((len(v), k) for k, v in used.items() if N[k]["kind"] in ("class", "function")), reverse=True)[:HELPERS]
    inv = {"dirs": dict(sorted(dirs.items(), key=lambda kv: (-kv[1]["n_tests"], kv[0]))),
           "helpers": [{"id": k, "n_tests": n, "path": N[k]["path"], "name": N[k]["name"], "start": N[k]["start"],
                        "end": N[k]["end"]} for n, k in helpers]}
    path(name, "inventory.json").write_text(json.dumps(inv, indent=1))
    return inv


def material(name: str, inv: dict, d: str) -> tuple[str, str]:
    repo = CORPORA[name].repo
    helpers = []
    for h in inv["helpers"]:
        lines = (repo / h["path"]).read_text(errors="replace").splitlines()[h["start"] - 1:min(h["end"], h["start"] - 1 + HELPER_LINES)]
        helpers.append(f"### {h['name']} ({h['path']}, used by {h['n_tests']} test files)\n```\n" + "\n".join(lines) + "\n```")
    tests, left = [], TEST_CHARS
    for t in inv["dirs"][d]["tests"]:
        text = (repo / t).read_text(errors="replace")[:left]
        left -= len(text)
        tests.append(f"### {t}\n```\n{text}\n```")
    return "\n\n".join(helpers), "\n\n".join(tests)


def prompt(name: str, inv: dict, d: str) -> str:
    helpers, tests = material(name, inv, d)
    c = CORPORA[name]
    return WRITE.format(header=header(name), dir=d, helpers=helpers, tests=tests, language=c.language, where=c.where)


async def write(name: str, concurrency: int, limit: int = 0, dry_run: bool = False):
    inv = json.loads(path(name, "inventory.json").read_text())
    log = path(name, "recipes.jsonl")
    done = records.keys(log, lambda r: (r["dir"], r["k"]))
    todo = [(d, k) for d in inv["dirs"] for k in range(K) if (d, k) not in done][:limit or None]
    print(f"{name}: {len(todo)} recipes to write", flush=True)
    if dry_run:
        for d, k in todo[:1]:
            print(prompt(name, inv, d))
        return
    llm, calls = writer(concurrency), call_log(CORPORA[name].out("calls.jsonl"), "kit.write")

    async def one(item):
        d, k = item

        async def check(obj):
            found = program_problems(name, obj["program"])
            if found:
                return found
            code, text = await run_checked(name, obj["program"], coverage=True)
            return [] if code == 0 else [f"the program failed (exit {code}); the end of its output:\n{text[-1800:]}"]
        obj, problems = await ask(llm, prompt(name, inv, d), RECIPE, check, calls, f"{d}/{k}")
        records.append(log, {"dir": d, "k": k, **(obj or {}), "problems": problems})
        print(f"{d}/{k}: {'ok' if not problems else 'failed: ' + problems[0][:140]!r}", flush=True)
    await records.each(todo, one, concurrency)


async def verify(name: str, concurrency: int):
    G = graph.load(name)
    N = G["nodes"]
    weight = collections.Counter()
    for _, dst, w in G["edges"].get("refs", []):
        weight[dst] += w
    rows = [r for r in records.read(path(name, "recipes.jsonl")) if not r["problems"]]
    log = path(name, "verified.jsonl")
    done = records.keys(log, lambda r: (r["dir"], r["k"]))
    todo = [r for r in rows if (r["dir"], r["k"]) not in done]
    print(f"{name}: {len(todo)} recipes to verify", flush=True)

    async def one(r):
        in_dir = [k for k, n in N.items() if n["path"].rsplit("/", 1)[0] == r["dir"] and not n["test"]]
        named = [k for k in in_dir if N[k]["kind"] in ("class", "function", "method") and N[k]["name"] in r["program"]]
        keys = sorted(named, key=lambda k: -weight[k])[:MUT_DEFS] or \
            sorted((k for k in in_dir if N[k]["kind"] != "file"), key=lambda k: -weight[k])[:MUT_DEFS]
        defs = [{"id": k, "path": N[k]["path"], "start": N[k]["start"], "end": N[k]["end"], "qual": k} for k in keys]
        lab = await depends(name, r["program"], defs, f"kit:{r['dir']}:{r['k']}", MUTANTS)
        killed = sum(v["killed"] for v in lab["by"].values())
        records.append(log, {**r, "exit": lab["exit"], "killed": killed, "defs": len(defs),
                             "depends": sum(v["depends"] for v in lab["by"].values())})
        print(f"{r['dir']}/{r['k']}: exit {lab['exit']} killed {killed}/{len(defs)}", flush=True)
    await records.each(todo, one, concurrency)


NOTE_HEAD = ("## How to run this code offline\n\nThese programs ran offline against the repository's real code, and "
             "changing the code they use made their checks fail. Follow how they import the code, construct it and "
             "replace external services.")


def make_note(name: str) -> str:
    """kit.md from the verified recipes that still pass every program check: per directory the strongest (mutants
    caught per definition tried, then shortest), strongest directories first, whole programs while they fit."""
    best = {}
    for r in records.read(path(name, "verified.jsonl")):
        if r["exit"] == 0 and r["killed"] and not program_problems(name, r["program"]):
            key = (-r["killed"] / max(1, r["defs"]), -r["killed"], len(r["program"]))
            if r["dir"] not in best or key < best[r["dir"]][0]:
                best[r["dir"]] = (key, r)
    lang, parts, size = CORPORA[name].lang, [NOTE_HEAD], len(NOTE_HEAD)
    for _, r in sorted(best.values(), key=lambda kv: kv[0]):
        part = f"### {r['title'].strip()}\n{r['when'].strip()}\n```{lang}\n{r['program'].strip()}\n```"
        if size + len(part) + 2 <= NOTE_CHARS:
            parts.append(part)
            size += len(part) + 2
    text = "\n\n".join(parts) + "\n"
    path(name, "kit.md").write_text(text)
    print(f"{name}: kit note from {len(parts) - 1} of {len(best)} directories' recipes, {len(text)} characters")
    return text
