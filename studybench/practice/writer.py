"""The contract writer: per candidate, the studied model sees the code (decisions marked) and the confirmed behaviours,
and writes {task, reference, cases}. Each reply is checked in order, and the first failing stage's problems go back:
static checks; the recording run (twice, deterministic, nothing raised, >= MIN_DISTINCT outputs); the naming and
literal checks with the outputs known; then the environment and error-origin checks, which drop cases and send the
reply back only when too few are left. -> runs/practice/<codebase>/contracts/written.jsonl (resumable)
"""
import collections
import json

from . import catalog, checks, contracts, kit, records, units
from .candidates import entries, h
from .corpus import CORPORA, header
from .model import ask, call_log, writer

FAMILIES, SPLITS = ("probe", "composed", "deep"), ("train", "rl", "probe", "dev")
MAX_DEEP_CHARS = 30_000
WRITE = """{kit}{header}

You are writing a programming exercise for a developer who will solve it later by searching this repository; they will
not see the code below. Below is {what} Lines marked `>>>` are where a behaviour is decided.

{source}

These behaviours were each confirmed by running the code: the program after each one ran and passed.

{facts}

Design ONE exercise: a function `solve` ({sig}). solve receives one input value already parsed from JSON ({parsed}),
never a JSON string, and returns one JSON-serializable value. {goal}
Return JSON with:
- "task": a request from a user of {lib}, in plain prose with no lists, headings or code blocks: their situation (what they
  build, what they set up or call, with which settings taken from the input), what they want to find out about how the
  code behaves there, and last, that they want one runnable program whose solve returns, for each input, the exact form
  of the output (keys, types, order). Write it in the user's voice, as the situations above are written. You may name a
  public class a user constructs; never name the functions or methods of this code, its files, private helpers or
  internal variables, never say which code computes the result, and never state or quote what the library returns,
  raises or prints for any input: finding that out is the developer's job.
- "reference": one complete {language} program that defines solve and does the task by calling the library ({imports}).
  solve does the setup a user would do (construct, configure, call, in order) and runs the repository's own code: never
  re-implement or replace a definition of this code, never call its private helpers or build its objects around their
  constructors. A stand-in is allowed only for an external service the code calls (a model, the network, a database,
  the clock), and only of the kind the repository's own tests use. The result must come from what the library's code
  does (its return values, the state it leaves, the exception it raises, caught and reported as data such as
  {{"error": "<ExceptionName>"}}); an error your own code causes (a wrong argument, a missing key) is not a behaviour of
  the library. Deterministic and the same in any time zone, locale, working directory or hash seed: no randomness,
  clocks, environment variables or ids that change between runs. Every choice of yours that reaches the output is
  stated in the task, so that a developer who follows the task gets the same output. {offline} Only imports and
  definitions at the top level; no printing.
- "cases": exactly {n} different inputs, each written in this list as JSON text (solve receives the parsed value),
  chosen so that {both} and the outputs differ in ways only someone who knows this code would predict: {distinctions}.
  At least {k} different outputs.

The reference will be run on every case, twice, offline, and again under another time zone and locale; you will be shown
any crash or problem and asked to fix it."""
GOAL = {"probe": "The exercise is the confirmed behaviour above: start from its situation and its program.",
        "composed": "The result must pass through every definition of this call path and depend on every confirmed "
                    "behaviour above.",
        "deep": "The result must come from the code this entry point reaches and depend on every confirmed behaviour above."}
BOTH = {"probe": "the marked decision goes both ways across them", "composed": "each marked decision goes both ways across them",
        "deep": "each marked decision goes both ways across them"}


def path(name: str, file: str):
    return CORPORA[name].out("contracts", file)


def marked(name: str, p: str, a: int, b: int, lines: set[int]) -> str:
    text = units.lines_of(name, p)
    return "\n".join(f"{'>>> ' if i in lines else '    '}{text[i - 1]}" for i in range(a, min(b, len(text)) + 1))


def module(name: str, path: str) -> str:
    """Python: ` (module `x.y`)`, how a program imports the file."""
    m = catalog.module_of(name, path)
    return f" (module `{m.split('`')[1]}`)" if m else ""


def material(name: str, c: dict) -> tuple[str, str]:
    """(what, source) the writer sees: a probe's definition, a composed path's whole units, a deep tree's definitions
    nearest first (those holding a chosen decision always shown)."""
    at = collections.defaultdict(set)
    for s in c["sites"]:
        at[s["path"]].add(s["line"])
    if c["family"] == "composed":
        us = {u["id"]: u for u in units.load(name)}
        parts = [f"### {us[uid]['path']}{module(name, us[uid]['path'])} (lines {us[uid]['lines'][0]}-{us[uid]['lines'][1]} of "
                 f"{len(units.lines_of(name, us[uid]['path']))})\n\n" + marked(name, us[uid]["path"], *us[uid]["lines"], at[us[uid]["path"]])
                 for uid in c["units"]]
        steps = " calls ".join(f"`{d['name']}` ({d['path']}, line {d['start']})" for d in c["defs"])
        return f"{len(c['units'])} units of the repository that form one call path: {steps}.", "\n\n".join(parts)
    parts, size = [], 0
    for d in c["defs"]:
        part = f"### {d['path']}{module(name, d['path'])}, `{d['name']}`, lines {d['start']}-{d['end']}\n\n" + marked(name, d["path"], d["start"], d["end"], at[d["path"]])
        holds_site = any(d["start"] <= line <= d["end"] for line in at[d["path"]])
        if parts and not holds_site and size + len(part) > MAX_DEEP_CHARS:
            continue
        parts.append(part)
        size += len(part)
    if c["family"] == "probe":
        return f"one definition of the repository, `{c['defs'][0]['name']}` ({c['defs'][0]['path']}).", parts[0]
    d0 = c["defs"][0]
    return (f"an entry point of the repository, `{d0['name']}` ({d0['path']}, line {d0['start']}), and {len(parts) - 1} of "
            "the definitions it reaches, nearest first."), "\n\n".join(parts)


def prompt(name: str, c: dict, facts_by_site: dict) -> str:
    corpus, note = CORPORA[name], kit.note(name)
    facts = []
    for s in c["sites"]:
        e = facts_by_site[(s["path"], s["line"], s["kind"])]
        facts.append(f"- {s['path']}, line {s['line']}: {e['fact']}\n  A user's situation: {e['situation']}\n"
                     f"```{corpus.lang}\n{e['program']}\n```")
    what, source = material(name, c)
    return WRITE.format(kit=note + "\n\n" if note else "", header=header(name), what=what, source=source,
                        facts="\n\n".join(facts), sig=contracts.SIG[corpus.lang], parsed=contracts.PARSED[corpus.lang],
                        goal=GOAL[c["family"]], lib=corpus.title, language=corpus.language, imports=corpus.import_hint,
                        offline=contracts.OFFLINE_KIT if note else contracts.OFFLINE[name], n=contracts.N_CASES,
                        both=BOTH[c["family"]], distinctions=contracts.DISTINCTIONS, k=contracts.MIN_DISTINCT)


async def check_written(name: str, c: dict, obj: dict, state: dict) -> list[str]:
    state.clear()  # this reply's record only
    files, ids = sorted({d["path"] for d in c["defs"]}), [d["id"] for d in c["defs"]]
    found = checks.static(name, obj, files, ids)
    state["static"] = found
    if problems := checks.static_problems({**found, "named": []}):
        return problems
    cases = [json.loads(x) for x in obj["cases"]]
    outs, problems = await contracts.record(name, obj["reference"], cases)
    state.update(cases=cases, outputs=outs)
    if problems:
        return problems
    found = checks.static(name, obj, files, ids, outs)
    state["static"] = found
    if problems := checks.static_problems({"named": found["named"], "literal": found["literal"], "shape": []}):
        return problems
    if problems := checks.unstated(name, obj, cases, outs, c["id"]):
        return problems
    rep = await checks.execute(name, obj["reference"], cases, outs)
    k = checks.keep(rep)
    state.update(execute={x: rep.get(x) for x in ("changed", "drift", "cases", "complete")}, keep=k)
    if k["kept"]:
        return []
    out = []
    if not all(rep["complete"].values()):
        out.append("the reference did not run to completion under another time zone and locale: make it independent of them")
    if k.get("env"):
        out.append(f"cases {k['env']} gave different outputs under another time zone, locale or hash seed: make the output "
                   "independent of the environment")
    if k.get("foreign"):
        where = "; ".join(f"case {i}: {e['type']}" for i in k["foreign"] for e in rep["cases"][i]["errors"] if e["via_repo"] != "repo")
        out.append(f"cases {k['foreign']} report an error that the repository's code did not raise ({where}): an error "
                   "your own code or a library outside the repository causes is not a behaviour of this code")
    return out or [f"too few usable cases: {k['why']}"]


def plan_of(text: str) -> dict:
    """"train:all,rl:all,dev:40,probe:20" -> {split: n or None (all)}."""
    plan = {}
    for item in text.split(","):
        split, _, n = item.partition(":")
        assert split in SPLITS and split not in plan and (n == "all" or n.isdigit()), f"bad plan item {item!r}"
        plan[split] = None if n == "all" else int(n)
    assert set(plan) == set(SPLITS), f"the plan must name every split: {SPLITS}"
    return plan


def pick(cands: list[dict], plan: dict) -> list[dict]:
    """The first plan[split] candidates of every (family, split) cell in hash order, interleaved by rank / cell size so
    that a pass stopped early is still a balanced prefix."""
    by = collections.defaultdict(list)
    for c in sorted(cands, key=lambda c: h(c["id"])):
        by[(c["family"], c["split"])].append(c)
    chosen = {k: cs[:plan[k[1]]] for k, cs in by.items()}
    order = [(f, s) for f in FAMILIES for s in SPLITS]
    ranked = sorted(((i + 0.5) / len(cs), order.index(k), c["id"]) for k, cs in chosen.items() for i, c in enumerate(cs))
    rec = {c["id"]: c for cs in chosen.values() for c in cs}
    return [rec[cid] for *_, cid in ranked]


async def write(name: str, plan: str, families: list[str], concurrency: int, limit: int = 0, dry_run: bool = False):
    cands = [c for c in records.read(path(name, "candidates.jsonl")) if c["family"] in families]
    log = path(name, "written.jsonl")
    done = records.keys(log, lambda r: r["id"])
    todo = [c for c in pick(cands, plan_of(plan)) if c["id"] not in done][:limit or None]
    facts = {(e["path"], e["line"], e["kind"]): e for e in entries(name)}
    print(f"{name}: {len(todo)} candidates to write ({collections.Counter(c['family'] for c in todo)})", flush=True)
    if dry_run:
        for c in todo[:1]:
            print(f"===== {c['id']} ({c['family']}, {c['split']})\n" + prompt(name, c, facts))
        return
    llm, calls = writer(concurrency), call_log(CORPORA[name].out("calls.jsonl"), "contracts.write")

    async def one(c):
        state = {}
        obj, problems = await ask(llm, prompt(name, c, facts), contracts.SCHEMA,
                                  lambda o: check_written(name, c, o, state), calls, c["id"])
        obj = obj or {}
        records.append(log, {**c, "task": obj.get("task", ""), "reference": obj.get("reference", ""),
                             "cases": state.get("cases"), "outputs": state.get("outputs"),
                             "names": (state.get("static") or {}).get("names", []), "static": state.get("static"),
                             "execute": state.get("execute"), "keep": state.get("keep"), "problems": problems})
        print(f"{c['id']}: {'ok' if not problems else 'failed: ' + problems[0][:160]}", flush=True)
    await records.each(todo, one, concurrency)
