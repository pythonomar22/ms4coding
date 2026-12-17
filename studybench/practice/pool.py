"""The finished pool: validation by mutation, the student prompts, and the report.
  validate  per clean written contract (its environment- and origin-checked cases): source_defs by mutation over the path
            definitions and their 2-hop closure; site dependence; the family's rule (probe: every site matters;
            composed: >= 2 sites and >= 2 source units; deep: >= 4 source units); no code named after mutation widened
            the scope; the split becomes the strictest over the candidate's units and the source units
  prompts   the student exercise of every kept contract, less a near-duplicate: a task sharing >= DEDUP of its 8-word runs
            with one task kept earlier on the same unit set
  report    counts at every stage, by family and split, and the tokens spent per stage
-> runs/practice/<codebase>/contracts/{validated,prompts}.jsonl, report.md
"""
import collections
import json
import re

from . import checks, contracts, records, units
from .corpus import CORPORA
from .candidates import h
from .writer import path

DEDUP = 0.20
PER_SITE, PER_DEF = 2, 4  # prompts per decision site, per set of targeted definitions
TRAINABLE = ("train", "rl")


async def validate(name: str, concurrency: int):
    log = path(name, "validated.jsonl")
    done = records.keys(log, lambda r: r["id"])
    todo = [w for w in records.read(path(name, "written.jsonl")) if not w["problems"] and w["outputs"] and w["id"] not in done]
    split = units.split_of(name)
    print(f"{name}: {len(todo)} contracts to validate", flush=True)

    async def one(w):
        keep = w["keep"]["cases"]
        cases, outs = [w["cases"][i] for i in keep], [w["outputs"][i] for i in keep]
        src = await checks.source_defs(name, w["reference"], cases, outs, [d["id"] for d in w["defs"]], f"gen:{w['id']}")
        sites = await checks.site_dependence(name, w["reference"] + contracts.harness(name, cases, outs), w["sites"], f"gen:{w['id']}")
        n_units = len(src["source_units"])
        obj = {"task": w["task"], "reference": w["reference"], "cases": [json.dumps(x) for x in w["cases"]]}
        scope = w["defs"] + src["source_defs"]
        named = checks.static(name, obj, sorted({d["path"] for d in scope}), [d["id"] for d in scope], w["outputs"])["named"]
        rule = {"probe": all(sites.values()) and n_units >= 1, "composed": sum(sites.values()) >= 2 and n_units >= 2,
                "deep": n_units >= 4}
        echoes = constant_echo(w, outs)
        kept = rule[w["family"]] and src["exit"] == 0 and not named and not echoes
        records.append(log, {"id": w["id"], "family": w["family"], **src, "sites": sites, "named": named, "kept": kept,
                             "constant_echo": echoes,
                             "split": units.strictest(sorted(set(w["units"]) | set(src["source_units"])), split)})
        print(f"{w['id']}: kept {kept}; {n_units} source units, sites {sum(sites.values())}/{len(sites)}, named {named}", flush=True)
    await records.each(todo, one, concurrency)


# ---- screen: what an exercise needs beyond knowing the code (the clock, long fixture text, a wrong label) -------------
FROZEN = "2027-03-17T12:00:00Z"  # months from any generation date: a fixture that shifts with "today" moves
LONG = 1000                      # characters of one output's JSON: fixture text to memorise, not behaviour
PY_FREEZE = f'import freezegun as _bc_fg\n_bc_fg.freeze_time("{FROZEN}").start()\n'
TS_FREEZE = (f'const __bcFixed = Date.parse("{FROZEN}");\nconst __BcRealDate = Date;\n'
             'class __BcDate extends __BcRealDate { constructor(...a: any[]) { if (a.length === 0) { super(__bcFixed); } '
             'else { super(...(a as [any])); } } static now() { return __bcFixed; } }\n(globalThis as any).Date = __BcDate;\n')
EXC = re.compile(r"""['"]([A-Z]\w*(?:Error|Exception|Violation))['"]""")


def frozen(lang: str, reference: str) -> str:
    """The reference with the clock fixed at FROZEN from its first line on (Python: after any __future__ import)."""
    if lang == "ts":
        return TS_FREEZE + reference
    lines = reference.splitlines(keepends=True)
    head = [l for l in lines if l.startswith("from __future__")]
    return "".join(head) + PY_FREEZE + "".join(l for l in lines if not l.startswith("from __future__"))


def labels(lang: str, reference: str, outs: list) -> list[str]:
    """Exception names the reference writes into its outputs by hand instead of taking them from the error raised
    (`return {"error": "ValueError"}`): even under `except ValueError`, the library may raise a subclass
    (pydantic's ValidationError), so a hand-written label can teach a wrong fact. The name must come from the error."""
    text = json.dumps(outs)
    return sorted({m.group(1) for m in EXC.finditer(reference) if json.dumps(m.group(1)) in text})


VERSIONED = re.compile(r"errors\.pydantic\.dev/\d|https?://[^\s\"']*/v?\d+\.\d+(?:\.\d+)?/")


def unknowable(lang: str, reference: str, outs: list) -> list[str]:
    """Text in the outputs no student could know: a library's version-specific URL, or a class or function the
    reference itself defines."""
    text = json.dumps(outs)
    found = [m.group(0)[:40] for m in VERSIONED.finditer(text)]
    own = set(re.findall(r"^\s*(?:class|def|async def)\s+([A-Za-z_]\w{3,})", reference, re.M)) if lang == "python" else \
        set(re.findall(r"\b(?:class|function|interface|type)\s+([A-Za-z_$][\w$]{3,})", reference))
    found += sorted(n for n in own - {"solve", "main"} if re.search(rf"(?<![\w$]){re.escape(n)}(?![\w$])", text))
    return found


async def screen(name: str, concurrency: int):
    """Per kept contract: the cases whose outputs change when the clock is fixed months away, outputs longer than
    LONG characters, and hand-written exception labels. -> contracts/screened.jsonl (prompts drops what it flags)."""
    lang, log = CORPORA[name].lang, path(name, "screened.jsonl")
    written = {w["id"]: w for w in records.read(path(name, "written.jsonl"))}
    done = records.keys(log, lambda r: r["id"])
    todo = [written[v["id"]] for v in records.read(path(name, "validated.jsonl")) if v["kept"] and v["id"] not in done]
    print(f"{name}: {len(todo)} kept contracts to screen", flush=True)

    async def one(w):
        keep = w["keep"]["cases"]
        cases, outs = [w["cases"][i] for i in keep], [w["outputs"][i] for i in keep]
        got, code, _ = await contracts.outputs(name, frozen(lang, w["reference"]), cases)
        clock = list(range(len(cases))) if got is None else [i for i, (a, b) in enumerate(zip(got, outs))
                                                                if contracts.canon(a) != contracts.canon(b)]
        row = {"id": w["id"], "clock": clock, "frozen_exit": code, "long": [i for i, o in enumerate(outs) if len(json.dumps(o)) > LONG],
               "labels": labels(lang, w["reference"], outs), "unknowable": unknowable(lang, w["reference"], outs)}
        records.append(log, row)
        if row["clock"] or row["long"] or row["labels"]:
            print(f"{w['id'][:80]}: clock {row['clock'][:5]} long {row['long'][:5]} labels {row['labels']}", flush=True)
    await records.each(todo, one, concurrency)


def constant_echo(w: dict, outs: list) -> list[str]:
    """A probe of a string constant whose outputs just contain the constant's value: it teaches the value, not the
    behaviour the constant decides (independent review)."""
    if w["family"] != "probe":
        return []
    hits = []
    for s in w["sites"]:
        if s["kind"] == "constant" and (m := re.search(r"""=\s*(["'`])([^"'`]{3,})\1""", s.get("text", ""))):
            if json.dumps(m.group(2))[1:-1] in json.dumps(outs):
                hits.append(m.group(2))
    return hits


def runs8(text: str) -> set[tuple]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + 8]) for i in range(len(words) - 7)}


def prompts(name: str) -> list[dict]:
    written = {w["id"]: w for w in records.read(path(name, "written.jsonl"))}
    screened = {r["id"]: r for r in records.read(path(name, "screened.jsonl"))}
    kept_runs, rows, dup, flat, per_def, per_site = collections.defaultdict(list), [], 0, 0, collections.Counter(), collections.Counter()
    dropped = collections.Counter()
    for v in sorted(records.read(path(name, "validated.jsonl")), key=lambda v: h(v["id"])):
        if not v["kept"]:
            continue
        w = written[v["id"]]
        keep = w["keep"]["cases"]
        cases, outs = [w["cases"][i] for i in keep], [w["outputs"][i] for i in keep]
        if contracts.distinct(cases, outs) < contracts.MIN_MADE:  # the current, stricter echo masking
            flat += 1
            continue
        if (sc := screened.get(v["id"])):  # the static screens are recomputed: they may have changed since the run
            sc = {**sc, "labels": labels(CORPORA[name].lang, w["reference"], outs),
                  "unknowable": unknowable(CORPORA[name].lang, w["reference"], outs)}
            if why := [k for k in ("clock", "long", "labels", "unknowable") if sc.get(k)]:
                dropped[why[0]] += 1
                continue
        defs = tuple(sorted({s["def"] or s["path"] for s in w["sites"]}))
        sites = [f"{s['path']}:{s['line']}:{s['kind']}" for s in w["sites"]]
        if per_def[defs] >= PER_DEF or any(per_site[x] >= PER_SITE for x in sites):
            dup += 1
            continue
        runs, unit_set = runs8(w["task"]), tuple(w["units"])
        if runs and any(len(runs & k) / len(runs) >= DEDUP for k in kept_runs[unit_set]):
            dup += 1
            continue
        kept_runs[unit_set].append(runs)
        per_def[defs] += 1
        per_site.update(sites)
        text, shown = contracts.student_prompt(name, w["task"], cases, outs, v["id"])
        rows.append({"id": v["id"], "family": v["family"], "split": v["split"], "prompt": text, "task": w["task"],
                     "reference": w["reference"], "cases": cases, "outputs": outs, "shown": shown,
                     "source_defs": v["source_defs"], "source_units": v["source_units"]})
    records.write(path(name, "prompts.jsonl"), rows)
    print(f"{name}: {len(rows)} prompts; {dup} dropped as near-duplicates (> {PER_SITE} per decision, > {PER_DEF} per "
          f"definitions, or shared 8-word runs), {flat} as too few library-made outputs, screened out: {dict(dropped)}")
    return rows


def report(name: str) -> str:
    read = lambda f: records.read(path(name, f))
    cands, written, validated, final = read("candidates.jsonl"), read("written.jsonl"), read("validated.jsonl"), read("prompts.jsonl")
    count = lambda rows, key="family": collections.Counter(r[key] for r in rows)
    table = [("candidates", cands), ("written", written), ("written clean", [w for w in written if not w["problems"]]),
             ("validated", validated), ("kept", [v for v in validated if v["kept"]]), ("prompts", final)]
    out = [f"# Practice pool: {name}", "", "| stage | all | probe | composed | deep |", "|---|--:|--:|--:|--:|"]
    out += [f"| {label} | {len(rows)} | " + " | ".join(str(count(rows)[f]) for f in ("probe", "composed", "deep")) + " |"
            for label, rows in table]
    out += ["", "Prompts by split (training uses train, and rl for RL; dev and probe are held out):", "",
            "| split | prompts |", "|---|--:|"] + [f"| {s} | {n} |" for s, n in sorted(count(final, "split").items())]
    out += ["", f"Trainable prompts: {sum(r['split'] in TRAINABLE for r in final)}", "",
            "Why written contracts failed (first problem, truncated):", ""]
    out += [f"- {n} × {p}" for p, n in collections.Counter(w["problems"][0][:90] for w in written if w["problems"]).most_common(8)]
    calls = records.read(CORPORA[name].out("calls.jsonl"))
    out += ["", "| stage | calls | prompt tokens | completion tokens |", "|---|--:|--:|--:|"]
    for stage in sorted({c["stage"] for c in calls}):
        cs = [c for c in calls if c["stage"] == stage and "prompt_tokens" in c]
        out.append(f"| {stage} | {len(cs)} | {sum(c['prompt_tokens'] for c in cs):,} | {sum(c['completion_tokens'] for c in cs):,} |")
    text = "\n".join(out) + "\n"
    path(name, "report.md").write_text(text)
    return text
