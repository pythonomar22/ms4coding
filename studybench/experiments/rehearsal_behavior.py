"""Generate new inputs and verify source-sensitive outcomes on practiced applications."""

import asyncio
import itertools
import json
from collections import Counter
from functools import cache

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import contracts, mutation
from ..practice.corpus import CORPORA
from . import agreement, api_cues, practice_memory, schema_study
from ..train import dependence
from . import paired_api_inputs as api
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/rehearsal-behavior-retention-v1"
AUTHOR = """Propose eight fresh ordinary JSON inputs for this specified product workflow. Match the input shapes and the operations actually described, but use different complete inputs. Include typical outcomes and plausible variations across meaningful behavior boundaries. Where a scenario uses a fixed demo catalog, use values consistent with that catalog. Supply data only. No code or commands, no external locations, no expected answers or explanations. Return one JSON object with a cases array."""
INTRO = """Consider the following description of a product workflow as a specification. Predict concrete results. You do not need to implement anything.\n\n"""
TAIL = """\n\nFor this question return only a JSON array of two scalar values, in input order. Do not write a program. """


@cache
def frame(n):
    tasks, witnesses, details, notes, sampler = api_cues.frame(n)
    bank = read(practice_memory.OUT / n / "sources.json")
    src = CORPORA[n].out("contracts", "prompts.jsonl")
    specs = {
        r["id"]: r
        for r in map(json.loads, src.read_text().splitlines())
        if r["id"] in tasks
    }
    info = {}
    for k in sorted(tasks):
        t = tasks[k]
        rec = specs[k]
        w = witnesses[k]
        if w["status"] != "calibrated":
            raise ValueError("Missing native witness")
        prog = bank[k]["program"]
        if dependence.digest(prog) != details[k]["program_sha256"]:
            raise ValueError("Program differs")
        info[k] = {
            "t": t,
            "record": rec,
            "w": w,
            "note": notes[k],
            "study_program": prog,
            "rotated": details[k]["rotated_task"],
            "had_direct": details[k]["had_direct_target"],
        }
    return info, sampler


def data_values(obj, known):
    if not isinstance(obj, dict) or not isinstance(obj.get("cases"), list):
        return []
    return [
        x
        for x in obj["cases"][:8]
        if api.bounded(x) and len(api.wire(x)) <= 4200 and api.canon(x) not in known
    ]


def changed_source(n, w):
    text = (CORPORA[n].repo / w["path"]).read_text()
    i = w["offset"]
    if (
        dependence.digest(text) != w["sha256"]
        or text[i : i + len(w["old"])] != w["old"]
    ):
        raise ValueError("Pinned witness source differs")
    return text[:i] + w["new"] + text[i + len(w["old"]) :]


async def original_outputs(n, program, cases):
    result, _, _ = await contracts.outputs(n, program, cases, timeout=60)
    return result


def clean(v):
    if isinstance(v, dict):
        return "__raised__" not in v and all(clean(x) for x in v.values())
    if isinstance(v, list):
        return all(clean(x) for x in v)
    return True


def checked(answers, cases):
    # Mark each fresh case independently; one bad input must not poison the other proposals.
    ref, study, rref, rstudy, mref, mstudy = answers
    rows = []
    issues = Counter()
    if any(not isinstance(a, list) or len(a) != len(cases) for a in answers):
        return [], {"unavailable_process": 1}
    for i, inp in enumerate(cases):
        rev = len(cases) - i - 1
        if not all(
            clean(x)
            for x in (ref[i], study[i], rref[rev], rstudy[rev], mref[i], mstudy[i])
        ):
            issues["native_exception"] += 1
            continue
        if api.canon(ref[i]) != api.canon(rref[rev]) or api.canon(
            study[i]
        ) != api.canon(rstudy[rev]):
            issues["unstable_case"] += 1
            continue
        a, b, c, d = map(schema_study.leaves, (ref[i], study[i], mref[i], mstudy[i]))
        shared = {
            p: v for p, v in a.items() if p in b and api.canon(v) == api.canon(b[p])
        }
        changed = {
            p
            for p, v in shared.items()
            if p in c
            and p in d
            and api.canon(c[p]) == api.canon(d[p])
            and api.canon(v) != api.canon(c[p])
        }
        rows.append(
            {
                "input": inp,
                "stable": shared,
                "changed": changed,
                "copied": {api.canon(v) for v in schema_study.leaves(inp).values()},
            }
        )
    return rows, dict(issues)


def select(n, k, rows):
    pairs = []
    for x, y in itertools.combinations(rows, 2):
        for p in sorted(x["stable"].keys() & y["stable"].keys(), key=api.canon):
            a, b = x["stable"][p], y["stable"][p]
            if api.canon(a) == api.canon(b) or (
                p not in x["changed"] and p not in y["changed"]
            ):
                continue
            if api.canon(a) in x["copied"] and api.canon(b) in y["copied"]:
                continue
            args = [x["input"], y["input"]]
            pair = {"args": args, "path": list(p), "outputs": [a, b]}
            order = agreement.seed(
                "behavioral-retention-native-pair", n, k, api.canon(pair)
            )
            pairs.append((order, pair))
    used = set()
    chosen = []
    for _, r in sorted(pairs, key=lambda x: (x[0], api.canon(x[1]))):
        ids = {api.canon(x) for x in r["args"]}
        if not used.intersection(ids):
            chosen.append(r)
            used.update(ids)
        if len(chosen) == 2:
            break
    return chosen


def problem(k, v, pair):
    path = pair["path"]
    request = (
        (
            "For each input give the return value at this JSON path (string keys and zero-based array indices): "
            + api.wire(path)
            + "."
        )
        if path
        else "For each input give the entire scalar return value."
    )
    return {
        "family": k,
        "file": v["t"].defs[0]["path"],
        "had_direct_target": v["had_direct"],
        "expected": pair["outputs"],
        "question": INTRO
        + v["record"]["task"]
        + TAIL
        + request
        + "\nInput 1: "
        + api.wire(pair["args"][0])
        + "\nInput 2: "
        + api.wire(pair["args"][1]),
    }


async def supply(n, s):
    vals, sampler = frame(n)
    root = OUT / n
    prompts = {}
    records = {}
    for k, v in vals.items():
        rec = v["record"]
        hashes = {p: dependence.digest(rec[p]) for p in ("reference", "task")}
        hashes["study_program"] = dependence.digest(v["study_program"])
        hashes["witness"] = dependence.digest(api.wire(v["w"]))
        examples = rec["cases"][:6]
        prompts[k] = (
            AUTHOR
            + "\nWorkflow specification:\n"
            + rec["task"]
            + "\nExamples of input shapes only:\n"
            + api.wire(examples)
        )
        hashes["generation_prompt"] = dependence.digest(prompts[k])
        records[k] = hashes
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "sampler": sampler,
            "tasks": records,
            "draws": 2,
            "cap": 5200,
            "temperature": 0.8,
            "source": api_cues.OUT.name,
        },
    )
    dest = root / "authors.jsonl"
    keys = {(k, i) for k in vals for i in (0, 1)}
    old = ledger(dest, ["task", "draw"], keys)

    async def propose(k, i):
        ans, u = await completion(
            s,
            prompts[k],
            agreement.seed("behavioral-rehearsal-inputs", n, k, i),
            cap=5200,
            temperature=0.8,
        )
        agreement.append(
            dest,
            {
                "task": k,
                "draw": i,
                "text": ans,
                "usage": u,
                "digest": dependence.digest(prompts[k]),
            },
        )

    await run_all([propose(*key) for key in sorted(keys - old.keys())])
    authored = ledger(dest, ["task", "draw"], keys)
    if authored.keys() != keys or any(
        r["digest"] != dependence.digest(prompts[k]) for (k, _), r in authored.items()
    ):
        raise ValueError("Changed author inputs")
    native = root / "native.jsonl"
    ids = {(k,) for k in vals}
    prior = ledger(native, ["task"], ids)

    async def verify(k):
        v = vals[k]
        original = {api.canon(x) for x in v["record"]["cases"]}
        fresh = {}
        for i in (0, 1):
            r = authored[k, i]
            for inp in (
                data_values(parse_json(r["text"]), original)
                if not r["usage"]["cut"]
                else ()
            ):
                fresh.setdefault(api.canon(inp), inp)
        inputs = list(fresh.values())
        programs = (v["record"]["reference"], v["study_program"])
        pairs = []
        errors = {}
        rowcount = 0
        if inputs:
            path = v["w"]["path"]
            changed = changed_source(n, v["w"])
            outputs = await run_all(
                [original_outputs(n, p, inputs) for p in programs]
                + [original_outputs(n, p, inputs[::-1]) for p in programs]
                + [dependence.outputs_on(n, path, changed, p, inputs) for p in programs]
            )
            valid, errors = checked(outputs, inputs)
            rowcount = len(valid)
            pairs = select(n, k, valid)
        rec = {
            "task": k,
            "new_unique_cases": len(inputs),
            "double_replayed_inputs": rowcount,
            "same_reference": programs[0].strip() == programs[1].strip(),
            "errors": errors,
            "confirmed_pairs": pairs,
            "author_digests": [
                dependence.digest(authored[k, i]["text"]) for i in (0, 1)
            ],
        }
        agreement.append(native, rec)

    await run_all([verify(k) for (k,) in sorted(ids - prior.keys())])
    out = ledger(native, ["task"], ids)
    if out.keys() != ids or any(
        v["author_digests"]
        != [dependence.digest(authored[k, i]["text"]) for i in (0, 1)]
        for (k,), v in out.items()
    ):
        raise ValueError("Missing native verification")
    qs = {
        k + "#" + str(i): problem(k, vals[k], pair)
        for (k,), v in out.items()
        for i, pair in enumerate(v["confirmed_pairs"])
    }
    qs = dict(sorted(qs.items()))
    families = {v["family"] for v in qs.values()}
    files = {v["file"] for v in qs.values()}
    ok = len(families) >= 4 and len(files) >= 3
    freeze(root / "questions.json", qs)
    summary = {
        "attempted_tasks": len(vals),
        "enrolled_tasks": len(families),
        "files": len(files),
        "questions": len(qs),
        "qualifies": ok,
        "unique_new_inputs": sum(v["new_unique_cases"] for v in out.values()),
        "stable_and_comparable_inputs": sum(
            v["double_replayed_inputs"] for v in out.values()
        ),
        "same_reference": sum(v["same_reference"] for v in out.values()),
        "author_tokens": {
            m: sum(r["usage"][m] for r in authored.values())
            for m in ("input", "output", "cut")
        },
        "by_task": {
            k: {
                "new_inputs": v["new_unique_cases"],
                "pairs": len(v["confirmed_pairs"]),
                "errors": v["errors"],
            }
            for (k,), v in out.items()
        },
    }
    freeze(root / "supply.json", summary)
    print(
        n,
        "enrolled",
        len(families),
        "files",
        len(files),
        "questions",
        len(qs),
        "qualifies",
        ok,
        flush=True,
    )
    return ok


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    try:
        results = await run_all([supply(n, s) for n in agreement.REPOS])
    finally:
        mutation.Copies.remove_all()
    freeze(
        OUT / "analysis/supply.json",
        {
            "repositories": dict(zip(agreement.REPOS, results, strict=True)),
            "advance": all(results),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
