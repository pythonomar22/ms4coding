"""Compare reading source with studying observed behavior on independently generated typed inputs."""

import argparse
import asyncio
from collections import Counter

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement, paired_api_source, rule_transfer
from ..train import dependence, render
from . import paired_api_inputs as api
from . import schema_study as schema
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

NAME = "commerce"
OUT = ROOT / "runs/train/typed-behavior-transfer-v1" / NAME
PRIOR = schema.OUT / NAME
ARMS = ("source", "examples", "combined")
WRITER = """Study the ordinary repository operation below for a colleague who will later ask about its observable results on different inputs. Write one precise notebook entry of at most 90 tokens. Describe the useful calculation, formatting, branches or boundary rules supported by the supplied material. The harness converts JSON into the declared Python types before calling the operation. Preserve meaningful ordering. Avoid unsupported guesses. Return JSON only, with one string field named note."""
FRESH = (
    """Generate fresh synthetic ordinary retail, calendar, display or analysis data for an independent test. Choose concrete distinctive names, dates and numeric values appropriate to this operation. """
    + schema.PROMPT
)
canon = api.canon
wire = api.wire


def inputs():
    root = paired_api_source.OUT / NAME
    cfg = read(root / "config.json")
    raw = read(PRIOR / "summary-ordered.json")["arms"]["schema"]["cases"]
    keys = {
        (k, a) for k in read(PRIOR / "config.json")["eligible"] for a in schema.ARMS
    }
    native = ledger(PRIOR / "native-ordered.jsonl", ["function", "arm"], keys)
    authored = ledger(PRIOR / "authors.jsonl", ["function", "arm"], keys)
    types = ledger(
        PRIOR / "inspection.jsonl", ["function"], {(k,) for k in cfg["selected"]}
    )
    if native.keys() != keys or authored.keys() != keys:
        raise ValueError("Incomplete typed source study")
    return {
        k: {
            "fn": cfg["selected"][k],
            "types": types[k,],
            "contrasts": native[k, "schema"]["contrasts"][:3],
            "original": [parse_json(authored[k, a]["text"]) for a in schema.ARMS],
        }
        for k in sorted(raw)
    }


def note_prompt(k, v, arm):
    fn = v["fn"]
    text = WRITER + "\nAPI: " + k + "\nPositional parameters: " + wire(fn["params"])
    if arm in ("source", "combined"):
        text += "\nPublic implementation:\n" + fn["source"]
    if arm in ("examples", "combined"):
        examples = [
            {key: ex[key] for key in ("args", "output_path", "outputs")}
            for ex in v["contrasts"]
        ]
        text += (
            "\nObserved pairs of arguments and native results. output_path is empty for the whole return value.\n"
            + wire(examples)
        )
    return text


def fresh_prompt(k, v):
    return (
        FRESH
        + "\nAPI: "
        + k
        + "\n"
        + v["fn"]["source"]
        + "\nComplete input schemas: "
        + wire(v["types"]["schemas"])
    )


async def authors(s, cases):
    prompts = {(k, a): note_prompt(k, v, a) for k, v in cases.items() for a in ARMS}
    fresh = {k: fresh_prompt(k, v) for k, v in cases.items()}
    freeze(
        OUT / "author-config.json",
        {
            "model": MODEL,
            "notes": {
                k: {a: dependence.digest(prompts[k, a]) for a in ARMS} for k in cases
            },
            "fresh": {k: dependence.digest(v) for k, v in fresh.items()},
            "fresh_draws": 3,
            "fresh_cap": 6500,
            "fresh_temperature": 0.7,
            "note_cap": 4500,
            "note_temperature": 0,
            "runtime": read(PRIOR / "config.json")["runtime_sha256"],
        },
    )
    dest = OUT / "notes.jsonl"
    old = ledger(dest, ["function", "arm"], set(prompts))

    async def one(k, a):
        prompt = prompts[k, a]
        calls = []
        note = None
        for j in range(2):
            text, usage = await completion(
                s,
                prompt,
                agreement.seed("typed-observation-note", k, j),
                cap=4500,
                temperature=0,
            )
            calls.append({"text": text, "usage": usage})
            parsed = parse_json(text)
            n = parsed.get("note") if isinstance(parsed, dict) else None
            if (
                isinstance(n, str)
                and 0 < len(render.TOKENIZER.encode_ordinary(n.strip())) <= 90
                and not usage["cut"]
            ):
                note = n.strip()
                break
            prompt += "\nReturn a single JSON object with a note of 90 tokens or fewer."
        agreement.append(
            dest,
            {
                "function": k,
                "arm": a,
                "note": note,
                "calls": calls,
                "digest": dependence.digest(prompts[k, a]),
            },
        )

    rows = OUT / "fresh-authors.jsonl"
    keys = {(k, i) for k in cases for i in range(3)}
    existing = ledger(rows, ["function", "rep"], keys)

    async def question(k, i):
        text, u = await completion(
            s,
            fresh[k],
            agreement.seed("typed-independent-evaluation-inputs", k, i),
            cap=6500,
            temperature=0.7,
        )
        agreement.append(
            rows,
            {
                "function": k,
                "rep": i,
                "text": text,
                "usage": u,
                "digest": dependence.digest(fresh[k]),
            },
        )

    await run_all(
        [one(*key) for key in sorted(prompts.keys() - old.keys())]
        + [question(*key) for key in sorted(keys - existing.keys())]
    )
    notes = ledger(dest, ["function", "arm"], set(prompts))
    data = ledger(rows, ["function", "rep"], keys)
    if (
        notes.keys() != prompts.keys()
        or data.keys() != keys
        or any(
            v["digest"] != dependence.digest(prompts[key]) for key, v in notes.items()
        )
        or any(v["digest"] != dependence.digest(fresh[k]) for (k, _), v in data.items())
    ):
        raise ValueError("Incomplete or changed typed study prompts")
    books = {}
    for a in ARMS:
        order = sorted(cases, key=lambda k: agreement.seed("typed-notebook-order", k))
        entries = [
            k + "(" + ", ".join(cases[k]["fn"]["params"]) + ")\n" + notes[k, a]["note"]
            for k in order
            if notes[k, a]["note"]
        ]
        books[a] = "\n\n".join(entries)
        if not books[a]:
            raise ValueError("Entire notebook is empty")
    freeze(OUT / "notebooks.json", books)
    return data


def all_calls(family, proposal):
    if not isinstance(proposal, dict):
        return set()
    previous = (
        {canon(proposal["base"])} if isinstance(proposal.get("base"), list) else set()
    )
    previous.update(
        canon(x) for pair in schema.alternatives(proposal, family) for x in pair["args"]
    )
    return previous


def draft(k, v, pair):
    query = (
        "In this repository, what does the public function "
        + v["fn"]["symbol"]
        + " produce on each of the two calls below? Each array supplies positional arguments ("
        + ", ".join(v["fn"]["params"])
        + "). The caller validates JSON and converts each value to its declared Python type. Object fields are supplied in the order shown. "
        + (
            "Report just the scalar at the following path in the returned JSON, using string keys and zero-based array indices: "
            + wire(pair["output_path"])
            + ". "
            if pair["output_path"]
            else "Report the entire scalar return for each call. "
        )
        + "Return only a JSON array containing the two results in call order.\nCall 1: "
        + wire(pair["args"][0])
        + "\nCall 2: "
        + wire(pair["args"][1])
    )
    return {
        "family": k,
        "file": v["fn"]["path"],
        "question": query,
        "expected": pair["outputs"],
        "args": pair["args"],
        "output_path": pair["output_path"],
    }


async def questions(cases, data):
    dest = OUT / "fresh-native.jsonl"
    keys = set(data)
    old = ledger(dest, ["function", "rep"], keys)

    async def one(k, i):
        r = data[k, i]
        fn = cases[k]["fn"]
        inp = (
            schema.alternatives(parse_json(r["text"]), fn)
            if not r["usage"]["cut"]
            else []
        )
        verified = await schema.verify(NAME, k, fn, inp)
        agreement.append(
            dest,
            {
                "function": k,
                "rep": i,
                "author": dependence.digest(r["text"]),
                **verified,
            },
        )

    await run_all([one(*key) for key in sorted(keys - old.keys())])
    results = ledger(dest, ["function", "rep"], keys)
    if results.keys() != keys or any(
        v["author"] != dependence.digest(data[key]["text"])
        for key, v in results.items()
    ):
        raise ValueError("Incomplete or stale native evaluations")
    qs = {}
    trace = {}
    for k, v in cases.items():
        seen = set().union(*(all_calls(v["fn"], p) for p in v["original"]))
        blocked = set(seen)
        family = {}
        counts = Counter()
        for i in range(3):
            row = results[k, i]
            obj = parse_json(data[k, i]["text"])
            base = (
                canon(obj["base"])
                if isinstance(obj, dict) and isinstance(obj.get("base"), list)
                else None
            )
            if base in seen:
                counts["reused_base"] += 1
                continue
            candidates = sorted(
                row["contrasts"],
                key=lambda p: agreement.seed(
                    "typed-fresh-choice", k, i, wire(p["args"])
                ),
            )
            for p in candidates:
                args = {canon(x) for x in p["args"]}
                if seen & args:
                    counts["overlapping_pairs_skipped"] += 1
                    continue
                family[k + "#" + str(i)] = draft(k, v, p)
                seen.update(args)
                if base:
                    seen.add(base)
                break
        if len(family) >= 2:
            qs.update(family)
        trace[k] = {
            "independent_questions": len(family),
            "eligible": len(family) >= 2,
            "original_calls_and_bases": len(blocked),
            "exclusions": dict(counts),
            "native_status": [results[k, i]["status"] for i in range(3)],
        }
    ops = {v["family"] for v in qs.values()}
    files = {v["file"] for v in qs.values()}
    ok = len(ops) >= 5 and len(files) >= 4
    freeze(
        OUT / "supply.json",
        {
            "operations": len(ops),
            "files": len(files),
            "questions": len(qs),
            "advance": ok,
            "operations_attempted": trace,
        },
    )
    freeze(OUT / "questions.json", qs)
    print(
        "Typed question supply",
        len(qs),
        "in",
        len(ops),
        "operations and",
        len(files),
        "files; advance",
        ok,
        flush=True,
    )
    return ok


def design():
    qs = read(OUT / "questions.json")
    sheets = ROOT / "runs/direct-k5/cheatsheets"
    full = (sheets / "commerce.md").read_text()
    if full.strip() != read(sheets / "commerce.json")["answer"].strip():
        raise ValueError("Original sheet differs from the native study record")
    aids = {"base": None, "sheet": full, **read(OUT / "notebooks.json")}
    cfg = {
        "model": MODEL,
        "seed": 606201,
        "samples": 2,
        "budgets": [0, 5],
        "final_effort": 900,
        "tool_effort": 900,
        "window": 65536,
        "source_revision": read(PRIOR / "config.json")["source_revision"],
        "temperature": 1,
        "sheets": {k: dependence.digest(v) if v else None for k, v in aids.items()},
        "questions": dependence.digest(wire(qs)),
    }
    freeze(OUT / "config.json", cfg)
    return qs, aids, cfg


async def main(prepare_only):
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    cases = inputs()
    data = await authors(sampler, cases)
    ok = await questions(cases, data)
    if ok and not prepare_only:
        await rule_transfer.run(NAME, sampler, folder=OUT, experiment=design())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    asyncio.run(main(parser.parse_args().prepare_only))
