"""Inspect public input schemas and compare typed practice generation to a signature-only control."""

import asyncio
import copy
import json
from collections import Counter
from pathlib import Path

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import sandbox
from ..practice.corpus import CORPORA
from . import agreement, paired_api_inputs, paired_api_source
from ..train import dependence, render
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/schema-guided-study-v1"
REPOS = ("commerce", "dspy")
ARMS = ("signature", "schema")
MARK = "SCHEMA_STUDY_RESPONSE "
PROMPT = """Your study harness first validates and converts each positional JSON argument to its declared Python type, then calls this public operation on the constructed objects. Propose ordinary product or library data that will run and exhibit a concrete behavioral difference. Return one compact base arguments array and six changes. Each change names one existing scalar inside the base arguments; substituting its two alternative values should produce different observable results beyond merely copying that value. Choose varied alternatives so usable contrasts need not share an input. Use all required fields. No external resources, code, commands, secrets, expected answers, or explanations. Use JSON only: {"base":[...],"changes":[{"path":[0,"some_field"],"a":...,"b":...}]}. Integer path elements index arrays, string elements index objects. If it is infeasible, return {"base":[],"changes":[]}."""


async def call(n, fn, inputs=None):
    request = {
        "module": fn["module"],
        "symbol": fn["symbol"],
        "params": fn["params"],
        "file": str((CORPORA[n].repo / fn["path"]).resolve()),
    }
    if inputs is not None:
        request["inputs"] = inputs
    driver = Path(__file__).with_name("schema_runtime.py").read_text()
    prog = (
        driver
        + "\nprint("
        + repr(MARK)
        + "+json.dumps(request(json.loads("
        + repr(json.dumps(request))
        + ")),allow_nan=False))"
    )
    result = await sandbox.run(n, prog, timeout=40)
    lines = [s[len(MARK) :] for s in result.out.splitlines() if s.startswith(MARK)]
    if result.code or len(lines) != 1:
        return {
            "status": "runtime_unavailable",
            "exit_code": result.code,
            "detail": result.err[-300:],
        }
    return json.loads(lines[0])


async def inspect(n, funcs):
    root = OUT / n
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "inspection.jsonl"
    keys = {(k,) for k in funcs}
    old = ledger(dest, ["function"], keys)

    async def one(k):
        fn = funcs[k]
        if (
            paired_api_inputs.SKIP_BODY.search(fn["source"])
            or "config" in fn["symbol"].lower()
        ):
            v = {"status": "side_effect_or_config"}
        else:
            v = await call(n, fn)
        if (
            v["status"] == "eligible"
            and len(render.TOKENIZER.encode_ordinary(json.dumps(v["schemas"]))) > 5500
        ):
            v = {"status": "schema_too_large"}
        agreement.append(dest, {"function": k, "source": fn["sha256"], **v})

    await run_all([one(k) for (k,) in sorted(keys - old.keys())])
    rows = ledger(dest, ["function"], keys)
    if rows.keys() != keys or any(
        r["source"] != funcs[k]["sha256"] for (k,), r in rows.items()
    ):
        raise ValueError("Incomplete type inspection")
    return {k: v for (k,), v in rows.items()}


def alternatives(obj, fn):
    if not isinstance(obj, dict):
        return []
    base, changes = obj.get("base"), obj.get("changes")
    if not (
        isinstance(base, list)
        and fn["required"] <= len(base) <= len(fn["params"])
        and paired_api_inputs.bounded(base)
        and len(paired_api_inputs.canon(base)) <= 5000
        and isinstance(changes, list)
    ):
        return []
    pairs = []
    for change in changes[:6]:
        if not isinstance(change, dict) or not {"a", "b", "path"} <= change.keys():
            continue
        p = change["path"]
        values = [change["a"], change["b"]]
        if (
            not isinstance(p, list)
            or not 1 <= len(p) <= 7
            or any(
                isinstance(x, (list, dict)) or not paired_api_inputs.bounded(x)
                for x in values
            )
        ):
            continue
        if paired_api_inputs.canon(values[0]) == paired_api_inputs.canon(values[1]):
            continue
        pair = []
        for value in values:
            candidate = copy.deepcopy(base)
            obj = candidate
            for key in p:
                if (
                    isinstance(obj, list)
                    and type(key) is int
                    and 0 <= key < len(obj)
                    or isinstance(obj, dict)
                    and isinstance(key, str)
                    and key in obj
                ):
                    parent, obj = obj, obj[key]
                else:
                    break
            else:
                if not isinstance(obj, (list, dict)):
                    parent[p[-1]] = value
                    pair.append(candidate)
        if len(pair) == 2:
            pairs.append({"args": pair, "path": p, "edits": values})
    return pairs


def leaves(v, path=()):
    if isinstance(v, dict):
        return {k: x for p, y in v.items() for k, x in leaves(y, (*path, p)).items()}
    if isinstance(v, list):
        return {k: x for i, y in enumerate(v) for k, x in leaves(y, (*path, i)).items()}
    return {path: v} if len(paired_api_inputs.canon(v)) <= 240 else {}


def contrast(n, k, pair, values):
    a, b = [leaves(v) for v in values]
    edits = [paired_api_inputs.canon(x) for x in pair["edits"]]
    choices = [
        p
        for p in a.keys() & b.keys()
        if paired_api_inputs.canon(a[p]) != paired_api_inputs.canon(b[p])
        and [paired_api_inputs.canon(a[p]), paired_api_inputs.canon(b[p])] != edits
    ]
    if not choices:
        return None
    p = min(
        choices,
        key=lambda x: agreement.seed(
            "typed-api-output", n, k, paired_api_inputs.canon(x)
        ),
    )
    return {**pair, "output_path": list(p), "outputs": [a[p], b[p]]}


async def verify(n, k, fn, pairs):
    canon = paired_api_inputs.canon
    wire = paired_api_inputs.wire
    keys = sorted({wire(x) for p in pairs for x in p["args"]})
    if not keys:
        return {"status": "no_data", "contrasts": [], "errors": {}}
    inputs = list(map(json.loads, keys))
    first, last = await run_all(
        [call(n, fn, inputs), call(n, fn, list(reversed(inputs)))]
    )
    if first["status"] != "executed" or last["status"] != "executed":
        return {"status": "unavailable", "contrasts": [], "errors": {}}
    if canon(first["records"]) != canon(last["records"][::-1]):
        return {"status": "unstable", "contrasts": [], "errors": {}}
    rows = dict(zip(keys, first["records"], strict=True))
    used = set()
    retained = []
    for pair in sorted(
        pairs, key=lambda p: agreement.seed("typed-api-pair", n, k, canon(p["args"]))
    ):
        a, b = map(wire, pair["args"])
        normalized = {canon(x) for x in pair["args"]}
        if used.intersection(normalized) or not (rows[a]["ok"] and rows[b]["ok"]):
            continue
        result = contrast(n, k, pair, [rows[a]["value"], rows[b]["value"]])
        if result:
            used.update(normalized)
            retained.append(result)
    return {
        "status": "enrolled" if len(retained) >= 2 else "insufficient",
        "contrasts": retained,
        "errors": dict(Counter(r["error"] for r in rows.values() if not r["ok"])),
        "tried_inputs": len(keys),
    }


async def study(n, sampler):
    root = OUT / n
    source = read(paired_api_source.OUT / n / "config.json")
    funcs = source["selected"]
    all_types = await inspect(n, funcs)
    eligible = {k: v for k, v in all_types.items() if v["status"] == "eligible"}
    prompts = {}
    for k, v in eligible.items():
        stem = (
            PROMPT
            + "\nRepository: "
            + n
            + "\n"
            + k
            + "\n"
            + funcs[k]["source"]
            + "\nDeclared types: "
            + json.dumps(v["types"])
        )
        for a in ARMS:
            prompts[k, a] = stem + (
                "\nComplete input schemas: "
                + json.dumps(v["schemas"], ensure_ascii=False)
                if a == "schema"
                else ""
            )
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "source_revision": source["revision"],
            "runtime_sha256": dependence.digest(
                Path(__file__).with_name("schema_runtime.py").read_text()
            ),
            "eligible": sorted(eligible),
            "prompt": PROMPT,
            "temperature": 0.7,
            "cap": 6500,
            "prompt_hashes": {
                k: {a: dependence.digest(prompts[k, a]) for a in ARMS} for k in eligible
            },
        },
    )
    print(
        n,
        "typed eligible",
        len(eligible),
        dict(Counter(v["status"] for v in all_types.values())),
        flush=True,
    )
    dest = root / "authors.jsonl"
    old = ledger(dest, ["function", "arm"], set(prompts))

    async def one(k, a):
        seed = agreement.seed("typed-study-proposals", n, k)
        txt, usage = await completion(
            sampler, prompts[k, a], seed, cap=6500, temperature=0.7
        )
        agreement.append(
            dest,
            {
                "function": k,
                "arm": a,
                "text": txt,
                "usage": usage,
                "seed": seed,
                "digest": dependence.digest(prompts[k, a]),
            },
        )

    await run_all([one(*k) for k in sorted(prompts.keys() - old.keys())])
    rows = ledger(dest, ["function", "arm"], set(prompts))
    if rows.keys() != prompts.keys() or any(
        v["digest"] != dependence.digest(prompts[k, a])
        or v["seed"] != agreement.seed("typed-study-proposals", n, k)
        for (k, a), v in rows.items()
    ):
        raise ValueError("Incomplete authoring")
    native = root / "native-ordered.jsonl"
    old = ledger(native, ["function", "arm"], set(prompts))

    async def ver(k, a):
        r = rows[k, a]
        pairs = (
            alternatives(parse_json(r["text"]), funcs[k])
            if not r["usage"]["cut"]
            else []
        )
        result = await verify(n, k, funcs[k], pairs)
        agreement.append(
            native,
            {
                "function": k,
                "arm": a,
                "author_sha256": dependence.digest(r["text"]),
                **result,
            },
        )

    await run_all([ver(*k) for k in sorted(prompts.keys() - old.keys())])
    results = ledger(native, ["function", "arm"], set(prompts))
    if results.keys() != rows.keys() or any(
        v["author_sha256"] != dependence.digest(rows[k]["text"])
        for k, v in results.items()
    ):
        raise ValueError("Incomplete typed native results")
    counts = {}
    for a in ARMS:
        enrolled = [k for k in eligible if results[k, a]["status"] == "enrolled"]
        counts[a] = {
            "enrolled": len(enrolled),
            "source_files": len({funcs[k]["path"] for k in enrolled}),
            "cases": enrolled,
            "contrasts": sum(len(results[k, a]["contrasts"]) for k in eligible),
            "statuses": dict(Counter(results[k, a]["status"] for k in eligible)),
            "errors": dict(
                sum((Counter(results[k, a]["errors"]) for k in eligible), Counter())
            ),
            "usage": {
                m: sum(rows[k, a]["usage"][m] for k in eligible)
                for m in ("input", "output", "cut")
            },
        }
    passed = (
        counts["schema"]["enrolled"] >= 6
        and counts["schema"]["source_files"] >= 4
        and counts["schema"]["enrolled"] >= counts["signature"]["enrolled"] + 3
    )
    freeze(
        root / "summary-ordered.json",
        {
            "selected": len(funcs),
            "eligible": len(eligible),
            "inspection": dict(Counter(v["status"] for v in all_types.values())),
            "arms": counts,
            "passes_commerce_criterion": passed if n == "commerce" else None,
        },
    )
    print(n, "enrolled", {a: v["enrolled"] for a, v in counts.items()}, flush=True)
    return passed


async def main():
    load_dotenv(ROOT / ".env")
    svc = tinker.ServiceClient()
    sampler = await svc.create_sampling_client(base_model=MODEL)
    values = await run_all([study(n, sampler) for n in REPOS])
    freeze(
        OUT / "analysis/supply-ordered.json",
        {"commerce_supply_pass": values[REPOS.index("commerce")]},
    )


if __name__ == "__main__":
    asyncio.run(main())
