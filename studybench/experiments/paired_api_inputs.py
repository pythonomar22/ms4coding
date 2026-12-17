"""Generate data-only input pairs, verify native outputs twice, and freeze a file-disjoint split."""

import asyncio
import json
import math
import re

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..practice import sandbox
from ..practice.corpus import CORPORA
from . import agreement
from ..train import dependence
from . import paired_api_source as source
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

PROMPT = """Study this public function. Propose six pairs of small positional argument lists that probe a real difference in its ordinary data behavior. Within every pair change exactly one argument, preserving arity. Use only JSON scalars, arrays or objects directly acceptable to the unmodified function. Use invented ordinary product values, calendar data, formatting examples or short text, as appropriate. Avoid external resources, code, filenames or commands. If the function requires a non-JSON runtime object and no valid JSON call is possible, return an empty list. Do not give expected results. Return only JSON: {"pairs":[{"a":[...],"b":[...]}]}."""
SKIP_BODY = re.compile(
    r"\b(?:setattr|delattr)\s*\(|\.\s*(?:setdefault|popitem|update)\s*\("
)
MARK = "PAIRED_API_RESULT "
LIMIT = 3500


def canon(v):
    return json.dumps(
        v, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def wire(v):
    """Serialize native inputs without changing the order seen by the implementation."""
    return json.dumps(v, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


def bounded(v, depth=0):
    if depth > 6:
        return False
    if v is None or type(v) is bool:
        return True
    if type(v) in (int, float):
        return abs(v) <= 1_000_000_000_000 and math.isfinite(v)
    if isinstance(v, str):
        return len(v) <= 280 and not any(s in v for s in ("\x00", "../", "file://"))
    if isinstance(v, list):
        return len(v) <= 30 and all(bounded(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return len(v) <= 30 and all(
            isinstance(k, str) and len(k) <= 100 and bounded(x, depth + 1)
            for k, x in v.items()
        )
    return False


def valid(value, fn):
    if not isinstance(value, dict) or not isinstance(value.get("pairs"), list):
        return []
    out = []
    for pair in value["pairs"][:6]:
        if not isinstance(pair, dict):
            continue
        a, b = pair.get("a"), pair.get("b")
        if not (
            isinstance(a, list)
            and isinstance(b, list)
            and fn["required"] <= len(a) == len(b) <= len(fn["params"])
            and bounded(a)
            and bounded(b)
        ):
            continue
        if (
            len(canon([a, b])) > LIMIT
            or sum(canon(x) != canon(y) for x, y in zip(a, b, strict=True)) != 1
        ):
            continue
        out.append([a, b])
    return out


def program(n, fn, inputs):
    encoded = json.dumps(inputs, allow_nan=False, ensure_ascii=True)
    if n != "openbot":
        want = str((CORPORA[n].repo / fn["path"]).resolve())
        return f"""import inspect, importlib, json, os
fn = getattr(importlib.import_module({fn["module"]!r}), {fn["symbol"]!r})
if os.path.realpath(inspect.getsourcefile(fn)) != {want!r}:
    raise RuntimeError('incorrect source module')
args = json.loads({encoded!r})
results = []
for params in args:
    try:
        value = fn(*params)
        raw = json.dumps(value, allow_nan=False)
        if len(raw) > {LIMIT}: raise ValueError('long value')
        results.append({{'ok':True,'value':json.loads(raw)}})
    except Exception as exc:
        results.append({{'ok':False,'error':type(exc).__name__}})
print({MARK!r}+json.dumps(results,allow_nan=False))
"""
    return f"""import {{ {fn["symbol"]} as target }} from {json.dumps(fn["module"])};
const inputs=JSON.parse({json.dumps(encoded)});
function isJson(v, depth=0) {{
  if (depth>15) return false;
  if (v===null || typeof v==='string' || typeof v==='boolean') return true;
  if (typeof v==='number') return Number.isFinite(v);
  if (Array.isArray(v)) return v.every(x=>isJson(x,depth+1));
  if (typeof v!=='object' || ![Object.prototype,null].includes(Object.getPrototypeOf(v))) return false;
  return Object.values(v).every(x=>isJson(x,depth+1));
}}
const results=inputs.map((args) => {{
  try {{
    const value=target(...args);
    if (!isJson(value) || JSON.stringify(value).length>{LIMIT}) throw new TypeError('non-JSON return');
    return {{ok:true,value}};
  }} catch (e) {{return {{ok:false,error:e?.name||'Error'}};}}
}});
console.log({json.dumps(MARK)}+JSON.stringify(results));
"""


async def execute(n, fn, inputs):
    result = await sandbox.run(n, program(n, fn, inputs), timeout=35)
    found = [s[len(MARK) :] for s in result.out.splitlines() if s.startswith(MARK)]
    if result.code or len(found) != 1:
        return {"run_error": result.code, "rows": []}
    parsed = json.loads(found[0])
    if not isinstance(parsed, list) or len(parsed) != len(inputs):
        raise ValueError("Incomplete native result")
    return {"run_error": None, "rows": parsed}


def enroll(pairs, replayed):
    qualified = []
    used = set()
    for a, b in pairs:
        ca, cb = canon(a), canon(b)
        if used.intersection((ca, cb)):
            continue
        ra, rb = replayed[wire(a)], replayed[wire(b)]
        if not (ra["ok"] and rb["ok"]):
            continue
        va, vb = canon(ra["value"]), canon(rb["value"])
        if va == vb or (va in set(map(canon, a)) and vb in set(map(canon, b))):
            continue
        used.update((ca, cb))
        qualified.append({"a": a, "b": b, "outputs": [ra["value"], rb["value"]]})
    return qualified


async def verify(n, fn, pairs):
    if not pairs:
        return {"status": "no_data_pairs", "qualified": []}
    keys = sorted({wire(v) for p in pairs for v in p})
    vals = list(map(json.loads, keys))
    first, second = await run_all(
        [execute(n, fn, vals), execute(n, fn, list(reversed(vals)))]
    )
    if first["run_error"] is not None or second["run_error"] is not None:
        return {
            "status": "runtime_unavailable",
            "qualified": [],
            "codes": [first["run_error"], second["run_error"]],
        }
    left = first["rows"]
    right = second["rows"][::-1]
    if canon(left) != canon(right):
        return {"status": "unstable", "qualified": []}
    records = dict(zip(keys, left, strict=True))
    good = enroll(pairs, records)
    good.sort(
        key=lambda p: agreement.seed(
            "paired-api-assign", n, fn["id"], canon([p["a"], p["b"]])
        )
    )
    return {
        "status": "enrolled" if len(good) >= 2 else "insufficient_contrasts",
        "qualified": good,
        "records": records,
    }


async def study(n, sampler):
    root = source.OUT / n
    cfg = read(root / "config.json")
    funcs = cfg["selected"]
    rootfs = CORPORA[n].repo
    for v in funcs.values():
        current = (
            (rootfs / v["path"]).read_text().splitlines()[v["start"] - 1 : v["end"]]
        )
        if v["source"].strip() not in "\n".join(current):
            raise ValueError("Pinned function text changed")
    prompts = {
        k: PROMPT + "\nRepository: " + n + "\n" + k + "\n" + v["source"]
        for k, v in funcs.items()
        if not SKIP_BODY.search(v["source"])
    }
    freeze(
        root / "input-design.json",
        {
            "model": MODEL,
            "prompt": PROMPT,
            "cap": 4200,
            "temperature": 0.7,
            "excluded_before_calls": sorted(set(funcs) - prompts.keys()),
            "hashes": {k: dependence.digest(v) for k, v in prompts.items()},
        },
    )
    dest = root / "authors.jsonl"
    allowed = {(k,) for k in prompts}
    old = ledger(dest, ["function"], allowed)

    async def one(k):
        seed = agreement.seed("paired-api-inputs", n, k)
        val, cost = await completion(
            sampler, prompts[k], seed, cap=4200, temperature=0.7
        )
        agreement.append(
            dest,
            {
                "function": k,
                "seed": seed,
                "text": val,
                "usage": cost,
                "digest": dependence.digest(prompts[k]),
            },
        )

    await run_all([one(k) for (k,) in sorted(allowed - old.keys())])
    rows = ledger(dest, ["function"], allowed)
    if rows.keys() != allowed or any(
        v["digest"] != dependence.digest(prompts[k])
        or v["seed"] != agreement.seed("paired-api-inputs", n, k)
        for (k,), v in rows.items()
    ):
        raise ValueError("Incomplete or stale authorship")
    pairs = {
        k: valid(parse_json(v["text"]), funcs[k]) if not v["usage"]["cut"] else []
        for (k,), v in rows.items()
    }
    verified_dest = root / "native-ordered.jsonl"
    keys = {(k,) for k in funcs}
    done = ledger(verified_dest, ["function"], keys)

    async def check(k):
        rec = (
            await verify(n, funcs[k], pairs[k])
            if k in prompts
            else {"status": "side_effect", "qualified": []}
        )
        agreement.append(
            verified_dest,
            {
                "function": k,
                "source_sha256": funcs[k]["sha256"],
                "proposal_sha256": dependence.digest(wire(pairs.get(k, []))),
                **rec,
            },
        )

    await run_all([check(k) for (k,) in sorted(keys - done.keys())])
    audited = ledger(verified_dest, ["function"], keys)
    if audited.keys() != keys or any(
        v["source_sha256"] != funcs[k]["sha256"]
        or v["proposal_sha256"] != dependence.digest(wire(pairs.get(k, [])))
        for (k,), v in audited.items()
    ):
        raise ValueError("Native verification ledger mismatch")
    enrolled = {k: v for (k,), v in audited.items() if v["status"] == "enrolled"}
    files = sorted(
        {funcs[k]["path"] for k in enrolled},
        key=lambda p: agreement.seed("paired-api-file-split", n, p),
    )
    reserve = set(files[2::3])
    split = {
        k: ("reserve" if funcs[k]["path"] in reserve else "development")
        for k in sorted(enrolled)
    }
    success = len(enrolled) >= 8 and len(files) >= 5
    stats = {
        "selected": len(funcs),
        "authored": len(rows),
        "enrolled": len(enrolled),
        "source_files": len(files),
        "qualified_pairs": sum(len(v["qualified"]) for v in enrolled.values()),
        "roles": split,
        "status": {
            s: sum(r["status"] == s for r in audited.values())
            for s in sorted({v["status"] for v in audited.values()})
        },
        "study_tokens": {
            z: sum(v["usage"][z] for v in rows.values())
            for z in ("input", "output", "cut")
        },
        "passes_supply": success,
    }
    freeze(root / "summary-ordered.json", stats)
    print(n, stats["enrolled"], len(files), stats["status"], success, flush=True)
    return success


async def main():
    load_dotenv(ROOT / ".env")
    svc = tinker.ServiceClient()
    sampler = await svc.create_sampling_client(base_model=MODEL)
    result = await run_all([study(n, sampler) for n in source.REPOS])
    freeze(
        source.OUT / "analysis/supply-ordered.json",
        {
            "by_repo": dict(zip(source.REPOS, result, strict=True)),
            "advance": all(result),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
