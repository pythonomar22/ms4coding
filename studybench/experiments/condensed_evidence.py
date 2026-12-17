"""Create matched notes from standalone evidence chosen from the original self-written sheet."""

import asyncio
import json
import re

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement
from ..train import dependence
from . import condensed_sheets as first
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/condensed-cheatsheets-evidence-first-v1"
WRITER = """Each numbered excerpt below was selected during a prior study of this repository. Based only on each excerpt and its section, write one precise, standalone reference entry for a colleague about ordinary repository behavior. Capture useful relationships and preserve relevant names. Prefer 15–30 tokens. If the excerpt is too ambiguous to say what happens, leave its note empty. One fact per excerpt, supported in full by the excerpt. Do not add setup instructions or security mechanisms. Return JSON with a facts array: each object has the original integer id and a string note. Return every id exactly once."""
BOUNDARY = re.compile(r"(?<=[.;!?])\s+")


def recovered(row, lines):
    if row["usage"]["cut"]:
        return []
    obj = parse_json(row["text"])
    if not isinstance(obj, dict) or not isinstance(obj.get("entries"), list):
        return []
    items = []
    for v in obj["entries"]:
        if isinstance(v, dict) and set(v) == {"n", "l", "q"}:
            v = {"note": v["n"], "line": v["l"], "quote": v["q"]}
        items.append(v)
    return first.conform({"entries": items}, lines)


def span(line, quote):
    i = line.index(quote)
    ends = [x.span() for x in BOUNDARY.finditer(line)]
    a = max((b for _, b in ends if b <= i), default=0)
    b = min((a for a, _ in ends if a >= i + len(quote)), default=len(line))
    passage = line[a:b].strip()
    if passage.startswith("- ") and not quote.startswith("- "):
        passage = passage[2:]
    if quote not in passage or passage not in line:
        raise ValueError("Extracted text differs from the original")
    return passage if first.tokens(passage) <= 128 else quote


async def study(n, s):
    root = OUT / n
    original, lines = first.source(n)
    keys = {(d,) for d in first.DRAWS}
    old = ledger(first.OUT / n / "authors.jsonl", ["edition"], keys)
    candidates = {}
    prompts = {}
    for d in first.DRAWS:
        v = recovered(old[d,], lines)
        candidates[d] = [
            {"line": r["line"], "quote": span(lines[r["line"]][1], r["quote"])}
            for r in v
        ]
        items = [
            {"id": i, "section": lines[r["line"]][0], "excerpt": r["quote"]}
            for i, r in enumerate(candidates[d])
        ]
        prompts[d] = (
            WRITER + "\nRepository: " + n + "\n" + json.dumps(items, ensure_ascii=False)
        )
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "original": dependence.digest(original),
            "source_fingerprint": {
                d: dependence.digest(old[d,]["text"]) for d in first.DRAWS
            },
            "prompts": {d: dependence.digest(v) for d, v in prompts.items()},
            "limit": first.BUDGET,
            "excerpt_limit": 128,
            "candidate_counts": {d: len(v) for d, v in candidates.items()},
            "writer": WRITER,
            "review": first.REVIEW,
        },
    )
    dest = root / "authors.jsonl"
    stored = ledger(dest, ["edition"], keys)

    async def one(d):
        responses = []
        mapped = {}
        for j in range(2):
            prompt = prompts[d] + (
                "\nGive one id and note per input using exactly those field names."
                if j
                else ""
            )
            res, u = await completion(
                s,
                prompt,
                agreement.seed("excerpt-before-note", n, d, j),
                cap=6000,
                temperature=0.5,
            )
            responses.append({"text": res, "usage": u})
            obj = parse_json(res)
            group = obj.get("facts") if isinstance(obj, dict) else None
            if u["cut"] or not isinstance(group, list):
                continue
            m = {
                entry["id"]: entry["note"].strip()
                for entry in group
                if isinstance(entry, dict)
                and type(entry.get("id")) is int
                and isinstance(entry.get("note"), str)
            }
            if len(group) == len(candidates[d]) and set(m) == set(
                range(len(candidates[d]))
            ):
                mapped = m
                break
        valid = [
            {**row, "note": mapped[i]}
            for i, row in enumerate(candidates[d])
            if mapped.get(i) and not first.EXCLUDE.search(mapped[i])
        ]
        agreement.append(dest, {"edition": d, "valid": valid, "attempts": responses})

    await run_all([one(d) for (d,) in keys - stored.keys()])
    records = ledger(dest, ["edition"], keys)
    rev = root / "review.jsonl"
    saved = ledger(rev, ["edition"], keys)

    async def review(d):
        r = await first.review_entries(
            s, n, d, records[d,]["valid"], lines, "excerpt-before-note-review"
        )
        agreement.append(rev, r)

    await run_all([review(d) for (d,) in keys - saved.keys()])
    reviews = ledger(rev, ["edition"], keys)
    if records.keys() != keys or reviews.keys() != keys:
        raise ValueError("Incomplete evidence-first study")
    books = first.publish(records, reviews)
    ok = all(v["qualifies"] for v in books.values())
    usage = {
        m: sum(
            c["usage"][m]
            for d in first.DRAWS
            for c in [*records[d,]["attempts"], *reviews[d,]["attempts"]]
        )
        for m in ("input", "output", "cut")
    }
    freeze(
        root / "study.json",
        {
            "editions": books,
            "qualifies": ok,
            "additional_tokens": usage,
            "original_consolidation_tokens": read(first.OUT / n / "study.json")[
                "study_tokens"
            ],
        },
    )
    print(
        n,
        "qualifies",
        ok,
        {
            d: (len(v["retained"]), v["note_tokens"], v["quote_tokens"])
            for d, v in books.items()
        },
        flush=True,
    )
    return ok


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    vals = await run_all([study(n, s) for n in first.NAMES])
    outcomes = dict(zip(first.NAMES, vals, strict=True))
    freeze(
        OUT / "analysis/supply.json",
        {
            "eligible": outcomes,
            "applications": all(outcomes[n] for n in agreement.REPOS),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
