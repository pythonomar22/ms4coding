"""Consolidate the original study into two short, evidence-matched notebooks per repository."""

import asyncio
import json
import re

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from . import agreement
from ..train import dependence, render
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/condensed-cheatsheets-v1"
NAMES = (*agreement.REPOS, "dspy")
DRAWS = ("A", "B")
BUDGET = 320
EXCLUDE = re.compile(
    r"credential|authentic|authoriz|oauth|pass(word|phrase)|secret|api.?key|shell|command.line|npm (run|install)|pnpm |npx |curl |docker|sudo |\.env|ssh |git clone|pip install|https?://|gateway|firewall|sandbox|arbitrary code|fencing|injection|malware|exploit|bypass|backdoor|token.cache|private.key|capabilit|privileg|permission|isolation|remote.exec|network.access|execute.*command|system.prompt",
    re.IGNORECASE,
)
AUTHOR = """Consolidate this model-written repository notebook before the user asks any questions. Prioritize broadly useful distinctions, concrete behaviors, or locations that save another engineer from guessing. Preserve useful detail about ordinary product or library behavior. Start with the most valuable fact. Use no setup commands, security mechanisms, or external facts. Return a JSON object with an entries array of twelve objects. Each object must have a concise standalone note, a line (the supplied line number), and a quote copied exactly from the corresponding original line (a complete, self-contained supporting fragment). Use different facts and lines wherever possible. Each note and quote should stand alone and be compact, preferably 15–35 tokens. The published notebook can hold only 320 tokens. Do not include evaluations, quiz questions, grades, or a strategy for a particular budget."""
REVIEW = """Check each proposed note against its exact quote and the original sheet line. For every candidate return its integer id and supported (boolean). Mark true only if the note expresses a useful, specific ordinary product or library fact supported by the line and if the quote itself conveys this information to a reader. Omit ambiguous claims and standalone installation instructions. Judge faithfulness to these lines. Return only JSON with a reviews array."""


def source(n):
    p = ROOT / "runs/direct-k5/cheatsheets"
    sheet = (p / (n + ".md")).read_text()
    record = read(p / (n + ".json"))
    if (
        record["answer"].strip() != sheet.strip()
        or record["commit"] != CODEBASES[n].commit
        or record["tool_calls"] != 50
    ):
        raise ValueError("Original notebook provenance differs")
    eligible = {}
    title = ""
    fenced = False
    for i, line in enumerate(sheet.splitlines(), 1):
        trimmed = line.strip()
        if trimmed.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or not trimmed:
            continue
        if trimmed.startswith("#"):
            title = trimmed.lstrip("# ").strip()
            continue
        if not EXCLUDE.search(title + " " + trimmed):
            eligible[i] = (title, trimmed)
    return sheet, eligible


def conform(obj, lines):
    entries = obj.get("entries") if isinstance(obj, dict) else None
    if not isinstance(entries, list):
        return []
    valid = []
    seen = set()
    for v in entries[:16]:
        if (
            not isinstance(v, dict)
            or type(v.get("line")) is not int
            or v["line"] not in lines
        ):
            continue
        q = v.get("quote")
        t = v.get("note")
        if not isinstance(q, str) or not isinstance(t, str):
            continue
        q, t = q.strip(), t.strip()
        if not (
            t
            and len(q) >= 10
            and q in lines[v["line"]][1]
            and q not in seen
            and not EXCLUDE.search(q + " " + t)
        ):
            continue
        seen.add(q)
        valid.append({"line": v["line"], "quote": q, "note": t})
    return valid


def pack(rows):
    selected = []
    used = {}
    seen = set()
    for r in rows:
        if not r["supported"] or r["note"] in seen or used.get(r["line"], 0) >= 2:
            continue
        combined = [*selected, r]
        if any(tokens(make_text(combined, key)) > BUDGET for key in ("quote", "note")):
            continue
        seen.add(r["note"])
        selected.append(r)
        used[r["line"]] = used.get(r["line"], 0) + 1
    return selected


def make_text(rows, key):
    return "\n".join("- " + r[key] for r in rows)


def tokens(text):
    return len(render.TOKENIZER.encode_ordinary(text))


async def review_entries(s, n, d, valid, lines, namespace):
    supplied = [
        {**v, "id": i, "original": lines[v["line"]][1]} for i, v in enumerate(valid)
    ]
    approved = {}
    attempts = []
    if supplied:
        msg = REVIEW + "\n" + json.dumps(supplied, ensure_ascii=False)
        for j in range(2):
            ans, u = await completion(
                s, msg, agreement.seed(namespace, n, d, j), cap=7000
            )
            obj = parse_json(ans)
            attempts.append({"text": ans, "usage": u})
            group = obj.get("reviews") if isinstance(obj, dict) else None
            if u["cut"] or not isinstance(group, list):
                continue
            decisions = {
                r["id"]: r["supported"]
                for r in group
                if isinstance(r, dict)
                and type(r.get("id")) is int
                and type(r.get("supported")) is bool
            }
            if set(decisions) == set(range(len(valid))) and len(group) == len(valid):
                approved = decisions
                break
            msg += "\nReturn exactly one review for every id above, with true or false."
    checked = [{**v, "supported": approved.get(i, False)} for i, v in enumerate(valid)]
    return {
        "edition": d,
        "rows": checked,
        "attempts": attempts,
        "complete": len(approved) == len(valid),
    }


def publish(records, reviews):
    books = {}
    for d in DRAWS:
        retained = pack(reviews[d,]["rows"])
        note, quote = make_text(retained, "note"), make_text(retained, "quote")
        books[d] = {
            "rewrite": note,
            "extract": quote,
            "note_tokens": tokens(note),
            "quote_tokens": tokens(quote),
            "retained": retained,
            "proposed_valid": len(records[d,]["valid"]),
            "reader_supported": sum(r["supported"] for r in reviews[d,]["rows"]),
            "qualifies": len(retained) >= 4 and min(tokens(note), tokens(quote)) >= 100,
        }
    return books


async def study(n, s):
    root = OUT / n
    original, lines = source(n)
    source_text = "\n".join(
        f"[{i}] ({section}) {v}" for i, (section, v) in lines.items()
    )
    prompt = AUTHOR + "\nRepository: " + n + "\n" + source_text
    freeze(
        root / "config.json",
        {
            "revision": CODEBASES[n].commit,
            "model": MODEL,
            "original_sheet": dependence.digest(original),
            "eligible_lines": list(lines),
            "author_prompt": dependence.digest(prompt),
            "review": REVIEW,
            "limit": BUDGET,
            "author_cap": 8500,
            "author_temperature": 0.7,
            "review_cap": 7000,
            "editions": list(DRAWS),
        },
    )
    dest = root / "authors.jsonl"
    keys = {(d,) for d in DRAWS}
    old = ledger(dest, ["edition"], keys)

    async def author(d):
        text, u = await completion(
            s,
            prompt,
            agreement.seed("condense-original-study", n, d),
            cap=8500,
            temperature=0.7,
        )
        pairs = conform(parse_json(text), lines) if not u["cut"] else []
        agreement.append(dest, {"edition": d, "text": text, "usage": u, "valid": pairs})

    await run_all([author(d) for (d,) in sorted(keys - old.keys())])
    records = ledger(dest, ["edition"], keys)
    review = root / "review.jsonl"
    done = ledger(review, ["edition"], keys)

    async def check(d):
        rec = await review_entries(
            s, n, d, records[d,]["valid"], lines, "condensed-study-review"
        )
        agreement.append(review, rec)

    await run_all([check(d) for (d,) in sorted(keys - done.keys())])
    reviews = ledger(review, ["edition"], keys)
    if reviews.keys() != keys or records.keys() != keys:
        raise ValueError("Incomplete study")
    books = publish(records, reviews)
    usage = {
        k: sum(
            records[d,]["usage"][k]
            + sum(x["usage"][k] for x in reviews[d,]["attempts"])
            for d in DRAWS
        )
        for k in ("input", "output", "cut")
    }
    ok = all(v["qualifies"] for v in books.values())
    freeze(
        root / "study.json",
        {
            "editions": books,
            "study_tokens": usage,
            "eligible_lines": len(lines),
            "original_tokens": tokens(original),
            "qualifies": ok,
        },
    )
    print(
        n,
        "eligible lines",
        len(lines),
        "editions",
        [
            (d, len(b["retained"]), b["note_tokens"], b["quote_tokens"])
            for d, b in books.items()
        ],
        "qualifies",
        ok,
        flush=True,
    )
    return ok


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    values = await run_all([study(n, s) for n in NAMES])
    qualifies = dict(zip(NAMES, values, strict=True))
    freeze(
        OUT / "analysis/supply.json",
        {
            "eligible": qualifies,
            "applications": all(qualifies[n] for n in agreement.REPOS),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
