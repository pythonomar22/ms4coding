"""Calibrate abstention on independent study questions before measuring ordinary QA."""

import argparse
import asyncio
import re
from collections import Counter

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement, source_notes
from ..train import dependence
from . import (
    explanation_pool as pool,
)
from . import (
    practice_memory as memory,
)
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/selective-notes-v1"
ROLES = ("index", "calibrate", "test")
EXCLUDE = {
    "InMemoryMemoryStore.clear",
    "install_memory_routes.delete_memory_fact",
    "install_memory_routes.get_memory",
    "createRoutineStore.loadOwned",
    "createRoutineStore.reapAbandonedRuns",
    "createRoutineStore.remove",
    "createRoutineStore.withEnabledCapLock",
    "EagerDispatcher.cancel",
}
PROMPT = """Write one brief, realistic question an ordinary colleague might ask about this product's observable behavior. Focus on a specific situation and what the user would see. Use everyday words. Omit code identifiers, file names, code syntax, answer hints, and requests to implement anything. Do not presuppose the answer. Use a single question ending with a question mark, no preamble. The following private study note is background. Do not mention the note."""


def bank_for(name):
    rows = pool.read(source_notes.OUT / name / "bank.json")
    return {k: r for k, r in rows.items() if r["qual"] not in EXCLUDE}


def symbol_strings(qual):
    leaf = qual.rsplit(".", 1)[-1]
    choices = [qual] if "." in qual else []
    if len(leaf) >= 4 and ("_" in leaf or re.search(r"[a-z][A-Z]", leaf)):
        choices.append(leaf)
    return choices


def named_hits(bank, question):
    tokens = set(re.findall(r"[\w$]+(?:\.[\w$]+)*", question.lower()))
    tokens.update(t.rsplit(".", 1)[-1] for t in list(tokens))
    # A complete qualified name takes precedence over its ambiguous bare component.
    qualified = [
        k for k, r in bank.items() if "." in r["qual"] and r["qual"].lower() in tokens
    ]
    if qualified:
        return qualified
    return [
        k
        for k, r in bank.items()
        if any(s.lower() in tokens for s in symbol_strings(r["qual"]))
    ]


def eligible_question(answer, qual, cut):
    q = answer.strip().strip('"').strip()
    if (
        cut
        or not (20 <= len(q) <= 540)
        or q.count("?") != 1
        or not q.endswith("?")
        or "\n" in q
    ):
        return None
    if re.search(r"`|[/\\]|\w_\w|[a-z][A-Z]", q):
        return None
    return None if named_hits({"target": {"qual": qual}}, q) else q


async def author(name, sampler):
    bank = bank_for(name)
    root = OUT / name
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "prompt": PROMPT,
            "roles": list(ROLES),
            "temperature": 0.8,
            "bank": {k: dependence.digest(r["note"]) for k, r in bank.items()},
        },
    )
    expected = {(k, role) for k in bank for role in ROLES}
    dest = root / "questions.jsonl"
    old = ledger(dest, ["id", "role"], expected)

    async def one(k, role):
        record = bank[k]
        note = record["note"]
        for s in sorted(
            {record["qual"], record["qual"].split(".")[-1], record["path"]},
            key=len,
            reverse=True,
        ):
            note = re.sub(
                r"(?<!\w)" + re.escape(s) + r"(?!\w)",
                "this operation",
                note,
                flags=re.IGNORECASE,
            )
        ans, usage = await pool.completion(
            sampler,
            PROMPT + "\n\n" + note,
            agreement.seed("study-prototype-v1", name, k, role),
            2200,
            temperature=0.8,
        )
        agreement.append(
            dest,
            {
                "id": k,
                "role": role,
                "question": eligible_question(ans, record["qual"], usage["cut"]),
                "raw": ans,
                "usage": usage,
            },
        )

    results = await asyncio.gather(
        *(one(*key) for key in sorted(expected - old.keys())), return_exceptions=True
    )
    for r in results:
        if isinstance(r, BaseException):
            raise r
    if ledger(dest, ["id", "role"], expected).keys() != expected:
        raise ValueError("Missing study calls")


def study_data(name):
    bank = bank_for(name)
    keys = {(k, r) for k in bank for r in ROLES}
    rows = ledger(OUT / name / "questions.jsonl", ["id", "role"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete study")
    chosen = {role: {} for role in ROLES}
    for k in sorted(bank):
        seen = set()
        for role in ROLES:
            q = rows[k, role]["question"]
            if q:
                norm = " ".join(memory.terms(q))
                if norm not in seen:
                    chosen[role][k] = q
                    seen.add(norm)
    return bank, chosen


def candidate(bank, indexed, q):
    if not bank:
        return None, 0.0
    prose = memory.rank(bank, q)
    questions = memory.rank(
        {k: {"stem": v} for k, v in indexed.items() if k in bank}, q
    )
    if not questions or prose[0][0] != questions[0][0]:
        return None, 0.0
    margins = []
    for ranking in (prose, questions):
        first = ranking[0][1]
        second = ranking[1][1] if len(ranking) > 1 else 0
        if first <= second:
            return None, 0.0
        margins.append((first - second) / first)
    return prose[0][0], min(margins)


def records(bank, chosen, role):
    rows = []
    for k, q in sorted(chosen[role].items()):
        family = bank[k]["qual"].rsplit(".", 1)[-1]
        for present in (True, False):
            frame = (
                bank
                if present
                else {
                    key: r
                    for key, r in bank.items()
                    if r["qual"].rsplit(".", 1)[-1] != family
                }
            )
            selected, margin = candidate(frame, chosen["index"], q)
            rows.append(
                {"target": k, "present": present, "choice": selected, "margin": margin}
            )
    return rows


def stats(rows, threshold):
    counts = Counter()
    for r in rows:
        counts["present" if r["present"] else "absent"] += 1
        if threshold is None or r["choice"] is None or r["margin"] < threshold:
            continue
        if not r["present"]:
            counts["false_absent"] += 1
        elif r["choice"] == r["target"]:
            counts["correct"] += 1
        else:
            counts["incorrect_present"] += 1
    c = {
        k: counts[k]
        for k in ("correct", "incorrect_present", "false_absent", "present", "absent")
    }
    accepted = c["correct"] + c["incorrect_present"] + c["false_absent"]
    return {
        **c,
        "accepted": accepted,
        "precision": c["correct"] / max(1, accepted),
        "recall": c["correct"] / max(1, c["present"]),
        "false_accept_rate": c["false_absent"] / max(1, c["absent"]),
    }


def fit(rows):
    valid = []
    for threshold in sorted({r["margin"] for r in rows if r["choice"] is not None}):
        s = stats(rows, threshold)
        if s["precision"] >= 0.8 and s["false_accept_rate"] <= 0.1:
            valid.append((s["correct"], threshold))
    return max(valid)[1] if valid else None


def report(name):
    root = OUT / name
    bank, chosen = study_data(name)
    cal = records(bank, chosen, "calibrate")
    threshold = fit(cal)
    freeze(
        root / "cutoff.json",
        {"threshold": threshold, "calibration": stats(cal, threshold), "records": cal},
    )
    test = records(bank, chosen, "test")
    s = stats(test, threshold)
    result = {
        "threshold": threshold,
        "calibration": stats(cal, threshold),
        "test": s,
        "eligible": len(bank),
        "valid_distinct": {k: len(v) for k, v in chosen.items()},
        "advance": s["correct"] >= 6
        and s["precision"] >= 0.75
        and s["false_accept_rate"] <= 0.15,
    }
    freeze(root / "test.json", {"rows": test, **result})
    print(name, result, flush=True)
    return result


def select(bank, index, q, threshold):
    hits = named_hits(bank, q)
    if hits:
        return hits[0] if len(hits) == 1 else None
    if threshold is None:
        return None
    k, margin = candidate(bank, index, q)
    return k if k and margin >= threshold else None


async def main(report_only):
    if not report_only:
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        results = await asyncio.gather(
            *(author(n, sampler) for n in agreement.REPOS), return_exceptions=True
        )
        for r in results:
            if isinstance(r, BaseException):
                raise r
    results = {n: report(n) for n in agreement.REPOS}
    freeze(
        OUT / "analysis" / "decision.json",
        {
            "repositories": results,
            "advance": all(r["advance"] for r in results.values()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
