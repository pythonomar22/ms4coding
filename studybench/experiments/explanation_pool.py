"""Freeze routine held-out behavior sites, author source-grounded Q&A and calibrate the blind rubric judge."""

import argparse
import asyncio
import json
from collections import defaultdict
from statistics import fmean

import tinker
from dotenv import load_dotenv
from tinker import types

from .. import grade as rubric
from ..config import CODEBASES, MODEL, ROOT
from ..practice.corpus import CORPORA
from . import agreement, effort_pool
from ..train import data, dependence, render
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/explanatory-transfer-v1"
ALLOWED = {
    "commerce": {
        "matches_any",
        "result_text",
        "JsonFileMemoryStore",
        "partial_signature",
        "close_open_tool_uses",
        "ClockContext._known_zone",
        "MemorySeeder.seed_at_boot",
        "_rebase",
        "MockRetailMerchant._assert_storefront_consistency",
        "MockTravel.date_flex_strip",
        "print_turn",
        "_catalog",
        "TicketingToolExecutor",
    },
    "openbot": {
        "cullStagedAttachments",
        "createChannelStore.makeChannel",
        "forgetSettledSummaries",
        "pickFromRoster",
        "runtimeModelForEnvironment",
        "nextOccurrence",
        "userContent",
    },
}
AUTHOR = """Write a realistic colleague's open-ended question about ordinary product behavior in this repository, based only on the verified observation and source excerpt below. Ask about the situation and its observable outcome or reason. Omit the answer, options, leading hints, line numbers, marked lines, requests for code and references to this study. Give the two distinct pieces of behavior needed for a complete answer. Both claims must answer what the question actually asks. Each needs a short exact literal quote from the provided source excerpt. Write a precise gold answer and a plausible wrong answer that contradicts the key behavior of both claims. Return exactly a JSON object with question, gold, wrong and claims (two objects each with statement and quote). No other text."""
REVIEW = """Review this draft question, code excerpt, verified observation and proposed grading materials. Respond with a JSON object having four boolean fields: neutral (the question gives enough context but does not give away the answers and does not ask for code), supported (both claims and gold are supported by the code and observed behavior), relevant (both claims are distinct, specific and needed to answer this question), wrong_foil (the foil is wrong on both claims). Include one short reason. Judge it as an ordinary application-behavior question. Do not rewrite it."""


def read(p):
    return json.loads(p.read_text())


def sites(name):
    ids = set(read(effort_pool.OUT / name / "evaluation-tasks.json"))
    defs = {
        t.defs[0]["id"]: t.defs[0]
        for t in data.tasks(name)
        if t.id in ids and t.defs[0]["qual"] in ALLOWED[name]
    }
    df = defaultdict(list)
    for line in CORPORA[name].out("catalog", "verified.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["def"] in defs and r["decisive"] and not r["problems"]:
            df[r["def"]].append(r)
    records = {}
    for d, group in df.items():
        chosen = set()
        facts = set()
        for r in sorted(
            group,
            key=lambda v: agreement.seed(
                "behavior-qa-v1", name, v["path"], v["line"], v["kind"]
            ),
        ):
            if r["line"] in chosen or r["fact"] in facts:
                continue
            chosen.add(r["line"])
            facts.add(r["fact"])
            key = dependence.digest(f"{name}|{r['path']}|{r['line']}|{r['kind']}")[:20]
            src = (CORPORA[name].repo / r["path"]).read_text()
            lo = max(r["start"], r["line"] - 32)
            hi = min(r["end"], r["line"] + 32)
            excerpt = "\n".join(src.splitlines()[lo - 1 : hi])
            records[key] = {
                "definition": d,
                "path": r["path"],
                "line": r["line"],
                "start": lo,
                "end": hi,
                "source_sha256": dependence.digest(src),
                "fact": r["fact"],
                "excerpt": excerpt,
            }
            if len(chosen) == 3:
                break
    return records


async def completion(sampler, text, seed, cap=6000, *, temperature=0):
    ids, parser = render.prompt_tokens(text, 500)
    res = await sampler.sample(
        prompt=types.ModelInput.from_ints(ids),
        num_samples=1,
        sampling_params=types.SamplingParams(
            temperature=temperature,
            seed=seed,
            stop=render.STOP,
            max_tokens=min(cap, 65536 - len(ids)),
        ),
    )
    seq = res.sequences[0]
    message = render.reply(parser, list(seq.tokens))
    return message["content"], {
        "input": len(ids),
        "output": len(seq.tokens),
        "cut": seq.stop_reason != "stop",
    }


def parse_json(text):
    try:
        return json.loads(text[text.index("{") : text.rindex("}") + 1])
    except (ValueError, TypeError):
        return None


def validate_draft(obj, site):
    if not isinstance(obj, dict) or any(
        not isinstance(obj.get(k), str) or not obj[k].strip()
        for k in ("question", "gold", "wrong")
    ):
        return False
    claims = obj.get("claims", [])
    return (
        isinstance(claims, list)
        and len(claims) == 2
        and all(
            isinstance(c, dict)
            and isinstance(c.get("statement"), str)
            and len(c["statement"].strip()) >= 8
            and isinstance(c.get("quote"), str)
            and 5 <= len(c["quote"].strip()) <= 480
            and c["quote"] in site["excerpt"]
            for c in claims
        )
        and claims[0]["statement"].strip() != claims[1]["statement"].strip()
        and obj["gold"] != obj["wrong"]
    )


class Judge:
    def __init__(self, sampler):
        self.sampler = sampler
        self.attempt = 0

    async def ask(self, prompt, schema):
        self.attempt += 1
        if self.attempt > 1:
            prompt += "\nYour preceding response did not parse. Return a single claims array in the exact requested JSON object."
        return await completion(
            self.sampler,
            prompt,
            agreement.seed("behavior-rubric", prompt, self.attempt),
            cap=min(18000, 9000 * self.attempt),
        )


def question(key, site, draft):
    evidence = []
    claims = []
    for i, c in enumerate(draft["claims"], 1):
        offset = site["excerpt"].index(c["quote"])
        start = site["start"] + site["excerpt"][:offset].count("\n")
        evidence.append(
            {
                "path": site["path"],
                "start_line": start,
                "end_line": start + c["quote"].count("\n"),
                "span_id": f"s{i}",
                "excerpt": c["quote"],
            }
        )
        claims.append(
            {
                "claim_id": f"c{i}",
                "claim_type": "behavior",
                "weight": 50.0,
                "statement": c["statement"],
                "span_ids": [f"s{i}"],
            }
        )
    return {
        "id": key,
        "topic": "application behavior",
        "definition": site["definition"],
        "question": draft["question"],
        "gold_answer": draft["gold"],
        "wrong": draft["wrong"],
        "rubric": claims,
        "evidence": evidence,
    }


async def author(name, sampler):
    root = OUT / name
    pool = sites(name)
    cfg = {
        "model": MODEL,
        "commit": CODEBASES[name].commit,
        "author": AUTHOR,
        "review": REVIEW,
        "sites": pool,
    }
    freeze(root / "config.json", cfg)
    dest = root / "items.jsonl"
    keys = {(k,) for k in pool}
    old = ledger(dest, ["id"], keys)

    async def one(k, s):
        work = {"id": k, "calls": []}
        evidence = f"Repository: {name}\nDefinition: {s['definition']}\nVerified observation: {s['fact']}\nSource:\n{s['excerpt']}"
        prompt = AUTHOR + "\n\n" + evidence
        obj = None
        for j in range(2):
            content, usage = await completion(
                sampler, prompt, agreement.seed("qa-author", name, k, j)
            )
            work["calls"].append(usage)
            obj = parse_json(content)
            if not usage["cut"] and validate_draft(obj, s):
                break
            prompt = (
                AUTHOR
                + "\n\n"
                + evidence
                + "\nReturn two independently scorable claims and exact short source quotes. Your prior attempt failed the JSON, truncation, or literal-quote check."
            )
        else:
            agreement.append(dest, {**work, "stage": "invalid_draft"})
            return
        question_row = question(k, s, obj)
        content, usage = await completion(
            sampler,
            REVIEW + "\n\n" + evidence + "\n\nDraft: " + json.dumps(obj),
            agreement.seed("qa-review", name, k),
        )
        work["calls"].append(usage)
        review = parse_json(content)
        valid = (
            isinstance(review, dict)
            and all(
                review.get(f) is True
                for f in ("neutral", "supported", "relevant", "wrong_foil")
            )
            and not usage["cut"]
        )
        agreement.append(
            dest,
            {
                **work,
                "stage": "accepted" if valid else "review_rejected",
                "question": question_row,
                "review": review,
            },
        )

    results = await asyncio.gather(
        *(one(k, v) for k, v in pool.items() if (k,) not in old), return_exceptions=True
    )
    for r in results:
        if isinstance(r, BaseException):
            raise r
    items = ledger(dest, ["id"], keys)
    if len(items) != len(pool):
        raise ValueError("Incomplete authorship")
    good = {
        k: r["question"]
        for (k,), r in sorted(items.items())
        if r["stage"] == "accepted"
    }
    freeze(root / "questions.json", good)
    graded = root / "calibration.jsonl"
    expected = {(k, kind) for k in good for kind in ("gold", "foil", "partial")}
    done = ledger(graded, ["id", "kind"], expected)

    async def score(k, kind):
        q = good[k]
        answer = {
            "gold": q["gold_answer"],
            "foil": q["wrong"],
            "partial": q["rubric"][0]["statement"],
        }[kind]
        res = await rubric.grade(Judge(sampler), CODEBASES[name], q, answer)
        agreement.append(graded, {"id": k, "kind": kind, **res})

    results = await asyncio.gather(
        *(score(k, kind) for k, kind in expected - done.keys()), return_exceptions=True
    )
    for r in results:
        if isinstance(r, BaseException):
            raise r
    scores = ledger(graded, ["id", "kind"], expected)
    if scores.keys() != expected:
        raise ValueError("Incomplete calibration")
    av = {
        kind: fmean(v["score"] / 100 for (k, t), v in scores.items() if t == kind)
        if good
        else 0
        for kind in ("gold", "foil", "partial")
    }
    defs = len({r["definition"] for r in good.values()})
    passed = (
        len(good) >= 8
        and defs >= 4
        and av["gold"] >= 0.9
        and av["foil"] <= 0.15
        and 0.25 <= av["partial"] <= 0.75
    )
    result = {
        "sites": len(pool),
        "accepted": len(good),
        "definitions": defs,
        "calibration": av,
        "advance": passed,
    }
    freeze(root / "calibration.json", result)
    print(name, result, flush=True)
    return passed


async def main(manifest):
    for n in agreement.REPOS:
        pool = sites(n)
        cfg = {
            "model": MODEL,
            "commit": CODEBASES[n].commit,
            "author": AUTHOR,
            "review": REVIEW,
            "sites": pool,
        }
        freeze(OUT / n / "config.json", cfg)
        print(
            n,
            len(pool),
            len({s["definition"] for s in pool.values()}),
            "routine sites/definitions",
            flush=True,
        )
    if manifest:
        return
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    res = await asyncio.gather(
        *(author(n, sampler) for n in agreement.REPOS), return_exceptions=True
    )
    for r in res:
        if isinstance(r, BaseException):
            raise r
    freeze(
        OUT / "analysis" / "calibration.json",
        {
            "repositories": dict(zip(agreement.REPOS, res, strict=True)),
            "advance": all(res),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(p.parse_args().manifest_only))
