"""Build source-only cross-file practice pairs and ask base Inkling how a user would ask about them."""

import asyncio
import fcntl
import json
import re
import sqlite3
from collections import defaultdict
from functools import cache
from pathlib import Path

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..practice import graph
from .agreement import append, seed
from .evidence_index import OUT, lines
from .explanation_pool import completion, parse_json
from .opening_query import freeze
from .usage_example_index import EXCLUDE, git

PILOT_PAIRS = 64
TRAIN_SEED = 772109
# Generate ordinary product and library behavior questions only. Use the same selection rule in every repository.
ORDINARY = re.compile(
    r"format|display|text|layout|label|cache|history|model|predict|metric|example|catalog|product|item|price|cart|order|search|page|date|time|render|message|chat|channel|list|music|schedul|summary|user.interface|stream|theme|event|result|score|dataset|plan|view|store|field|input|output|table|markdown|sort|merge|select|filter|option|locale|color|travel|telecom|retail",
    re.IGNORECASE,
)
OMIT = re.compile(
    r"auth|permi[ts]|tokenizer.secret|password|secret|attack|threat|credential|exploit|vuln|security|crypto|encrypt|decrypt|approv|sandbox|injection|malicious|bypass|remote.?exec|webhook|shell|child_process|subprocess|sudo|firearm|munition|path.?traversal|penetration|allowlist|denylist|redact|xss|csrf|ssrf",
    re.IGNORECASE,
)
WRITER = """These are two source extracts from the same project. Write two differently worded, self-contained questions an ordinary user or integrator might ask about a single behavior that genuinely depends on BOTH extracts. Use a concrete situation only where supported. Do not mention code identifiers, file paths, the source, or the correct answer. Choose words a real user could know. Output JSON with questions (an array of two strings), and quote_a and quote_b (one short exact source substring from each that supports the answer). If the two extracts do not jointly establish an ordinary user-visible behavior, output {}."""


def study_root(n, wide=False):
    return OUT / n / "expanded" if wide else OUT / n


@cache
def graph_data(n, wide=False):
    if wide:
        if (
            git(n, "rev-parse", "HEAD").decode().strip() != CODEBASES[n].commit
            or git(n, "status", "--porcelain", "--untracked-files=no").strip()
        ):
            raise ValueError(
                "Graph rebuild requires clean tracked files at the pinned commit"
            )
        with sqlite3.connect(OUT / n / "passages.sqlite") as db:
            paths = sorted(
                p
                for (p,) in db.execute("select distinct path from chunks")
                if Path(p).suffix in graph.TS | graph.PY
            )
        return graph.build(n, paths)
    return json.loads((ROOT / "runs/practice" / n / "graph.json").read_text())


def edges(n, wide=False):
    g = graph_data(n, wide)
    nodes = g["nodes"]
    joined = set()
    for a, b, _ in g["edges"].get("imports", []):
        joined.add((nodes[a]["path"], nodes[b]["path"]))
    for a, b, weight in g["edges"]["refs"]:
        src, dst = nodes[a], nodes[b]
        if src["path"] == dst["path"] or src["kind"] == "file" or dst["kind"] == "file":
            continue
        yield src, dst, weight, (src["path"], dst["path"]) in joined


def window(d):
    a = d["start"]
    return (d["path"], a, min(d["end"], a + 35))


def material(n, span):
    p, a, b = span
    return "\n".join(lines(n, p)[a - 1 : b])


def pairs(n, wide=False):
    pool = []
    for src, dst, w, imported in edges(n, wide):
        names = " ".join(x["path"] + " " + x["qual"] for x in (src, dst))
        if src["test"] or dst["test"] or OMIT.search(names) or EXCLUDE.search(names):
            continue
        if (
            not ORDINARY.search(names)
            or min(src["end"] - src["start"], dst["end"] - dst["start"]) < 2
        ):
            continue
        if not imported:
            continue
        pool.append(
            (
                seed(
                    TRAIN_SEED, n, src["path"], dst["path"], src["start"], dst["start"]
                ),
                window(src),
                window(dst),
                dst["name"],
            )
        )
    result = {}
    usage = defaultdict(int)
    used = set()
    for _, s, t, symbol in sorted(pool):
        if (s[0], t[0]) in used or max(usage[s[0]], usage[t[0]]) >= 3:
            continue
        a, b = material(n, s), material(n, t)
        if (
            symbol not in a
            or not a
            or not b
            or OMIT.search(a + "\n" + b)
            or EXCLUDE.search(a + "\n" + b)
        ):
            continue
        key = f"pair{len(result):03d}"
        result[key] = {"spans": [list(s), list(t)]}
        used.add((s[0], t[0]))
        usage[s[0]] += 1
        usage[t[0]] += 1
        if len(result) == PILOT_PAIRS:
            break
    return result


async def generate(repos=CODEBASES, wide=False):
    load_dotenv(ROOT / ".env")
    limit = asyncio.Semaphore(144)
    with tinker.ServiceClient() as svc:
        sampler = await svc.create_sampling_client(base_model=MODEL)

        async def one(n, key, v):
            s, t = v["spans"]
            a, b = material(n, s), material(n, t)
            prompt = f"{WRITER}\nProject: {CODEBASES[n].title}\nA: {s[0]}\n{a}\nB: {t[0]}\n{b}"
            async with limit:
                ans, usage = await completion(
                    sampler, prompt, seed(TRAIN_SEED, n, key), cap=3500, temperature=0.6
                )
            obj = parse_json(ans)
            if not isinstance(obj, dict):
                obj = {}
            qs = obj.get("questions")
            qa = obj.get("quote_a")
            qb = obj.get("quote_b")
            valid = (
                isinstance(qs, list)
                and len(qs) == 2
                and all(isinstance(x, str) and 25 <= len(x) <= 650 for x in qs)
                and qs[0] != qs[1]
                and isinstance(qa, str)
                and len(qa.strip()) >= 4
                and qa in a
                and isinstance(qb, str)
                and len(qb.strip()) >= 4
                and qb in b
                and not usage["cut"]
                and not any(OMIT.search(x) or EXCLUDE.search(x) for x in qs)
            )
            append(
                study_root(n, wide) / "study.jsonl",
                {
                    "pair": key,
                    "questions": qs if valid else [],
                    "quotes": [qa, qb] if valid else [],
                    "usage": usage,
                },
            )

        jobs = []
        for n in repos:
            ps = pairs(n, wide)
            if not ps:
                raise ValueError(f"No cross-file pairs for {n}")
            freeze(study_root(n, wide) / "study-pairs.json", ps)
            fp = study_root(n, wide) / "study.jsonl"
            prior = (
                {json.loads(s)["pair"] for s in fp.read_text().splitlines()}
                if fp.exists()
                else set()
            )
            print(n, len(ps), "source pairs", flush=True)
            jobs.extend(one(n, k, v) for k, v in ps.items() if k not in prior)
        res = await asyncio.gather(*jobs, return_exceptions=True)
        for r in res:
            if isinstance(r, BaseException):
                raise r


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".study.running").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(generate())
