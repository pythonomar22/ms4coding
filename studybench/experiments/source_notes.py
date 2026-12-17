"""Write a bounded behavioral notebook from routine production functions found during study."""

import argparse
import asyncio
import re
from collections import Counter, defaultdict

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from . import agreement, effort_pool, explanation_pool, practice_memory
from ..train import dependence, render
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/source-behavior-notes-v1"
OPENBOT = {
    "server/src/agents/message-text.ts",
    "server/src/channels/events.ts",
    "server/src/channels/summary.ts",
    "server/src/routines/schedule.ts",
    "server/src/routines/store.ts",
    "server/src/routines/sweep.ts",
}
EXCLUDE_COMMERCE = {
    "commerce-common/commerce_common/fencing.py",
    "examples/demo_common/sessions.py",
    "merchant-agent/core/merchant_agent/enrichment.py",
}
DSPY = {
    "dspy/primitives/example.py",
    "dspy/primitives/prediction.py",
    "dspy/signatures/signature.py",
    "dspy/signatures/field.py",
    "dspy/evaluate/metrics.py",
    "dspy/predict/aggregation.py",
    "dspy/datasets/dataset.py",
}
INSTRUCTION = """You are studying an ordinary application repository. Use just the source definition below. Write a reusable notebook entry for answering future colleagues' questions about its observable behavior. State the most important condition and its result, including a precise boundary, return value or side effect when visible. Cover the ordinary and alternate cases in the available space. Preserve precise identifiers and admit when a delegated helper determines a result. Do not speculate beyond this code. Respond in JSON: topic (brief neutral search terms), note (at most 180 tokens), quote (one short literal excerpt from these source lines that supports your central assertion)."""


def basis(name):
    if name == "dspy":
        allowed = DSPY
        source_digest = dependence.digest("\n".join(sorted(allowed)))
    else:
        _, cfg, tasks = effort_pool.sources(name)
        paths = {d["path"] for t in tasks.values() for d in t.defs}
        allowed = paths & OPENBOT if name == "openbot" else paths - EXCLUDE_COMMERCE
        source_digest = cfg["pool_sha256"]
    byfile = defaultdict(list)
    units = {}
    for key, v in graph.load(name)["nodes"].items():
        path = v["path"]
        if path not in allowed or v["kind"] not in ("function", "method") or v["test"]:
            continue
        a, b = v["start"], v["end"]
        qual = v["qual"]
        leaf = qual.rsplit(".", 1)[-1]
        if name == "dspy" and (
            qual.startswith("_parse_type_node")
            or leaf
            in {
                "load_state",
                "dump_state",
                "__getstate__",
                "__setstate__",
                "resolve_name",
            }
        ):
            continue
        if leaf in ("__init__", "constructor") or not 3 <= b - a + 1 <= 160:
            continue
        src = (CORPORA[name].repo / path).read_text().splitlines()
        code = "\n".join(src[a - 1 : b])
        if not 24 <= len(render.TOKENIZER.encode_ordinary(code)) <= 3000 or re.search(
            r"(?m)^\s*(?:pass|\.\.\.|raise NotImplementedError)\s*$", code
        ):
            continue
        if any(
            s in qual.lower()
            for s in ("execute_analysis_query", "credential", "password", "auth_token")
        ):
            continue
        item = {
            "id": key,
            "path": path,
            "qual": qual,
            "start": a,
            "end": b,
            "sha256": dependence.digest(code),
        }
        byfile[path].append(key)
        units[key] = (item, code)
    for path in byfile:
        byfile[path].sort(
            key=lambda k: (agreement.seed("study-functions-v1", name, k), k)
        )
    order = [
        keys[i]
        for i in range(max(map(len, byfile.values())))
        for p, keys in sorted(byfile.items())
        if i < len(keys)
    ][:96]
    return {
        "commit": CODEBASES[name].commit,
        "model": MODEL,
        "source_study_pool_sha256": source_digest,
        "paths": sorted(allowed),
        "instruction": INSTRUCTION,
        "units": {k: units[k][0] for k in order},
    }, {k: units[k][1] for k in order}


async def author(name, sampler):
    cfg, codes = basis(name)
    root = OUT / name
    freeze(root / "config.json", cfg)
    keys = {(k,) for k in codes}
    dest = root / "attempts.jsonl"
    saved = ledger(dest, ["id"], keys)

    async def one(k):
        rec = cfg["units"][k]
        code = codes[k]
        hist = []
        accepted = None
        text = f"{INSTRUCTION}\n\nRepository: {name}\nFile: {rec['path']}\nDefinition: {rec['qual']}\n\n{code}"
        for i in range(2):
            ans, usage = await explanation_pool.completion(
                sampler, text, agreement.seed("study-source-note", name, k, i)
            )
            obj = explanation_pool.parse_json(ans)
            hist.append({"answer": ans, "usage": usage})
            if (
                isinstance(obj, dict)
                and all(
                    isinstance(obj.get(f), str) and obj[f].strip()
                    for f in ("topic", "note", "quote")
                )
                and (
                    not usage["cut"]
                    and len(render.TOKENIZER.encode_ordinary(obj["topic"])) <= 64
                    and len(render.TOKENIZER.encode_ordinary(obj["note"])) <= 180
                    and 5 <= len(obj["quote"]) <= 480
                    and obj["quote"] in code
                )
            ):
                accepted = {f: obj[f].strip() for f in ("topic", "note", "quote")}
                break
            text += "\nReturn valid JSON with a topic of at most 64 tokens, a note of at most 180 tokens, and a 5–480 character quote copied verbatim."
        agreement.append(
            dest,
            {
                "id": k,
                "source_sha256": rec["sha256"],
                "attempts": hist,
                "accepted": accepted,
            },
        )

    jobs = await asyncio.gather(
        *(one(k) for k in codes if (k,) not in saved), return_exceptions=True
    )
    for r in jobs:
        if isinstance(r, BaseException):
            raise r
    rows = ledger(dest, ["id"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete source-note study")
    bank = {}
    for (k,), r in sorted(rows.items()):
        if r["source_sha256"] != cfg["units"][k]["sha256"]:
            raise ValueError("Source changed")
        note = r["accepted"]
        if note:
            src = cfg["units"][k]
            where = f"{src['path']} — {src['qual']}"
            bank[k] = {
                "stem": f"{where} {note['topic']} {note['note']}",
                "locator": where,
                "note": note["note"],
                "quote": note["quote"],
                "path": src["path"],
                "qual": src["qual"],
                "start": src["start"],
                "end": src["end"],
                "sha256": r["source_sha256"],
            }
    result = {
        "units": len(codes),
        "accepted": len(bank),
        "files": len({r["path"] for r in bank.values()}),
        "study_input": sum(
            a["usage"]["input"] for r in rows.values() for a in r["attempts"]
        ),
        "study_output": sum(
            a["usage"]["output"] for r in rows.values() for a in r["attempts"]
        ),
        "advance": len(bank) >= 8 and len(bank) >= 0.70 * len(codes),
    }
    freeze(root / "bank.json", bank)
    freeze(root / "summary.json", result)
    print(name, result, flush=True)
    return result["advance"]


def assignments(name, questions):
    bank = explanation_pool.read(OUT / name / "bank.json")
    termsets = {k: set(practice_memory.terms(r["stem"])) for k, r in bank.items()}
    df = Counter(w for terms in termsets.values() for w in terms)
    rare = {w for w, count in df.items() if count <= 0.15 * len(bank)}
    chosen = {}
    for task, question in questions.items():
        stem = practice_memory.stem(question)
        query = set(practice_memory.terms(stem))
        identifiers = set(re.findall(r"[\w$]+", stem.lower()))
        chosen[task] = []
        for k in practice_memory.retrieve(bank, question):
            leaf = bank[k]["qual"].rsplit(".", 1)[-1].lower()
            if (len(leaf) >= 4 and leaf in identifiers) or len(
                rare & query & termsets[k]
            ) >= 2:
                chosen[task].append(k)
    order = sorted(
        questions, key=lambda k: (agreement.seed("memory-placebo-v1", name, k), k)
    )
    shuffled = {k: chosen[order[(j + 1) % len(order)]] for j, k in enumerate(order)}
    sheets = {}
    manifest = {}
    for a in ("behavior", "locator", "shuffled"):
        maps = shuffled if a == "shuffled" else chosen
        sheets[a] = {}
        manifest[a] = {}
        for k, docs in maps.items():
            memo = "\n\n".join(
                bank[d]["locator"] + ("\n" + bank[d]["note"] if a != "locator" else "")
                for d in docs
            )
            sheets[a][k] = memo or None
            manifest[a][k] = {
                "ids": docs,
                "sheet_sha256": dependence.digest(memo) if memo else None,
            }
    if Counter(sheets["behavior"].values()) != Counter(sheets["shuffled"].values()):
        raise ValueError("Placebo distribution changed")
    return sheets, manifest


async def main(only):
    for n in agreement.REPOS:
        cfg, items = basis(n)
        freeze(OUT / n / "config.json", cfg)
        print(n, len(items), "selected study units", flush=True)
    if only:
        return
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    result = await asyncio.gather(
        *(author(n, s) for n in agreement.REPOS), return_exceptions=True
    )
    for x in result:
        if isinstance(x, BaseException):
            raise x
    freeze(
        OUT / "analysis" / "supply.json",
        {
            "advance": all(result),
            "repositories": dict(zip(agreement.REPOS, result, strict=True)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(p.parse_args().manifest_only))
