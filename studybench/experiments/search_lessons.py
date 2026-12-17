"""Write and inspect procedural study notes from the model's own training traces."""

import asyncio
import json
from types import SimpleNamespace

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement, agreement_stats, practice_memory
from ..train import dependence, evidence, render
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/search-lessons-v1"
DRAWS = (0, 1)
LABELS = ("real", "rotated")
AUTHOR = """Study your own repository search records below. Each record contains a practice situation, the executed tools in order with a short description of what came back, and final execution credit and cost. A search step and a final result can coincide without one causing the other. Write up to three short, usable search instructions for yourself on unseen questions about this repository. Emphasize concrete naming, layout or navigation patterns repeated across the records. Include no individual exercise answers, shell commands, fixed budgets, or rules to stop after a certain number of searches. Give each instruction as one short standalone sentence and cite at least two distinct supporting episode IDs. Return JSON {"lessons":[{"text":"...","episodes":["E1","E2"]}]}. All lesson text together must fit within 180 tokens."""
REVIEW = """Independently examine the proposed search lesson against its cited study episodes. Is the concrete search or repository pattern actually supported by at least two of the episodes? Is its advice factually consistent with the displayed records, without claiming a speculative cause or a directory layout unseen there? Could it help on another question, without giving one exercise's answer or prescribing a tool count? Return JSON with separately judged booleans repeated, supported, reusable and a brief reason."""
CHECKS = ("repeated", "supported", "reusable")


def tool_summary(name, content):
    header, _, body = content.partition("\n")
    if content.endswith("narrow the request]"):
        body = body.rsplit("\n", 2)[0]
    if name == "grep" and "matching lines" in header:
        paths = list(dict.fromkeys(p for p, _ in evidence.HIT.findall(body)))[:6]
    elif name == "glob" and header.endswith(" files"):
        paths = body.splitlines()[:6]
    else:
        paths = []
    return {"result": header[:240], "visible_paths": paths}


def steps(ep):
    calls = {}
    actual = []
    for m in ep.messages:
        for tc in m.get("tool_calls", []):
            calls[tc["id"]] = tc["function"]
        if m["role"] == "tool" and not m["content"].startswith("Not executed:"):
            f = calls[m["tool_call_id"]]
            actual.append(
                {
                    "tool": f["name"],
                    "arguments": f["arguments"],
                    **tool_summary(f["name"], m["content"]),
                }
            )
    if len(actual) != ep.tool_calls:
        raise ValueError("Executed tool count mismatch")
    return actual


def frame(n, draw):
    root = agreement.OUT / n
    cfg = read(root / "config.json")
    chosen = []
    for multi in (False, True):
        ordered = sorted(
            (k for k, v in cfg["tasks"].items() if v["multi"] is multi),
            key=lambda k: agreement.seed("search-lessons-traces", n, k),
        )
        chosen.extend(ordered[:5])
    if len(set(chosen)) != 10:
        raise ValueError("Incorrect practice frame")
    qs = {}
    meta = {}
    rows = {
        (r["task"], r["sample"]): r
        for r in map(json.loads, (root / "scores.jsonl").read_text().splitlines())
    }
    input_tokens = output_tokens = tool_calls = 0
    for i, k in enumerate(chosen):
        key = f"E{i + 1}"
        row = rows[k, draw]
        ep = agreement.load_trace(
            agreement.trace_path(root, SimpleNamespace(id=k), draw)
        )
        if (
            row["seed"] != agreement.seed("draw-v1", n, k, draw)
            or row["input_tokens"] != ep.input_tokens
            or row["cost"] != ep.cost
            or row["answer_sha256"] != dependence.digest(ep.answer)
        ):
            raise ValueError("Wrong study trace")
        acts = steps(ep)
        qs[key] = {
            "practice_situation": practice_memory.stem(ep.messages[1]["content"]),
            "actions": acts,
            "weighted_cost": round(ep.cost, 2),
            "credit": {
                "original": row["passed"],
                "verified": agreement_stats.strict_credit(row),
            },
        }
        meta[key] = {"task": k, "sample": draw, "seed": row["seed"]}
        input_tokens += ep.input_tokens
        output_tokens += ep.output_tokens
        tool_calls += len(acts)
    if tool_calls > 50:
        raise ValueError("Too many study tool calls")
    real = {k: v["credit"] for k, v in qs.items()}
    order = sorted(
        qs, key=lambda k: agreement.seed("search-lessons-rotate", n, draw, k)
    )
    rotated = {k: real[order[(i + 1) % len(order)]] for i, k in enumerate(order)}
    records = {
        "real": qs,
        "rotated": {k: {**v, "credit": rotated[k]} for k, v in qs.items()},
    }
    freeze(
        OUT / n / f"frame-{draw}.json",
        {
            "trace_ids": meta,
            "records": records,
            "input": input_tokens,
            "output": output_tokens,
            "executed_tools": tool_calls,
            "changed_credit": sum(real[k] != rotated[k] for k in qs),
        },
    )
    return records


def valid_lessons(value, records):
    if not isinstance(value, dict) or not isinstance(value.get("lessons"), list):
        return []
    good = []
    for row in value["lessons"][:3]:
        if not isinstance(row, dict):
            continue
        t = row.get("text")
        ids = row.get("episodes")
        if (
            isinstance(t, str)
            and t.strip()
            and isinstance(ids, list)
            and all(isinstance(k, str) and k in records for k in ids)
            and len(set(ids)) >= 2
        ):
            good.append({"text": t.strip(), "episodes": list(dict.fromkeys(ids))})
    return good


def publish(accepted):
    kept = []
    for lesson in accepted:
        if len(render.TOKENIZER.encode_ordinary("\n".join([*kept, lesson]))) > 180:
            break
        kept.append(lesson)
    return "\n".join(kept) or None


async def phase(n, kind, sampler, messages):
    dest = OUT / n / (kind + ".jsonl")
    keys = {(k,) for k in messages}
    old = ledger(dest, ["id"], keys)

    async def one(k):
        msg = messages[k]
        seed = agreement.seed("search-lessons-" + kind, n, k)
        val, usage = await completion(sampler, msg, seed, cap=4096)
        agreement.append(
            dest,
            {
                "id": k,
                "text": val,
                "usage": usage,
                "seed": seed,
                "prompt_sha256": dependence.digest(msg),
            },
        )

    await run_all([one(k) for (k,) in sorted(keys - old.keys())])
    rows = ledger(dest, ["id"], keys)
    if rows.keys() != keys or any(
        v["prompt_sha256"] != dependence.digest(messages[k])
        or v["seed"] != agreement.seed("search-lessons-" + kind, n, k)
        for (k,), v in rows.items()
    ):
        raise ValueError("Invalid author/review ledger")
    cost = {
        m: sum(v["usage"][m] for v in rows.values()) for m in ("input", "output", "cut")
    }
    return {
        k: parse_json(v["text"]) if not v["usage"]["cut"] else None
        for (k,), v in rows.items()
    }, cost


async def study(n, sampler):
    examples = {}
    for d in DRAWS:
        for a, rows in frame(n, d).items():
            examples[f"{a}-{d}"] = rows
    msgs = {
        k: AUTHOR + "\nRepository: " + n + "\n" + json.dumps(v, ensure_ascii=False)
        for k, v in examples.items()
    }
    freeze(
        OUT / n / "config.json",
        {
            "model": MODEL,
            "author": AUTHOR,
            "review": REVIEW,
            "temperature": 0,
            "effort": 500,
            "cap": 4096,
            "prompt_hashes": {k: dependence.digest(v) for k, v in msgs.items()},
        },
    )
    authors, acost = await phase(n, "authors", sampler, msgs)
    candidates = {k: valid_lessons(v, examples[k]) for k, v in authors.items()}
    prompts = {
        k + "/" + str(i): REVIEW
        + "\n"
        + json.dumps(
            {
                "lesson": s["text"],
                "records": {e: examples[k][e] for e in s["episodes"]},
            },
            ensure_ascii=False,
        )
        for k, ls in candidates.items()
        for i, s in enumerate(ls)
    }
    reviews, rcost = await phase(n, "reviews", sampler, prompts)
    guides = {}
    for k, lessons in candidates.items():
        passed = []
        for i, x in enumerate(lessons):
            result = reviews[k + "/" + str(i)]
            if isinstance(result, dict) and all(result.get(c) is True for c in CHECKS):
                passed.append(x["text"])
        guides[k] = publish(passed)
    res = {
        "guides": guides,
        "candidates": candidates,
        "reviews": reviews,
        "author_cost": acost,
        "review_cost": rcost,
        "genuine_pass": all(guides["real-" + str(i)] for i in DRAWS),
    }
    freeze(OUT / n / "publication-result.json", res)
    print(
        n,
        res["genuine_pass"],
        {k: len((v or "").splitlines()) for k, v in guides.items()},
        flush=True,
    )
    return res["genuine_pass"]


async def main():
    load_dotenv(ROOT / ".env")
    svc = tinker.ServiceClient()
    sampler = await svc.create_sampling_client(base_model=MODEL)
    passed = await run_all([study(n, sampler) for n in agreement.REPOS])
    freeze(
        OUT / "analysis/publication-study.json",
        {
            "advance": all(passed),
            "passed": dict(zip(agreement.REPOS, passed, strict=True)),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
