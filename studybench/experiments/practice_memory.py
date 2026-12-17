"""Study verified practice programs and retrieve reusable examples for a new question."""

import argparse
import asyncio
import fcntl
import gzip
import json
import math
import re
import time
from collections import Counter

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from . import agreement, effort_data, effort_pool, opening_cohort
from ..train import data, dependence, grade, render
from .opening_query import REPLICATION, freeze, ledger
from ..train.validate import multi_file

OUT = ROOT / "runs/train/retrieved-practice-v1"
REPEAT = ROOT / "runs/train/retrieved-practice-v2"
INSTRUCTION = (
    "Write yourself a compact API usage note for unseen tasks in this same repository. You receive one "
    "working practice program and the visible question that motivated it. Give exact import paths, callable "
    "names, setup, and the most reusable behavior the program demonstrates. Use only facts supported by "
    "this program. Omit practice-case inputs, expected values, solution boilerplate and speculation. "
    "Write up to six short lines, within 240 tokens, without a preamble. Return just the note."
)
# Ordinary application behavior available in the independent OpenBot replication.
APPLICATION = {
    "registeredAgentFromRow",
    "planMessages",
    "buildAgents",
    "standingInstructionsGuidance",
    "createAgentRegistry",
    "runForDuplicate",
    "parseActivityInput",
    "parseChannelInput",
    "createChannelRoutes",
    "createChannelEventHub.deliver",
    "desktopTelemetryProperties",
    "durationMs",
    "planModelForEnvironment",
    "readFiring",
    "repeatAfterEach.next",
    "createStallGuard",
    "createRoutingRoutes",
    "systemPromptOf",
    "createHandoffDelivery.deliver",
    "resolveRuntimeAgents",
    "createLearningRuntime.status",
}


def stem(question):
    paragraph = re.split(r"\n\s*\n", question.strip(), maxsplit=1)[0]
    return render.TOKENIZER.decode(render.TOKENIZER.encode_ordinary(paragraph)[:256])


def terms(value):
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return re.findall(r"[a-z0-9]+", parts.lower())


def rank(bank, question):
    if not bank:
        return []
    docs = {k: Counter(terms(r["stem"])) for k, r in bank.items()}
    average = sum(d.total() for d in docs.values()) / len(docs) or 1
    query = sorted(set(terms(stem(question))))
    freq = {w: sum(w in doc for doc in docs.values()) for w in query}
    scores = {}
    for k, doc in docs.items():
        norm = 1.2 * (0.25 + 0.75 * doc.total() / average)
        scores[k] = sum(
            math.log1p((len(docs) - freq[w] + 0.5) / (freq[w] + 0.5))
            * 2.2
            * doc[w]
            / (doc[w] + norm)
            for w in query
            if w in doc
        )
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def retrieve(bank, question):
    return [key for key, _ in rank(bank, question)[:2]]


def source_bank(name):
    cfg, tasks, prompts, _, _ = effort_pool.setup(name)
    root = effort_pool.OUT / name
    result = json.loads((root / "summary.json").read_text())
    grid = {
        (k, b, e, i)
        for k in tasks
        for b in (0, 5)
        for e in effort_pool.EFFORTS
        for i in range(effort_pool.DRAWS)
    }
    rows = ledger(root / "scores.jsonl", ["task", "budget", "effort", "draw"], grid)
    if rows.keys() != grid:
        raise ValueError("Incomplete candidate pool")
    bank = select_bank(root, tasks, prompts, rows)
    provenance = {
        k: result[k] for k in ("fresh_input", "fresh_output", "prefix_input_once", "prefix_output_once")
    }
    return bank, tasks, cfg["pool_sha256"], provenance


def select_bank(root, tasks, prompts, rows):
    bank = {}
    for k, task in tasks.items():
        choices = []
        for e in effort_pool.EFFORTS:
            for i in range(effort_pool.DRAWS):
                r = rows[k, 5, e, i]
                if (
                    r["passed"] == 1
                    and r["audit"]["status"] == "tracked"
                    and not r["audit"]["flags"]
                ):
                    choices.append((r["output_tokens"], e, i, r))
        for length, effort, draw, row in sorted(choices):
            with gzip.open(effort_pool.artifact(root, k, 5, effort, draw), "rt") as f:
                saved = json.load(f)
            tokens = saved["tokens"]
            if (
                len(tokens) != length
                or effort_pool.token_digest(tokens) != row["tokens_sha256"]
                or saved["truncated"] != row["truncated"]
            ):
                raise ValueError("Stored final turn differs from its grade")
            if not effort_data.accepted(row, tokens):
                continue
            answer = render.reply(prompts[k, 5, effort][1], tokens)["content"]
            program = grade.program(answer)
            if not program or dependence.digest(answer) != row["answer_sha256"]:
                raise ValueError("Working program differs from graded answer")
            bank[k] = {
                "stem": stem(task.question),
                "program": program,
                "program_sha256": dependence.digest(program),
                "effort": effort,
                "draw": draw,
                "answer_sha256": row["answer_sha256"],
                "files": sorted({d["path"] for d in task.defs}),
            }
            break
    return bank


def screen(name, bank, parents):
    prior = REPLICATION / name
    cfg = json.loads((prior / "config.json").read_text())
    witnesses = {
        r["task"]: r
        for r in map(json.loads, (prior / "witnesses.jsonl").read_text().splitlines())
    }
    candidate_files = {f for row in bank.values() for f in row["files"]}
    train, _ = data.grouped_split(data.tasks(name))
    taken = [d for t in parents.values() for d in t.defs]
    candidates = []
    for t in train:
        if (
            t.id not in cfg["tasks"]
            or witnesses.get(t.id, {}).get("status") != "calibrated"
        ):
            continue
        if name == "openbot" and t.defs[0]["qual"] not in APPLICATION:
            continue
        if opening_cohort.overlaps(t.defs, taken) or any(
            stem(t.question) == stem(p.question) for p in parents.values()
        ):
            raise ValueError("Transfer question overlaps the practice pool")
        near = any(d["path"] in candidate_files for d in t.defs)
        candidates.append((t, near))
    candidates.sort(
        key=lambda x: (
            not multi_file(x[0].defs),
            agreement.seed("memory-screen-v1", name, x[0].id),
        )
    )
    selected = {}
    for group, cap in ((True, 8), (False, 8), (None, 16)):
        candidates_in_group = 0
        for t, near in candidates:
            if len(selected) == 16 or candidates_in_group == cap:
                break
            if t.id in selected or (group is not None and near != group):
                continue
            selected[t.id] = {
                "near": near,
                "multi": multi_file(t.defs),
                "question_sha256": dependence.digest(t.question),
                "records": retrieve(bank, t.question),
            }
            candidates_in_group += 1
    if len(selected) != 16:
        raise ValueError("Too few calibrated application questions for the screen")
    return selected


def prepare(name):
    bank, parents, digest, spend = source_bank(name)
    root = OUT / name
    freeze(root / "sources.json", bank)
    selected = screen(name, bank, parents)
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "writer": INSTRUCTION,
            "writer_effort": 500,
            "writer_cap": 12000,
            "visible_limit": 240,
            "pool_sha256": digest,
            "questions": selected,
            "records": sorted(bank),
            "practice_spend": spend,
            "source_bank_sha256": dependence.digest(json.dumps(bank, sort_keys=True)),
        },
    )
    return bank


def transfer_population(name, train):
    root = OUT / name
    cfg = json.loads((root / "config.json").read_text())
    tasks = [t for t in train if t.id in cfg["questions"]]
    if len(tasks) != len(cfg["questions"]) or any(
        dependence.digest(t.question) != cfg["questions"][t.id]["question_sha256"]
        for t in tasks
    ):
        raise ValueError("Transfer population differs from the frozen questions")
    return tasks


def import_witnesses(name):
    """Preserve the original independent-replication mutations for the transfer screen."""
    from ..train.validate import BASE

    cfg = json.loads((OUT / name / "config.json").read_text())
    prior = REPLICATION / name
    if (
        json.loads((prior / "config.json").read_text())["pool_sha256"]
        != cfg["pool_sha256"]
    ):
        raise ValueError("Practice pool changed since witness calibration")
    records = [
        r
        for r in map(json.loads, (prior / "witnesses.jsonl").read_text().splitlines())
        if r["task"] in cfg["questions"]
    ]
    if (
        len(records) != len(cfg["questions"])
        or {r["task"] for r in records} != cfg["questions"].keys()
    ):
        raise ValueError("Incomplete frozen witness set")
    payload = "".join(
        json.dumps({**r, "pool_sha256": cfg["pool_sha256"]}) + "\n"
        for r in sorted(records, key=lambda r: r["task"])
    )
    path = (
        BASE
        / f"witness-v{dependence.VERSION}-memory-transfer"
        / name
        / "witnesses.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(
                "A transfer mutation differs from the independent calibration"
            )
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(payload)
        tmp.replace(path)


def sheets(name, tasks, condition, check_transfer, *, bank_root=None):
    bank_root = bank_root or OUT
    root = bank_root / name
    cfg = json.loads((root / "config.json").read_text())
    bank = json.loads((root / "sources.json").read_text())
    if dependence.digest(json.dumps(bank, sort_keys=True)) != cfg["source_bank_sha256"]:
        raise ValueError("The stored practice programs differ from the frozen bank")
    for repo in agreement.REPOS:
        if not json.loads((bank_root / repo / "author-inventory.json").read_text())[
            "advance"
        ]:
            raise ValueError("The two-repository note supply rule failed")
    cards = ledger(root / "cards.jsonl", ["task"], {(k,) for k in bank})
    if len(cards) != len(bank) or any(
        r["program_sha256"] != bank[k]["program_sha256"] for (k,), r in cards.items()
    ):
        raise ValueError("Missing or stale practice notes")
    notes, manifest, timing, matches = {}, {}, {}, {}
    language = "python" if name == "commerce" else "typescript"
    for t in tasks:
        start = time.perf_counter_ns()
        chosen = retrieve(bank, t.question)
        timing[t.id] = time.perf_counter_ns() - start
        if check_transfer and cfg["questions"][t.id]["records"] != chosen:
            raise ValueError("Retrieval changed after the transfer cohort was frozen")
        matches[t.id] = chosen
    if condition == "shuffled-card":
        order = sorted(matches, key=lambda k: (agreement.seed("memory-placebo-v1", name, k), k))
        matches = {k: matches[order[(i + 1) % len(order)]] for i, k in enumerate(order)}
    for t in tasks:
        chosen = matches[t.id]
        if condition == "program":
            docs = [f"```{language}\n{bank[k]['program']}\n```" for k in chosen]
        elif condition in ("card", "shuffled-card"):
            docs = [cards[(k,)]["card"] for k in chosen]
        else:
            raise ValueError(f"Unknown memory condition {condition}")
        notes[t.id] = "\n\n".join(docs)
        manifest[t.id] = {
            "records": chosen,
            "sheet_sha256": dependence.digest(notes[t.id]),
        }
    return notes, manifest, timing


async def author(name, sampler, *, bank_root=None):
    root = (bank_root or OUT) / name
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".author.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if bank_root is None:
            bank = prepare(name)
            import_witnesses(name)
            seed_key = "memory-author-v1"
        else:
            cfg = json.loads((root / "config.json").read_text())
            bank = json.loads((root / "sources.json").read_text())
            if cfg["source_bank_sha256"] != dependence.digest(json.dumps(bank, sort_keys=True)):
                raise ValueError("Replication bank differs from its frozen programs")
            seed_key = cfg["author_seed_key"]
        dest = root / "cards.jsonl"
        keys = {(k,) for k in bank}
        old = ledger(dest, ["task"], keys)

        async def one(k, row):
            seed = agreement.seed(seed_key, name, k)
            text = f"{INSTRUCTION}\n\nRepository: {name}\nPractice question: {row['stem']}\n\nWorking program:\n{row['program']}"
            prompt, parser = render.prompt_tokens(text, effort=500)
            res = await sampler.sample(
                prompt=types.ModelInput.from_ints(prompt),
                num_samples=1,
                sampling_params=types.SamplingParams(
                    seed=seed, temperature=0, max_tokens=12000, stop=render.STOP
                ),
            )
            seq = res.sequences[0]
            msg = render.reply(parser, list(seq.tokens))
            raw = msg["content"].strip()
            fallback = (
                seq.stop_reason != "stop" or bool(msg.get("tool_calls")) or not raw
            )
            card = (
                row["program"]
                if fallback
                else render.TOKENIZER.decode(
                    render.TOKENIZER.encode_ordinary(raw)[:240]
                ).strip()
            )
            agreement.append(
                dest,
                {
                    "task": k,
                    "program_sha256": row["program_sha256"],
                    "raw": raw,
                    "card": card,
                    "fallback": fallback,
                    "input_tokens": len(prompt),
                    "output_tokens": len(seq.tokens),
                    "seed": seed,
                },
            )

        results = await asyncio.gather(
            *(one(k, r) for k, r in bank.items() if (k,) not in old),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        rows = ledger(dest, ["task"], keys)
        if rows.keys() != keys or any(
            r["program_sha256"] != bank[k]["program_sha256"] for (k,), r in rows.items()
        ):
            raise ValueError("Incomplete or stale authoring grid")
        n = sum(r["fallback"] for r in rows.values())
        inventory = {
            "records": len(rows),
            "fallback": n,
            "advance": len(rows) >= 2 and n * 4 <= len(rows),
            "writer_input": sum(r["input_tokens"] for r in rows.values()),
            "writer_output": sum(r["output_tokens"] for r in rows.values()),
        }
        freeze(root / "author-inventory.json", inventory)
        print(name, inventory, flush=True)


async def main(manifest_only):
    if manifest_only:
        for n in agreement.REPOS:
            b = prepare(n)
            print(n, len(b), flush=True)
        return
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    results = await asyncio.gather(
        *(author(n, sampler) for n in agreement.REPOS), return_exceptions=True
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(parser.parse_args().manifest_only))
