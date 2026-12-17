"""Verify privileged native training targets with input-disjoint old observations."""

import argparse
import asyncio
import fcntl
import gzip
import json
from collections import Counter, defaultdict

import numpy as np
import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, api_cues, effort_pool, rule_transfer, worked
from ..train import data, dependence, episode, render
from . import (
    pretest_curriculum as curriculum,
)
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_api_inputs import wire
from .paired_behavior import run_all

OUT = ROOT / "runs/train/verified-behavior-targets-v1"
ARMS = ("base", "correct", "reassigned")
FIELDS = ("arm", "pair", "draw")
SEED = 613349


def design(n):
    folder = OUT / n
    items = read(curriculum.OUT / n / "items.json")
    source = {
        r["id"]: r
        for r in map(
            json.loads,
            curriculum.beh.CORPORA[n]
            .out("contracts", "prompts.jsonl")
            .read_text()
            .splitlines(),
        )
        if r["id"] in items
    }
    rotated = api_cues.rotation(
        "old-behavior-packet-" + n, {k: v["file"] for k, v in items.items()}
    )
    pairs = {}
    packets = {}
    by = defaultdict(list)
    odd = {}
    for k, v in sorted(items.items()):
        old = sorted(
            v["old"],
            key=lambda r: (
                agreement.seed("old-behavior-input", n, k, wire(r["input"])),
                wire(r["input"]),
            ),
        )
        if len({wire(r["input"]) for r in old}) != len(old):
            raise ValueError("Ambiguous duplicate old input")
        half = len(old) // 2
        odd[k] = len(old) - 2 * half
        for i in range(half):
            key = k + "|pair" + str(i)
            two = old[2 * i : 2 * i + 2]
            rest = old[: 2 * i] + old[2 * i + 2 :]
            observed = []
            seen = set()
            for row in rest:
                label = wire(row["value"])
                if label not in seen and len(observed) < 4:
                    observed.append(row)
                    seen.add(label)
            for row in rest:
                if row not in observed and len(observed) < 4:
                    observed.append(row)
            args = [r["input"] for r in two]
            if {wire(r["input"]) for r in observed} & set(map(wire, args)):
                raise ValueError("An assessed input appears in its support")
            targets = [r["value"] for r in two]
            q = (
                "Use the following workflow specification to predict its behavior on the supplied inputs. The requested response for this question is a JSON array of two values.\n\nWorkflow specification:\n"
                + v["spec"]
                + "\n\nOutput path to predict: "
                + wire(v["path"])
                + "\nInputs, in order:\n"
                + wire(args)
                + "\nReturn only the JSON array of the two values at that path in order."
            )
            pairs[key] = {
                "operation": k,
                "file": v["file"],
                "ix": i,
                "question": q,
                "args": args,
                "targets": targets,
                "examples": observed,
                "unseen": [
                    wire(t) not in {wire(r["value"]) for r in observed} for t in targets
                ],
            }
            by[k].append(key)
            packets[key] = (
                "Reference workflow program:\n"
                + source[k]["reference"]
                + "\nProduction source:\n"
                + data.source_block(n, v["defs"])
                + "\nObserved old inputs and the value at "
                + wire(v["path"])
                + ":\n"
                + wire(observed)
            )
    # This audit runs only after all questions and packets have been constructed.
    for v in pairs.values():
        held = {wire(x) for x in items[v["operation"]]["assessment"]["args"]}
        if held.intersection(
            wire(x) for x in v["args"] + [r["input"] for r in v["examples"]]
        ):
            raise ValueError("Prior fresh input overlaps old study material")
    donor = {
        k: by[rotated[v["operation"]]][v["ix"] % len(by[rotated[v["operation"]]])]
        for k, v in pairs.items()
    }
    texts = {
        "base": dict.fromkeys(pairs),
        "correct": packets,
        "reassigned": {k: packets[j] for k, j in donor.items()},
    }
    cfg = {
        "model": MODEL,
        "seed": SEED,
        "draws": 2,
        "effort": 900,
        "window": 65536,
        "omitted_singletons": odd,
        "source_file_rotation": rotated,
        "pair_rotation": donor,
        "old_material_sha256": dependence.digest(wire(pairs)),
        "contexts": {
            a: {k: dependence.digest(t) if t else None for k, t in v.items()}
            for a, v in texts.items()
        },
    }
    freeze(folder / "config.json", cfg)
    return pairs, texts


def turns(n, k, q, text):
    return render.conversation(
        episode.opening(n, q[k]["question"], 0, cheatsheet=text), None, 900
    )


async def collect(n, s, pairs, texts):
    root = OUT / n
    with (root / ".sampling.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        keys = {(a, k, i) for k in pairs for a in ARMS for i in (0, 1)}
        dest = root / "samples.jsonl"
        old = ledger(dest, FIELDS, keys)

        async def one(a, k, i):
            ids, parser = turns(n, k, pairs, texts[a][k])
            seed = agreement.seed("verified-old-answer", SEED, n, k, i)
            path = root / "tokens" / (dependence.digest(wire([a, k, i])) + ".json.gz")
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                raw = json.loads(gzip.decompress(path.read_bytes()))
                tokens, cut = raw["tokens"], raw["truncated"]
            else:
                result = await s.sample(
                    prompt=types.ModelInput.from_ints(ids),
                    num_samples=1,
                    sampling_params=types.SamplingParams(
                        temperature=1,
                        seed=seed,
                        max_tokens=65536 - len(ids),
                        stop=render.STOP,
                    ),
                )
                seq = result.sequences[0]
                tokens, cut = list(seq.tokens), seq.stop_reason != "stop"
                effort_pool.write_tokens(path, tokens, cut)
            msg = render.reply(parser, tokens)
            split = render.split_point(tokens)
            done = (
                not cut
                and not msg.get("tool_calls")
                and tokens[-len(worked.END) :] == worked.END
                and 0 < split < len(tokens)
            )
            score = rule_transfer.score(msg["content"], pairs[k]["targets"], not done)
            row = {
                "arm": a,
                "pair": k,
                "draw": i,
                "seed": seed,
                "prompt_sha256": effort_pool.token_digest(ids),
                "tokens_sha256": effort_pool.token_digest(tokens),
                "input": len(ids),
                "output": len(tokens),
                "reasoning_tokens": split,
                "cut": cut,
                "terminated": done,
                **score,
            }
            if (a, k, i) in old:
                if row != old[a, k, i]:
                    raise ValueError("Native target or its labels changed")
            else:
                agreement.append(dest, row)
                old[a, k, i] = row
                if len(old) % 80 == 0 or len(old) == len(keys):
                    print(n, len(old), "/", len(keys), flush=True)

        await run_all([one(*key) for key in sorted(keys)])


def report(n, pairs, texts):
    root = OUT / n
    keys = {(a, k, i) for k in pairs for a in ARMS for i in (0, 1)}
    rows = ledger(root / "samples.jsonl", FIELDS, keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete training supply")
    chosen = {}
    per = {}
    for op in sorted({v["operation"] for v in pairs.values()}):
        ids = [k for k, v in pairs.items() if v["operation"] == op]
        per[op] = {}
        for a in ARMS:
            vals = [rows[a, k, i] for k in ids for i in (0, 1)]
            new = [
                r["hits"][j]
                for r in vals
                for j in (0, 1)
                if pairs[r["pair"]]["unseen"][j]
            ]
            per[op][a] = {
                "credit": float(np.mean([r["credit"] for r in vals])),
                "whole": float(np.mean([r["credit"] == 1 for r in vals])),
                "mean_cost": float(
                    np.mean([r["input"] / 6 + r["output"] for r in vals])
                ),
                "unseen_correct": sum(new),
                "unseen_positions": len(new),
            }
        for k in ids:
            counts = {
                a: sum(rows[a, k, i]["credit"] == 1 for i in (0, 1)) for a in ARMS
            }
            if (
                counts["correct"] == 2
                and counts["base"] == 0
                and counts["reassigned"] <= 1
            ):
                key = ("correct", k, 0)
                r = rows[key]
                tokens = json.loads(
                    gzip.decompress(
                        (
                            root
                            / "tokens"
                            / (dependence.digest(wire(list(key))) + ".json.gz")
                        ).read_bytes()
                    )
                )["tokens"]
                if (
                    not r["terminated"]
                    or effort_pool.token_digest(tokens) != r["tokens_sha256"]
                ):
                    raise ValueError("Invalid archived teacher turn")
                student, teacher = [
                    turns(n, k, pairs, texts[a][k])[0] for a in ("base", "correct")
                ]
                if (
                    student == teacher
                    or effort_pool.token_digest(teacher) != r["prompt_sha256"]
                ):
                    raise ValueError("Student/teacher input mismatch")
                chosen[k] = {
                    "operation": op,
                    "source_file": pairs[k]["file"],
                    "has_novel_position": any(pairs[k]["unseen"]),
                    "token_archive": str(
                        (
                            root
                            / "tokens"
                            / (dependence.digest(wire(list(key))) + ".json.gz")
                        ).relative_to(ROOT)
                    ),
                    "student_sha256": effort_pool.token_digest(student),
                    "teacher_sha256": r["prompt_sha256"],
                    "target_sha256": r["tokens_sha256"],
                    "draw": 0,
                }
    means = {
        a: {
            m: float(np.mean([v[a][m] for v in per.values()]))
            for m in ("credit", "whole", "mean_cost")
        }
        for a in ARMS
    }
    stats = {
        "equal_operation_means": means,
        "operations": per,
        "pairs": len(pairs),
        "episodes": len(rows),
        "capped": sum(r["cut"] for r in rows.values()),
        "eligible_pairs": len(chosen),
        "eligible_operations": len({v["operation"] for v in chosen.values()}),
        "eligible_novel_pairs": sum(v["has_novel_position"] for v in chosen.values()),
        "eligible_by_operation": dict(Counter(v["operation"] for v in chosen.values())),
    }
    stats["qualifies"] = bool(
        stats["eligible_operations"] >= 4
        and stats["eligible_novel_pairs"]
        and means["correct"]["whole"]
        > max(means[a]["whole"] for a in ("base", "reassigned"))
    )
    freeze(root / "selected.json", chosen)
    write_json(root / "result.json", stats)
    print(
        n,
        "selected",
        len(chosen),
        "pairs on",
        stats["eligible_operations"],
        "operations",
        stats["qualifies"],
        flush=True,
    )
    return stats


async def main(only):
    designs = {n: design(n) for n in agreement.REPOS}
    if not only:
        load_dotenv(ROOT / ".env")
        sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all([collect(n, sampler, *x) for n, x in designs.items()])
    per = {n: report(n, *x) for n, x in designs.items()}
    write_json(
        OUT / "analysis/decision.json",
        {
            "repositories": {
                n: {k: v for k, v in d.items() if k != "operations"}
                for n, d in per.items()
            },
            "qualifies": all(d["qualifies"] for d in per.values()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
