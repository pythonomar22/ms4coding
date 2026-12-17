"""Blind exact-output transfer from verified old examples for real repository versions."""

import argparse
import asyncio
import json
from itertools import chain

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, rule_transfer, version_lessons
from ..train import dependence
from . import historical_behavior as hist
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

SEED = 728563


def wire(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def observations(n):
    examples = {}
    qs = {}
    for k, (repo, _, path, spec) in hist.SPECS.items():
        if repo != n:
            continue
        data = read(hist.OUT / n / (k + "-inputs.json"))
        native = read(hist.OUT / n / (k + "-native.json"))
        cases = data["old"] + data["fresh"]
        labels = {v: native["versions"][v]["values"] for v in hist.VERSIONS}
        for v in hist.VERSIONS:
            examples[k, v] = [
                {"input": x, "value": y}
                for x, y in zip(data["old"], labels[v][: len(data["old"])], strict=True)
            ]
        slots = native["eligible_indices"]
        for ix in range(0, len(slots), 2):
            sel = slots[ix : ix + 2]
            targets = {v: [labels[v][i] for i in sel] for v in hist.VERSIONS}
            new = [cases[i] for i in sel]
            old_labels = {r["value"] for v in hist.VERSIONS for r in examples[k, v]}
            if any(
                a == b or a in old_labels or b in old_labels
                for a, b in zip(*targets.values(), strict=True)
            ):
                raise ValueError(
                    "Fresh labels leaked or no longer distinguish versions"
                )
            qs[f"{k}-{ix // 2}"] = {
                "family": k,
                "file": path,
                "inputs": new,
                "targets": targets,
                "expected": targets["parent"],
                "question": "Answer for the product version your team uses. "
                + spec
                + "\n\nInputs, in order:\n"
                + wire(new)
                + "\n\nReturn only a JSON array of the exact output strings in that order.",
            }
    return examples, qs


async def draft(n, sampler, examples, only):
    folder = hist.OUT / n
    keys = {(k, v, i) for k, v in examples for i in (0, 1)}
    dest = folder / "lessons.jsonl"
    fields = ["operation", "version", "edition"]
    old = ledger(dest, fields, keys)

    async def one(k, v, i):
        prompt = (
            version_lessons.WRITE
            + "\nWorkflow specification:\n"
            + hist.SPECS[k][3]
            + "\nOld observations:\n"
            + wire(examples[k, v])
        )
        attempts = []
        lesson = None
        for j in (0, 1):
            text, u = await completion(
                sampler,
                prompt,
                agreement.seed("historical-study", n, k, i, j),
                cap=6000 * (j + 1),
                temperature=0.7,
            )
            attempts.append({"text": text, "usage": u})
            obj = parse_json(text)
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("lesson"), str)
                and obj["lesson"].strip()
                and not u["cut"]
            ):
                lesson = obj["lesson"].strip()
                break
        agreement.append(
            dest,
            {
                "operation": k,
                "version": v,
                "edition": i,
                "lesson": lesson,
                "prompt_sha256": dependence.digest(prompt),
                "attempts": attempts,
            },
        )

    if not only:
        await run_all([one(*key) for key in sorted(keys - old.keys())])
    result = ledger(dest, fields, keys)
    if result.keys() != keys:
        raise ValueError("Incomplete lesson publication")
    return result


async def run(n, s, only):
    folder = hist.OUT / n
    examples, qs = observations(n)
    notes = await draft(n, s, examples, only)
    arms = {"base": None}
    for v in hist.VERSIONS:
        arms["examples-" + v] = {
            k: "Old observed input/output pairs from this workflow:\n"
            + wire(examples[q["family"], v])
            for k, q in qs.items()
        }
        for i in (0, 1):
            arms[f"lesson-{v}-{i}"] = {
                k: notes[q["family"], v, i]["lesson"] for k, q in qs.items()
            }
    cfg = {
        "model": MODEL,
        "seed": SEED,
        "samples": 2,
        "budgets": [0],
        "final_effort": 900,
        "window": 65536,
        "temperature": 1,
        "questions_sha256": dependence.digest(wire(qs)),
        "contexts": {
            a: {k: dependence.digest(t) if t else None for k, t in d.items()}
            if d
            else None
            for a, d in arms.items()
        },
    }
    freeze(folder / "config.json", cfg)
    if not only:
        await rule_transfer.run(
            n, s, folder=folder, experiment=(qs, arms, cfg), shared_draws={}
        )
    keys = {(a, k, 0, i) for a in arms for k in qs for i in (0, 1)}
    rows = ledger(folder / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if keys != rows.keys():
        raise ValueError("Incomplete paired assessment")
    by = {}
    for task in sorted({q["family"] for q in qs.values()}):
        subset = {k: q for k, q in qs.items() if q["family"] == task}

        def point(method, questions):
            scores = []
            for k, q in questions.items():
                for sample in (0, 1):
                    for ed in range(2 if method == "lesson" else 1):
                        own, wrong, cost = [], [], []
                        for v, opposite in zip(
                            hist.VERSIONS, reversed(hist.VERSIONS), strict=True
                        ):
                            a = {
                                "base": "base",
                                "examples": "examples-" + v,
                                "lesson": f"lesson-{v}-{ed}",
                            }[method]
                            r = rows[a, k, 0, sample]
                            if (
                                r["seed"]
                                != agreement.seed(
                                    "rule-transfer-answer", SEED, n, k, 0, sample
                                )
                                or abs(
                                    r["cost"] - sum(x / 6 + y for x, y in r["calls"])
                                )
                                > 1e-6
                            ):
                                raise ValueError("Episode assignment or cost changed")
                            scored = {
                                version: rule_transfer.score(
                                    r["answer"], target, r["failed"] or r["capped"]
                                )["hits"]
                                for version, target in q["targets"].items()
                            }
                            if scored["parent"] != r["hits"]:
                                raise ValueError("Exact scorer changed")
                            own.append(scored[v])
                            wrong.append(scored[opposite])
                            cost.append(r["cost"])
                        scores.append(
                            [
                                100 * np.mean(own),
                                100 * np.mean(wrong),
                                100 * np.mean(np.prod(own, axis=0)),
                                np.mean(cost),
                                100 * np.mean(own[0]),
                                100 * np.mean(own[1]),
                            ]
                        )
            return dict(
                zip(
                    (
                        "matched",
                        "swapped",
                        "both_correct",
                        "effective_cost",
                        "parent_matched",
                        "child_matched",
                    ),
                    np.mean(scores, axis=0).tolist(),
                    strict=True,
                )
            )

        data = {a: point(a, subset) for a in ("base", "examples", "lesson")}
        copies = {}
        for v in hist.VERSIONS:
            obs = list(
                chain.from_iterable(
                    zip(q["inputs"], q["targets"][v], strict=True)
                    for q in subset.values()
                )
            )
            names = sorted(set().union(*(set(x) for x, _ in obs)))
            copies[v] = {
                field: 100 * np.mean([x.get(field) == label for x, label in obs])
                for field in names
            }
        stats = {
            "results": data,
            "input_copy_by_field": copies,
            "best_fixed_field_copy": {v: max(d.values()) for v, d in copies.items()},
            "old_label_copy_upper": 0,
        }
        by[task] = stats
    write_json(
        folder / "result.json",
        {
            "operations": by,
            "assignments": len(rows),
            "failed": sum(bool(r["failed"]) for r in rows.values()),
            "capped": sum(r["capped"] for r in rows.values()),
            "empty": sum(not r["answer"].strip() for r in rows.values()),
            "published": sum(bool(r["lesson"]) for r in notes.values()),
            "study_tokens": sum(
                i["usage"]["input"] / 6 + i["usage"]["output"]
                for r in notes.values()
                for i in r["attempts"]
            ),
        },
    )
    return by


async def main(only):
    if not read(hist.OUT / "analysis/supply.json")["advance"]:
        raise ValueError("Historical operation supply below the registered minimum")
    s = None
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    per = await run_all([run(n, s, only) for n in hist.REPOS])
    all_ops = {k: v for d in per for k, v in d.items()}

    def combine(keys):
        keys = list(keys)
        return {
            a: {
                m: float(np.mean([all_ops[k]["results"][a][m] for k in keys]))
                for m in all_ops[keys[0]]["results"][a]
            }
            for a in ("base", "examples", "lesson")
        }

    total = combine(all_ops)
    by = {n: combine(d) for n, d in zip(hist.REPOS, per, strict=True)}
    checks = {
        "fifteen_each_repository": all(
            d["lesson"]["matched"] - d["lesson"]["swapped"] >= 15 for d in by.values()
        ),
        "positive_each_operation": all(
            v["results"]["lesson"]["matched"] > v["results"]["lesson"]["swapped"]
            for v in all_ops.values()
        ),
        "quarter_both_correct": total["lesson"]["both_correct"] >= 25,
    }
    write_json(
        hist.OUT / "analysis/decision.json",
        {
            "pooled": total,
            "by_repository": by,
            "leave_one_operation_out": {
                k: combine(set(all_ops) - {k}) for k in all_ops
            },
            "learned_minus_raw_matched": total["lesson"]["matched"]
            - total["examples"]["matched"],
            "checks": checks,
            "passed": all(checks.values()),
        },
    )
    print("Historical transfer", total, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
