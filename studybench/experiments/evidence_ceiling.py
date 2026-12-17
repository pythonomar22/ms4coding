"""Compare no study, a fixed sheet, keyword-selected code and annotation-selected code."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import random
from statistics import fmean

import numpy as np
import tinker
from dotenv import load_dotenv

from .. import grade
from ..config import CODEBASES, MODEL, ROOT
from ..expertise import expertise
from ..run import write_json
from ..train import episode, render
from .agreement import append, seed
from .evidence_index import OUT, ranked
from .evidence_questions import lines, questions
from .explanation_pool import Judge
from .opening_query import freeze

ARMS = ("base", "sheet", "keyword", "cited")
BUDGETS = (0, 5)
DRAWS = 2
CAP = 32768
ALLOWANCE = 1600
SEED = 418072
PREFIX = "Source excerpts saved during study:\n"
ADVANCE = "Train a ranker if cited E2 exceeds both no study and the sheet in each repository and exceeds keyword E2 on the equal-repository mean."
ROWKEY = ("id", "arm", "budget", "draw")


def count(text):
    return len(render.TOKENIZER.encode_ordinary(text))


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def merge(spans):
    result = []
    for path, a, b in sorted(set(spans)):
        if result and path == result[-1][0] and a <= result[-1][2] + 1:
            result[-1] = (path, result[-1][1], max(b, result[-1][2]))
        else:
            result.append((path, a, b))
    return result


def extract(n, spans):
    blocks = [
        f"{p} L{a}–{b}\n" + "\n".join(lines(n, p)[a - 1 : b]) for p, a, b in spans
    ]
    return PREFIX + "\n\n".join(blocks)


def keyword(n, q, allowance=ALLOWANCE):
    return pack(n, ranked(n, q, limit=64), allowance)


def pack(n, ranking, allowance=ALLOWANCE):
    chosen = []
    for p, a, b in ranking:
        if any(p == pp and a <= bb and b >= aa for pp, aa, bb in chosen):
            continue
        while b >= a and count(extract(n, [*chosen, (p, a, b)])) > allowance:
            b -= 1
        if a <= b:
            chosen.append((p, a, b))
        if chosen and count(extract(n, chosen)) > allowance - 65:
            break
    if not chosen:
        raise ValueError("Keyword query returned no source")
    return chosen


def prep(n):
    root = OUT / n
    qs = questions(n)
    sheet = (ROOT / "runs/direct-k5/cheatsheets" / (n + ".md")).read_text()
    result = {}
    provenance = {}
    for k, q in qs.items():
        for e in q["evidence"]:
            raw = "\n".join(lines(n, e["path"])[e["start_line"] - 1 : e["end_line"]])
            if raw != e["excerpt"]:
                raise ValueError(f"Stale citation {k}")
        cites = merge(
            [(e["path"], e["start_line"], e["end_line"]) for e in q["evidence"]]
        )
        picks = keyword(n, q["question"])
        selections = {"keyword": picks, "cited": cites}
        texts = {a: extract(n, spans) for a, spans in selections.items()}
        if any(count(t) > ALLOWANCE for t in texts.values()):
            raise ValueError(f"Material too long for {k}")
        result[k] = {"base": None, "sheet": sheet, **texts}
        provenance[k] = {
            "question_sha256": hashed(q["question"]),
            "rubric_sha256": hashed(json.dumps(q, sort_keys=True)),
            "spans": {a: [list(s) for s in v] for a, v in selections.items()},
            "context_tokens": {a: count(t) for a, t in texts.items()},
        }
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "commit": CODEBASES[n].commit,
            "seed": SEED,
            "context_allowance": ALLOWANCE,
            "cap": CAP,
            "draws": DRAWS,
            "effort": 500,
            "tool_effort": 900,
            "budgets": list(BUDGETS),
            "arms": list(ARMS),
            "sheet_sha256": hashed(sheet),
            "advance": ADVANCE,
            "questions": provenance,
        },
    )
    freeze(root / "questions.json", qs)
    freeze(root / "materials.json", result)
    return qs, result


def ledger(path, fields):
    rs = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    out = {tuple(r[k] for k in fields): r for r in rs}
    if len(out) != len(rs):
        raise ValueError(f"Duplicate row in {path}")
    return out


async def run(extra=None, repos=CODEBASES):
    load_dotenv(ROOT / ".env")
    data = {n: prep(n) for n in repos}
    arms = ARMS if extra is None else (extra,)
    prefix = "" if extra is None else extra + "-"
    if extra is not None:
        for n, (qs, materials) in data.items():
            if extra == "matched":
                texts = {
                    k: extract(
                        n, keyword(n, q["question"], count(materials[k]["cited"]))
                    )
                    for k, q in qs.items()
                }
            elif extra == "short":
                texts = {
                    k: extract(n, keyword(n, q["question"], 512)) for k, q in qs.items()
                }
            else:
                texts = json.loads((OUT / n / (extra + "-material.json")).read_text())
            if texts.keys() != qs.keys():
                raise ValueError("Missing extra condition material")
            for k, text in texts.items():
                if count(text) > ALLOWANCE:
                    raise ValueError("Extra arm exceeded allowance")
                materials[k][extra] = text
            freeze(OUT / n / (extra + "-material.json"), texts)
    answers = {n: ledger(OUT / n / (prefix + "answers.jsonl"), ROWKEY) for n in data}
    grades = {n: ledger(OUT / n / (prefix + "grades.jsonl"), ROWKEY) for n in data}
    cals = {n: ledger(OUT / n / "calibration.jsonl", ("id", "label")) for n in data}
    sample_slots, grade_slots = asyncio.Semaphore(160), asyncio.Semaphore(128)
    with tinker.ServiceClient() as service:
        sampler = await service.create_sampling_client(base_model=MODEL)

        async def mark(n, k, answer):
            async with grade_slots:
                return await grade.grade(
                    Judge(sampler), CODEBASES[n], data[n][0][k], answer
                )

        async def calibrate(n, k, label):
            if (k, label) in cals[n]:
                return
            got = await mark(n, k, data[n][0][k][label])
            append(
                OUT / n / "calibration.jsonl",
                {
                    "id": k,
                    "label": label,
                    "score": got["score"],
                    "claims": got["claims"],
                },
            )

        async def one(n, k, a, b, d):
            key = (k, a, b, d)
            index = dict(zip(ROWKEY, key, strict=True))
            if key not in answers[n]:
                async with sample_slots:
                    ep = await episode.play(
                        sampler,
                        n,
                        data[n][0][k]["question"],
                        b,
                        CAP,
                        65536,
                        cheatsheet=data[n][1][k][a],
                        seed=seed(SEED, n, k, b, d),
                        final_effort=500,
                    )
                if ep.failed or not ep.calls:
                    raise RuntimeError(f"Sampling failure: {n} {key} {ep.failed}")
                row = {
                    **index,
                    "answer": ep.answer,
                    "cost": ep.cost,
                    "input": ep.input_tokens,
                    "output": ep.output_tokens,
                    "tools": ep.tool_calls,
                    "cut": ep.truncated,
                }
                append(OUT / n / (prefix + "answers.jsonl"), row)
                answers[n][key] = row
            if key not in grades[n]:
                row = answers[n][key]
                got = await mark(n, k, row["answer"])
                record = {
                    **index,
                    "score": got["score"],
                    "claims": got["claims"],
                    "answer_sha256": hashed(row["answer"]),
                }
                append(OUT / n / (prefix + "grades.jsonl"), record)
                grades[n][key] = record
                if len(grades[n]) % 32 == 0:
                    print(
                        n,
                        len(grades[n]),
                        "/",
                        len(data[n][0]) * len(arms) * len(BUDGETS) * DRAWS,
                        flush=True,
                    )

        jobs = [
            one(n, k, a, b, d)
            for n, (qs, _) in data.items()
            for k in qs
            for a in arms
            for b in BUDGETS
            for d in range(DRAWS)
        ]
        random.Random(SEED).shuffle(jobs)
        jobs = [
            calibrate(n, k, label)
            for n, (qs, _) in data.items()
            for k in qs
            for label in ("gold_answer", "wrong")
            if extra is None
        ] + jobs
        results = await asyncio.gather(*jobs, return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            raise RuntimeError(f"{len(errors)} failed jobs") from errors[0]


def summarize(n, extras=()):
    root = OUT / n
    qs = json.loads((root / "questions.json").read_text())
    answers = ledger(root / "answers.jsonl", ROWKEY)
    grades = ledger(root / "grades.jsonl", ROWKEY)
    for extra in extras:
        answers.update(ledger(root / (extra + "-answers.jsonl"), ROWKEY))
        grades.update(ledger(root / (extra + "-grades.jsonl"), ROWKEY))
    arms = (*ARMS, *extras)
    calibration = ledger(root / "calibration.jsonl", ("id", "label"))
    exp = {
        (k, a, b, d) for k in qs for a in arms for b in BUDGETS for d in range(DRAWS)
    }
    if (
        answers.keys() != exp
        or grades.keys() != exp
        or calibration.keys() != {(k, l) for k in qs for l in ("gold_answer", "wrong")}
    ):
        raise ValueError(
            f"Incomplete grid {n}: {len(answers)} answers, {len(grades)} grades"
        )
    for key, r in answers.items():
        if (
            grades[key]["answer_sha256"] != hashed(r["answer"])
            or abs(r["cost"] - r["input"] / 6 - r["output"]) > 1e-7
        ):
            raise ValueError(f"Result mismatch {n} {key}")
    flags = [
        k
        for k in qs
        if calibration[k, "gold_answer"]["score"] < 75
        or calibration[k, "wrong"]["score"] > 25
    ]

    def aggregate(ids):
        metrics = {}
        boot = {}
        sample = np.random.default_rng(seed(SEED, n, "bootstrap")).integers(
            0, len(ids), (4000, len(ids))
        )
        for a in arms:
            values = np.array(
                [
                    [
                        [
                            fmean(grades[k, a, b, d]["score"] for d in range(DRAWS)),
                            fmean(answers[k, a, b, d]["cost"] for d in range(DRAWS)),
                        ]
                        for b in BUDGETS
                    ]
                    for k in ids
                ]
            )
            point = values.mean(axis=0)
            metrics[a] = {
                "E2": expertise([(cost, score) for score, cost in point]),
                "direct": point[0].tolist(),
                "k5": point[1].tolist(),
            }
            boot[a] = np.array(
                [expertise([(c, s) for s, c in p]) for p in values[sample].mean(axis=1)]
            )

        def differences(target):
            return {
                a: {
                    "delta": metrics[target]["E2"] - metrics[a]["E2"],
                    "question_interval": np.percentile(
                        boot[target] - boot[a], [2.5, 97.5]
                    ).tolist(),
                }
                for a in arms
                if a != target
            }

        result = {"arms": metrics, "cited_minus": differences("cited")}
        if "learned" in arms:
            result["learned_minus"] = differences("learned")
        for extra in ("short", "scope"):
            if extra in arms:
                result[extra + "_minus"] = differences(extra)
        return result

    materials = json.loads((root / "config.json").read_text())["questions"]
    return {
        "primary": aggregate(sorted(qs)),
        "calibration_flags": flags,
        "calibrated_subset": aggregate(sorted(set(qs) - set(flags)))
        if flags and len(flags) < len(qs)
        else None,
        "calibration_mean": {
            l: fmean(calibration[k, l]["score"] for k in qs)
            for l in ("gold_answer", "wrong")
        },
        "material_tokens": {
            a: fmean(v["context_tokens"][a] for v in materials.values())
            for a in ("keyword", "cited")
        },
        "answers": len(answers),
        "empty": sum(not r["answer"].strip() for r in answers.values()),
        "cut": sum(r["cut"] for r in answers.values()),
    }


def report(extras=()):
    repos = {n: summarize(n, extras) for n in CODEBASES}
    margins = {
        n: min(v["primary"]["cited_minus"][a]["delta"] for a in ("base", "sheet"))
        for n, v in repos.items()
    }
    gain = fmean(
        v["primary"]["cited_minus"]["keyword"]["delta"] for v in repos.values()
    )
    decision = {
        "repositories": repos,
        "advance_rule": ADVANCE,
        "margins_over_stronger_baseline": margins,
        "mean_cited_minus_keyword": gain,
        "advance": bool(min(margins.values()) > 0 and gain > 0),
    }
    if "learned" in extras:
        from .evidence_ranker import RULE

        deltas = {
            n: min(v["primary"]["learned_minus"][a]["delta"] for a in ("base", "sheet"))
            for n, v in repos.items()
        }
        gain_learned = fmean(
            v["primary"]["learned_minus"]["keyword"]["delta"] for v in repos.values()
        )
        decision["ranker"] = {
            "rule": RULE,
            "margins_over_stronger_baseline": deltas,
            "mean_learned_minus_keyword": gain_learned,
            "advance": bool(min(deltas.values()) > 0 and gain_learned > 0),
        }
    write_json(
        OUT
        / "analysis"
        / ("decision.json" if not extras else "-".join(extras) + "-comparison.json"),
        decision,
    )
    print(
        "cited margins",
        margins,
        "cited minus keyword",
        gain,
        "advance",
        decision["advance"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("prepare", "run", "report", "matched", "learned", "short", "combined"),
    )
    cmd = parser.parse_args().action
    if cmd == "report":
        report()
    elif cmd == "combined":
        report(
            ("matched", "learned", "short")
            if all((OUT / n / "short-grades.jsonl").exists() for n in CODEBASES)
            else ("matched", "learned")
            if all((OUT / n / "learned-grades.jsonl").exists() for n in CODEBASES)
            else ("matched",)
        )
    elif cmd == "prepare":
        for n in CODEBASES:
            prep(n)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / ("." + cmd + ".running")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(run(None if cmd == "run" else cmd))
            if cmd == "run":
                report()
