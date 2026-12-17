"""Evaluate locked documented-use cases with independently checked source and rubric provenance."""

import argparse
import asyncio
import json
import subprocess
from collections import Counter

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..practice import sandbox
from ..practice.corpus import CORPORA
from ..run import write_json
from . import corpus_passages, integration_eval, oracle_locations
from ..train import dependence
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/dspy-documented-workflows-v1/dspy"


async def native():
    body = (OUT / "native_checks.py").read_text()
    path = OUT / "native.json"
    if path.exists():
        result = read(path)
        if result["script_sha256"] != dependence.digest(body):
            raise ValueError("Native verification script changed")
        return result
    r = await sandbox.run("dspy", body, timeout=150)
    rows = [
        s.removeprefix("WORKFLOW_CHECKS=")
        for s in r.out.splitlines()
        if s.startswith("WORKFLOW_CHECKS=")
    ]
    if r.code or len(rows) != 1:
        raise RuntimeError(r.err[-1800:])
    result = {
        "script_sha256": dependence.digest(body),
        "passing_checks": json.loads(rows[0]),
    }
    freeze(path, result)
    return result


def questions():
    specs = read(OUT / "source.json")
    roots = CORPORA["dspy"].repo
    names = {v["doc"] for v in specs.values()} | {
        p for v in specs.values() for c in v["claims"] for p, _, _ in c["sources"]
    }
    changed = subprocess.check_output(
        [
            "git",
            "-C",
            str(roots),
            "diff",
            CODEBASES["dspy"].commit,
            "--",
            *sorted(names),
        ]
    )
    if changed or "docs" not in CODEBASES["dspy"].hidden:
        raise ValueError("Documentation isolation or pinned sources changed")
    result = {}
    for k, v in specs.items():
        assert v["doc"].startswith("docs/docs/") and (roots / v["doc"]).is_file()
        if len(v["claims"]) != 2:
            raise ValueError("Expected two factual rubric claims")
        evidence, rubric = [], []
        for i, c in enumerate(v["claims"], start=1):
            refs = []
            for p, a, b in c["sources"]:
                if not p.startswith("dspy/"):
                    raise ValueError("Expected production evidence")
                lines = (roots / p).read_text().splitlines()
                if not 1 <= a <= b <= len(lines):
                    raise ValueError(f"Invalid source range {k}: {p} {a} {b}")
                sid = "s" + str(len(evidence) + 1)
                refs.append(sid)
                evidence.append(
                    {
                        "span_id": sid,
                        "path": p,
                        "start_line": a,
                        "end_line": b,
                        "excerpt": "\n".join(lines[a - 1 : b]),
                    }
                )
            rubric.append(
                {
                    "claim_id": f"c{i}",
                    "claim_type": "behavior",
                    "weight": 50,
                    "statement": c["statement"],
                    "span_ids": refs,
                }
            )
        result[k] = {
            "id": k,
            "definition": v["definition"],
            "topic": "documented DSPy workflows",
            "question": v["question"],
            "gold_answer": " ".join(c["statement"] for c in v["claims"]),
            "wrong": v["wrong"],
            "partial": v["partial"],
            "rubric": rubric,
            "evidence": evidence,
        }
    if len(result) < 16 or len({q["definition"] for q in result.values()}) < 8:
        raise ValueError("Insufficient independent workflow topics")
    freeze(OUT / "questions.json", result)
    return result


def design():
    qs = questions()
    sheets = ROOT / "runs/direct-k5/cheatsheets"
    text = (sheets / "dspy.md").read_text()
    if text.strip() != read(sheets / "dspy.json")["answer"].strip():
        raise ValueError("Original DSPy baseline changed")
    cfg = {
        "model": MODEL,
        "commit": CODEBASES["dspy"].commit,
        "samples": 4,
        "budgets": [0, 5],
        "window": 65536,
        "tool_effort": 900,
        "temperature": 1,
        "sheet_sha256": dependence.digest(text),
        "tasks": {
            k: {
                "definition": v["definition"],
                "question_sha256": dependence.digest(v["question"]),
                "rubric_sha256": dependence.digest(json.dumps(v, sort_keys=True)),
            }
            for k, v in qs.items()
        },
    }
    return corpus_passages.material(
        "dspy",
        "documented",
        OUT,
        qs,
        {"base": dict.fromkeys(qs), "sheet": dict.fromkeys(qs, text)},
        cfg,
    )[1]


async def main(only):
    verification = await native()
    ex = design()
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                integration_eval.calibrate("dspy", s, ex[0], folder=OUT),
                ev.run(
                    "dspy", s, folder=OUT, design=ex, observe=oracle_locations.observe
                ),
            ]
        )
    arrays, groups, inventory = ev.data_for_report("dspy", folder=OUT, design=ex)
    if len(set(Counter(groups).values())) != 1:
        raise ValueError("Unequal within-topic allocation")
    pt, bs = oracle_locations.distribute(arrays, groups, "dspy", "primary")
    r = ev.drop_unused(stats.interval_report(pt, bs, corpus_passages.PAIRS))
    by_topic = {}
    for topic in sorted(set(groups)):
        ids = [i for i, g in enumerate(groups) if g == topic]
        points = {
            a: stats.endpoints(x[ids].mean(axis=0, keepdims=True))[0]
            for a, x in arrays.items()
        }
        by_topic[topic] = {a: float(v[0]) for a, v in points.items()}
    delta = r["contrasts"]["retrieved minus base"]["E2"]
    checks = {
        "three_and_positive": delta["delta"] >= 3 and delta["definition_95"][0] > 0,
        "above_rotated_lower": r["contrasts"]["retrieved minus rotated"]["E2"][
            "definition_95"
        ][0]
        > 0,
        "above_sheet": r["conditions"]["retrieved"]["E2"]
        > r["conditions"]["sheet"]["E2"],
        "retain_k5": r["conditions"]["retrieved"]["k5_passed"]
        >= r["conditions"]["base"]["k5_passed"] - 0.05,
    }
    write_json(
        OUT / "result.json",
        {
            **r,
            "single_topic_E2": by_topic,
            "inventory": inventory,
            "check_script": verification,
            "calibration": read(OUT / "calibration.json"),
            "checks": checks,
            "dspy_qualifies": all(checks.values()),
        },
    )
    print("Documented workflows", delta, checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
