"""Validate fresh behavioral scenarios with native assertions and blind-graded costed responses."""

import argparse
import asyncio
import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import tinker
from dotenv import load_dotenv

from .. import grade
from ..config import CODEBASES, MODEL, ROOT
from ..practice import sandbox
from ..practice.corpus import CORPORA, RUNTIME
from ..run import write_json
from . import agreement, upstream_study
from ..train import dependence
from . import explanation_eval as ev
from . import explanation_pool as pool
from . import memory_replica_report as stats
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/integration-questions-v1"
TARGET = ROOT / "runs/train/openbot-target-questions-v1"


def run_tests(n, module, titles):
    repo = CORPORA[n].repo
    sandbox.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox.SCRATCH) as temp:
        scratch = Path(temp).resolve()
        report = scratch / "tests.xml"
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": temp,
            "TMPDIR": temp,
            "TZ": "UTC",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        wrapper = [
            "sandbox-exec",
            "-f",
            str(sandbox.PROFILE),
            *sandbox._profile_params(scratch),
        ]
        if n == "commerce":
            cwd = repo
            env["PYTHONPATH"] = os.pathsep.join(sandbox.python_paths(n, repo))
            cmd = [
                str(RUNTIME / "venvs/commerce/bin/python"),
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "--junitxml",
                str(report),
                *[module + "::" + title for title in sorted(titles)],
            ]
        else:
            cwd = upstream_study.bun_cwd(repo, module, scratch, wrapper, env)
            # Bun includes the enclosing describe suites in its filter string.
            # JUnit records the leaf title, which we check exactly after execution.
            regex = "(" + "|".join(re.escape(t) for t in sorted(titles)) + ")$"
            cmd = [
                sandbox.BUN,
                "test",
                "--test-name-pattern",
                regex,
                "--reporter=junit",
                f"--reporter-outfile={report}",
                "./" + module,
            ]
        result = subprocess.run(
            [*wrapper, *cmd],
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )
        if result.returncode or not report.exists():
            raise ValueError(f"{module}: {(result.stdout + result.stderr)[-2500:]}")
        passed = [
            e.get("name")
            for e in ET.parse(report).iter("testcase")
            if e.get("name") in titles
            and not any(e.find(s) is not None for s in ("skipped", "error", "failure"))
        ]
        if set(passed) != titles or len(passed) != len(titles):
            raise ValueError(f"Missing tests in {module}: {titles - set(passed)}")
        return {
            "module": module,
            "passed": sorted(passed),
            "sha256": dependence.digest((repo / module).read_text()),
        }


async def prepare(n, *, folder=None, excluded_test_modules=None):
    root = folder or OUT / n
    specs = pool.read(root / "source.json")
    tests = defaultdict(set)
    for spec in specs.values():
        tests[spec["test_module"]].update(spec["tests"])
        for module, titles in spec.get("supporting_tests", {}).items():
            tests[module].update(titles)
    excluded = upstream_study.FILES[n] if excluded_test_modules is None else excluded_test_modules
    if tests.keys() & set(excluded):
        raise ValueError("Evaluation modules used to study the notebook")
    paths = set(tests)
    paths.update(
        p for spec in specs.values() for c in spec["claims"] for p, _, _ in c["sources"]
    )
    repo = CORPORA[n].repo
    rev, diff = await asyncio.gather(
        asyncio.to_thread(
            subprocess.check_output, ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ),
        asyncio.to_thread(
            subprocess.check_output,
            ["git", "diff", "HEAD", "--", *sorted(paths)],
            cwd=repo,
        ),
    )
    if not rev.strip().startswith(CODEBASES[n].commit) or diff:
        raise ValueError("Test suite or sources differ from pinned checkout")
    checks = await run_all(
        [asyncio.to_thread(run_tests, n, m, ts) for m, ts in sorted(tests.items())]
    )
    freeze(root / "execution.json", checks)
    questions = {}
    for key, s in specs.items():
        evidence = []
        rubric = []
        span_ids = {}
        if len(s["claims"]) != 2:
            raise ValueError("Expected two equal-weight claims")
        for i, c in enumerate(s["claims"], 1):
            refs = []
            for p, lo, hi in c["sources"]:
                span = (p, lo, hi)
                if span not in span_ids:
                    lines = (repo / p).read_text().splitlines()
                    if not 1 <= lo <= hi <= len(lines):
                        raise ValueError(f"Invalid source span {span}")
                    excerpt = "\n".join(lines[lo - 1 : hi])
                    sid = f"s{len(evidence) + 1}"
                    evidence.append(
                        {
                            "span_id": sid,
                            "path": p,
                            "start_line": lo,
                            "end_line": hi,
                            "excerpt": excerpt,
                        }
                    )
                    span_ids[span] = sid
                refs.append(span_ids[span])
            rubric.append(
                {
                    "claim_id": f"c{i}",
                    "claim_type": "behavior",
                    "weight": 50,
                    "statement": c["statement"],
                    "span_ids": refs,
                }
            )
        questions[key] = {
            "id": key,
            "topic": "product behavior",
            "definition": s["test_module"],
            "question": s["question"],
            "gold_answer": " ".join(c["statement"] for c in s["claims"]),
            "wrong": s["wrong"],
            "partial": s["partial"],
            "evidence": evidence,
            "rubric": rubric,
        }
    freeze(root / "questions.json", questions)
    print(
        n,
        "verified",
        len(questions),
        "questions,",
        sum(len(x["passed"]) for x in checks),
        "native assertions/tests",
        flush=True,
    )


def design(n, *, folder=None):
    root = folder or OUT / n
    q = pool.read(root / "questions.json")
    sheets = ROOT / "runs/direct-k5/cheatsheets"
    full = (sheets / f"{n}.md").read_text()
    if full.strip() != pool.read(sheets / f"{n}.json")["answer"].strip():
        raise ValueError("Original sheet differs")
    ss = {"base": dict.fromkeys(q), "sheet": dict.fromkeys(q, full)}
    cfg = {
        "model": MODEL,
        "commit": CODEBASES[n].commit,
        "seed": 366392 if root == TARGET / n else 366391,
        "samples": 2,
        "budgets": [0, 5],
        "window": 65536,
        "final_effort": 500,
        "tool_effort": 900,
        "temperature": 1,
        "sheet_sha256": dependence.digest(full),
        "tasks": {
            k: {
                "definition": v["definition"],
                "question_sha256": dependence.digest(v["question"]),
                "rubric_sha256": dependence.digest(json.dumps(v, sort_keys=True)),
            }
            for k, v in q.items()
        },
    }
    freeze(root / "config.json", cfg)
    return q, ss, cfg


async def calibrate(n, sampler, q, *, folder=None):
    root = folder or OUT / n
    dest = root / "calibration.jsonl"
    variants = {"gold": "gold_answer", "wrong": "wrong", "partial": "partial"}
    keys = {(k, a) for k in q for a in variants}
    old = ledger(dest, ["task", "arm"], keys)

    async def one(k, a):
        g = await grade.grade(
            pool.Judge(sampler), CODEBASES[n], q[k], q[k][variants[a]]
        )
        agreement.append(dest, {"task": k, "arm": a, **g})

    await run_all([one(*key) for key in sorted(keys - old.keys())])
    rows = ledger(dest, ["task", "arm"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete calibration")
    result = {k: {a: rows[k, a]["score"] for a in variants} for k in q}
    res = {
        "per_question": result,
        "mean": {a: sum(v[a] for v in result.values()) / len(q) for a in variants},
    }
    write_json(root / "calibration.json", res)
    return res


async def evaluate(n, sampler, *, folder=None):
    root = folder or OUT / n
    exp = design(n, folder=root)
    await run_all(
        [
            calibrate(n, sampler, exp[0], folder=root),
            ev.run(n, sampler, folder=root, design=exp),
        ]
    )
    xs, defs, inventory = ev.data_for_report(n, folder=root, design=exp)
    pt, bs = stats.distribution(xs, defs, agreement.seed("integration-baseline-ci", n))
    res = ev.drop_unused(stats.interval_report(pt, bs, [("sheet", "base")]))
    res.update(
        inventory=inventory,
        questions=len(defs),
        modules=len(set(defs)),
        multifile=sum(
            len({e["path"] for e in v["evidence"]}) >= 2 for v in exp[0].values()
        ),
    )
    write_json(root / "result.json", res)
    print(n, "reference", res["conditions"], flush=True)


async def high(n, sampler):
    q, ss, old_cfg = design(n)
    root = ROOT / "runs/train/integration-effort-v1" / n
    cfg = {**old_cfg, "final_effort": 900}
    freeze(root / "config.json", cfg)
    exp = (q, ss, cfg)
    await ev.run(n, sampler, folder=root, design=exp)
    baseline, groups, bi = ev.data_for_report(
        n, folder=OUT / n, design=(q, ss, old_cfg)
    )
    xs, hi_groups, hi = ev.data_for_report(n, folder=root, design=exp)
    if groups != hi_groups:
        raise ValueError("Mismatched reference groups")
    arrays = {a + "_high": v for a, v in xs.items()} | {
        a + "_moderate": v for a, v in baseline.items()
    }
    pt, bs = stats.distribution(
        arrays, groups, agreement.seed("integration-effort-ci", n)
    )
    res = ev.drop_unused(
        stats.interval_report(
            pt,
            bs,
            [
                ("base_high", "base_moderate"),
                ("sheet_high", "sheet_moderate"),
                ("sheet_high", "base_high"),
            ],
        )
    )
    res["inventory"] = {"high": hi, "moderate": bi}
    write_json(root / "result.json", res)
    print(
        n,
        "high vs moderate base",
        res["contrasts"]["base_high minus base_moderate"]["E2"],
        flush=True,
    )


async def main(prep, original_effort, target=False):
    if target:
        root = TARGET / "openbot"
        await prepare("openbot", folder=root)
        if not prep:
            load_dotenv(ROOT / ".env")
            sampler = await tinker.ServiceClient().create_sampling_client(
                base_model=MODEL
            )
            await evaluate("openbot", sampler, folder=root)
        return
    await run_all([prepare(n) for n in agreement.REPOS])
    if prep:
        return
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all(
        [(high if original_effort else evaluate)(n, sampler) for n in agreement.REPOS]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--high", action="store_true")
    parser.add_argument("--target", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.prepare, args.high, args.target))
