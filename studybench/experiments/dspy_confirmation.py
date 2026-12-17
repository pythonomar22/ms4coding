"""Confirm the frozen source notebook on DSPy's own executable offline behavioral tests."""

import argparse
import ast
import asyncio
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from statistics import fmean

import tinker
from dotenv import load_dotenv

from .. import grade
from ..config import CODEBASES, MODEL, ROOT
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement, source_notes
from ..train import dependence
from . import (
    explanation_eval as ev,
)
from . import (
    explanation_pool as pool,
)
from . import (
    memory_replica_report as stats,
)
from . import (
    paired_behavior as pb,
)
from . import (
    selective_notes as method,
)
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/dspy-selective-v1" / "dspy"
MODULES = (
    "tests/primitives/test_example.py",
    "tests/signatures/test_signature.py",
    "tests/evaluate/test_metrics.py",
    "tests/predict/test_aggregation.py",
)
# Only ordinary in-memory data behavior. No fixtures, serialization, optional media, or live model calls.
SKIP = {
    "test_example_repr_str_img",
    "test_example_deletion",
    "test_dump_and_load_state",
    "test_custom_type_from_different_module",
    "test_basic_custom_type",
    "test_multiline_instructions",
    "test_pep604_union_type_with_custom_types",
}
AUTHOR = """Write a standalone question a DSPy user could ask about the observable outcome of the following pinned, passing unit test. Use the concrete inputs and conditions needed to determine the answer. Ask for exactly one observable behavior established by a single executable assertion. Keep its outcome hidden. Describe the operations in natural technical language without spelling any method name, internal identifier or source path. The ordinary library name DSPy is allowed. Do not ask for code. Provide JSON with question, gold, wrong and claim (an object with statement and quote). The wrong answer contradicts the one claim and is plausible. The quote must be a literal fragment of the test's assertion or exception expectation. Do not infer general rules outside this example. Include no references to this study or to a test in the question."""
REVIEW = """You are reviewing a proposed user-facing behavioral question against an actual passing DSPy test. Does the question give enough concrete inputs and identify which library behavior is at issue without access to this test? Does it withhold the outcome rather than signposting it? Does the cited assertion actually establish the exact one claim and gold for the stated situation? Does the foil contradict it? Return JSON with boolean fields identifiable, neutral, supported, contradicted and a short reason. Reject drafts whose specific answer depends on an unspecified choice, unstated data, vague 'it', knowledge of the test, or an overgeneralization from the assertion."""


def tests():
    items = {}
    for path in MODULES:
        file = CORPORA["dspy"].repo / path
        source = file.read_text()
        for node in ast.parse(source).body:
            if (
                not isinstance(node, ast.FunctionDef)
                or not node.name.startswith("test_")
                or node.name in SKIP
                or node.args.args
                or node.decorator_list
            ):
                continue
            body = ast.get_source_segment(source, node)
            if (
                "DummyLM(" in body
                or node.name.startswith("test_pep604_union_type")
                and "class" in node.name
            ):
                continue
            evidence = [
                ast.get_source_segment(source, c)
                for c in ast.walk(node)
                if isinstance(c, ast.Assert)
            ]
            evidence.extend(
                ast.get_source_segment(source, c)
                for c in ast.walk(node)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute)
                and c.func.attr == "raises"
            )
            if not evidence:
                continue
            key = path + "::" + node.name
            items[key] = {
                "path": path,
                "body": body,
                "start": node.lineno,
                "end": node.end_lineno,
                "assertions": evidence,
                "source_sha256": dependence.digest(source),
            }
    return items


def execute():
    items = tests()
    repo = CORPORA["dspy"].repo
    xml = OUT / "tests.xml"
    OUT.mkdir(parents=True, exist_ok=True)
    python = ROOT / ".practice/venvs/dspy/bin/python"
    env = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "HF_HUB_OFFLINE": "1",
    }
    # A standalone pytest installation can be provided without modifying the pinned runtime.
    rc = subprocess.run(
        [
            str(python),
            "-m",
            "pytest",
            "--noconftest",
            "-o",
            "addopts=",
            "--junitxml",
            str(xml),
            "-q",
            *sorted(items),
        ],
        check=False,
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    (OUT / "pytest.log").write_text(rc.stdout)
    if rc.returncode not in (0, 1) or not xml.is_file():
        raise ValueError("Unit test collection failed; inspect pytest.log")
    statuses = {}
    for case in ET.parse(xml).iter("testcase"):
        k = case.attrib["classname"].replace(".", "/") + ".py::" + case.attrib["name"]
        statuses[k] = "passed" if not len(case) else case[0].tag
    if statuses.keys() != items.keys():
        raise ValueError("The pinned test inventory and executed tests differ")
    selected = []
    for path in MODULES:
        ready = [
            k for k in items if statuses[k] == "passed" and items[k]["path"] == path
        ]
        selected.extend(
            sorted(
                ready, key=lambda k: (agreement.seed("dspy-confirm-tests-v1", k), k)
            )[:12]
        )
    freeze(
        OUT / "tests.json",
        {
            "commit": CODEBASES["dspy"].commit,
            "statuses": statuses,
            "selected": {k: items[k] for k in selected},
        },
    )
    print("tested", Counter(statuses.values()), "selected", len(selected), flush=True)


def draft_ok(obj, site):
    if not isinstance(obj, dict) or not all(
        isinstance(obj.get(k), str) and obj[k].strip()
        for k in ("question", "gold", "wrong")
    ):
        return False
    c = obj.get("claim")
    if (
        not isinstance(c, dict)
        or not isinstance(c.get("statement"), str)
        or not isinstance(c.get("quote"), str)
    ):
        return False
    q = obj["question"].replace("DSPy", "library")
    return (
        15 <= len(q) <= 1100
        and not re.search(r"`|\w_\w|[a-z][A-Z]|/(?:\w|/)", q)
        and len(c["statement"]) >= 8
        and obj["gold"] != obj["wrong"]
        and len(c["quote"].strip()) >= 5
        and any(c["quote"] in line for line in site["assertions"])
    )


def item(key, source, doc):
    claim = doc["claim"]
    start = source["start"] + source["body"][
        : source["body"].index(claim["quote"])
    ].count("\n")
    return {
        "id": key,
        "definition": key,
        "topic": "DSPy data and prediction behavior",
        "question": doc["question"],
        "gold_answer": doc["gold"],
        "wrong": doc["wrong"],
        "rubric": [
            {
                "claim_id": "c1",
                "weight": 100.0,
                "claim_type": "behavior",
                "span_ids": ["s1"],
                "statement": claim["statement"],
            }
        ],
        "evidence": [
            {
                "span_id": "s1",
                "path": source["path"],
                "start_line": start,
                "end_line": start + claim["quote"].count("\n"),
                "excerpt": claim["quote"],
            }
        ],
    }


async def author(sampler):
    gate = pool.read(method.OUT / "dspy" / "test.json")
    if not gate["advance"]:
        raise ValueError("DSPy study-only gate failed")
    return await author_questions(sampler, OUT, {"threshold": gate["threshold"]})


async def author_questions(sampler, root, provenance):
    frame = pool.read(OUT / "tests.json")["selected"]
    freeze(
        root / "qa-config.json",
        {
            "author": AUTHOR,
            "review": REVIEW,
            "selected": sorted(frame),
            "model": MODEL,
            **provenance,
        },
    )
    keys = {(k,) for k in frame}
    dest = root / "items.jsonl"
    old = ledger(dest, ["id"], keys)

    async def one(k):
        s = frame[k]
        evidence = "Module: " + s["path"] + "\nPassing test:\n" + s["body"]
        calls = []
        for j in range(2):
            p = AUTHOR + "\n\n" + evidence
            if j:
                p += "\nRewrite with exact assertion text, plain technical language and the necessary concrete inputs."
            a, u = await pool.completion(
                sampler,
                p,
                agreement.seed("dspy-confirm-author", k, j),
                temperature=0.35,
            )
            doc = pool.parse_json(a)
            calls.append({"raw": a, "usage": u})
            if not u["cut"] and draft_ok(doc, s):
                break
        else:
            agreement.append(dest, {"id": k, "status": "invalid", "calls": calls})
            return
        a, u = await pool.completion(
            sampler,
            REVIEW + "\n" + evidence + "\nDraft: " + json.dumps(doc),
            agreement.seed("dspy-confirm-review", k),
        )
        review = pool.parse_json(a)
        calls.append({"raw": a, "usage": u})
        ok = (
            not u["cut"]
            and isinstance(review, dict)
            and all(
                review.get(f) is True
                for f in ("identifiable", "neutral", "supported", "contradicted")
            )
        )
        agreement.append(
            dest,
            {
                "id": k,
                "status": "accepted" if ok else "rejected",
                "calls": calls,
                "item": item(k, s, doc),
            },
        )

    await pb.run_all([one(k) for k in sorted(frame) if (k,) not in old])
    records = ledger(dest, ["id"], keys)
    if records.keys() != keys:
        raise ValueError("Missing DSPy drafts")
    q = {}
    seen = set()
    for (k,), r in sorted(records.items()):
        if r["status"] == "accepted":
            norm = " ".join(method.memory.terms(r["item"]["question"]))
            if norm not in seen:
                q[k] = r["item"]
                seen.add(norm)
    freeze(root / "questions.json", q)
    cal = {(k, t) for k in q for t in ("gold", "foil")}
    path = root / "calibration.jsonl"
    done = ledger(path, ["id", "kind"], cal)

    async def score(k, t):
        res = await grade.grade(
            pool.Judge(sampler),
            CODEBASES["dspy"],
            q[k],
            q[k]["gold_answer" if t == "gold" else "wrong"],
        )
        agreement.append(path, {"id": k, "kind": t, **res})

    await pb.run_all([score(k, t) for k, t in sorted(cal - done.keys())])
    gs = ledger(path, ["id", "kind"], cal)
    if gs.keys() != cal:
        raise ValueError("Incomplete calibration")
    means = (
        {
            t: fmean(v["score"] / 100 for (k, kind), v in gs.items() if kind == t)
            for t in ("gold", "foil")
        }
        if q
        else {}
    )
    modules = Counter(k.split("::")[0] for k in q)
    ok = (
        len(q) >= 16
        and len(modules) >= 3
        and means["gold"] >= 0.9
        and means["foil"] <= 0.15
    )
    summary = {
        "accepted": len(q),
        "modules": dict(modules),
        "calibration": means,
        "advance": ok,
    }
    freeze(root / "calibration.json", summary)
    print(summary, flush=True)
    return ok


def design():
    q = pool.read(OUT / "questions.json")
    if not pool.read(OUT / "calibration.json")["advance"]:
        raise ValueError("DSPy rubric screen failed")
    bank, chosen = method.study_data("dspy")
    threshold = pool.read(method.OUT / "dspy" / "cutoff.json")["threshold"]
    ss = {a: {} for a in ("base", "sheet", "selective")}
    full = (ROOT / "runs/direct-k5/cheatsheets/dspy.md").read_text()
    if (
        full.strip()
        != pool.read(ROOT / "runs/direct-k5/cheatsheets/dspy.json")["answer"].strip()
    ):
        raise ValueError("Original sheet changed")
    records = {}
    for k, v in sorted(q.items()):
        d = method.select(bank, chosen["index"], v["question"], threshold)
        ss["base"][k] = None
        ss["sheet"][k] = full
        ss["selective"][k] = bank[d]["locator"] + "\n" + bank[d]["note"] if d else None
        records[k] = {
            "definition": k,
            "selected": d,
            "question_sha256": dependence.digest(v["question"]),
            "rubric_sha256": dependence.digest(json.dumps(v, sort_keys=True)),
        }
    config = {
        "model": MODEL,
        "commit": CODEBASES["dspy"].commit,
        "budgets": [0, 5],
        "samples": 2,
        "seed": 12987,
        "effort": 500,
        "tool_effort": 900,
        "temperature": 1,
        "window": 65536,
        "max_tokens": 65536,
        "threshold": threshold,
        "sheet_sha256": dependence.digest(full),
        "tasks": records,
    }
    freeze(OUT / "evaluation.json", config)
    return q, ss, config


def report():
    q, sheets, cfg = design()
    arr, defs, inv = ev.data_for_report("dspy", folder=OUT, design=(q, sheets, cfg))
    pt, bs = stats.distribution(arr, defs, agreement.seed("dspy-confirm-ci"))
    r = ev.drop_unused(
        stats.interval_report(pt, bs, [("selective", "base"), ("selective", "sheet")])
    )
    labels = [k.split("::")[0] for k in sorted(q)]
    mods = {}
    for m in sorted(set(labels)):
        payload = {}
        for include in (True, False):
            ix = [i for i, l in enumerate(labels) if (l == m) == include]
            vals = {
                a: stats.endpoints(x[ix].mean(axis=0)[None])[0] for a, x in arr.items()
            }
            payload["alone" if include else "leave_out"] = {
                "definitions": len(ix),
                "E2": {a: float(v[0]) for a, v in vals.items()},
                "gain": float(vals["selective"][0] - vals["base"][0]),
            }
        mods[m] = payload
    diff = r["contrasts"]["selective minus base"]
    ok = (
        diff["E2"]["delta"] >= 3
        and diff["E2"]["task_95"][0] > 0
        and r["contrasts"]["selective minus sheet"]["E2"]["delta"] > 0
        and diff["k5_passed"]["delta"] >= -0.05
        and all(x["leave_out"]["gain"] >= 0 for x in mods.values())
    )
    r.update(
        inventory=inv,
        modules=mods,
        nonempty=sum(d["selected"] is not None for d in cfg["tasks"].values()),
        tasks=len(q),
        advance=bool(ok),
    )
    write_json(OUT / "result.json", r)
    print("DSPy", r["tasks"], r["nonempty"], diff["E2"], "advance", ok, flush=True)


async def main(stage):
    if stage == "tests":
        execute()
        return
    if stage == "report":
        report()
        return
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    if stage == "study":
        if await source_notes.author("dspy", s):
            await method.author("dspy", s)
            method.report("dspy")
        return
    if await author(s):
        await ev.run("dspy", s, folder=OUT, design=design(), share_draws=True)
        report()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["study", "tests", "evaluate", "report"])
    asyncio.run(main(p.parse_args().stage))
