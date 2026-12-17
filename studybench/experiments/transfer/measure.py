"""Reconcile archived controls with fresh trials and export paired numeric records."""
import csv
import hashlib
import json
from collections import Counter

from ... import agent
from ...config import CODEBASES, tool_calls
from ..confirm.audit import grade_path, index, result, verify_grade
from ..confirm.freeze import digest, protect, rows, sha
from ..publication.records import read, run_name
from .evaluate import checked
from .plan import ALL, CONTROLS, DOC, EXAM, EXAMS, GRID, RUNS_DIR, check, sheet


def archived(name, qmap, verified):
    for arm in CONTROLS:
        note = sheet(name) if arm == "sheet" else None
        condition = "cheatsheet" if note else "nostudy"
        prefix = "base" if arm == "sheet" else arm
        for b in ALL:
            stem = prefix + ("-k20" if b == "k20" else "")
            folder = RUNS_DIR / run_name(stem, "test", name) / "trials" / name / condition / b
            system = agent.answer_prompt(CODEBASES[name], tool_calls(b), note)
            for path in sorted(folder.glob("*.json")):
                t = json.loads(path.read_bytes())
                q = qmap[t["question_id"]]
                key = "test", name, q["topic"], q["id"]
                g = json.loads(grade_path(path).read_bytes())
                verify_grade(g, q, t["answer"])
                old = verified[arm][b][key][t["rollout"]]
                if (old["score"] != g["score"] or t["messages"][0]["content"] != system
                        or t["messages"][1]["content"] != q["question"]
                        or t["messages"][-1]["content"] != t["answer"]):
                    raise ValueError("Inconsistent archived control")
                yield arm, b, path, t, q, g


def fresh(name):
    for budget, arms in GRID.items():
        for arm in arms:
            for path, t, q in checked(name, arm, budget):
                yield arm, budget, path, t, q, result(path, t, q)
        index.cache_clear()


def measurements():
    for n in EXAM:
        check(n)
    verified = read(exam=True, arms=CONTROLS)
    receipts = {}
    for n in EXAM:
        qmap = {q["id"]: q for q in rows(EXAMS["test"] / (n + ".jsonl"))}
        hashes = {}
        for source in (archived(n, qmap, verified), fresh(n)):
            for arm, budget, path, t, q, g in source:
                receipt = hashes.setdefault(f"{arm}/{budget}", hashlib.sha256())
                receipt.update(bytes.fromhex(sha(path)))
                receipt.update(bytes.fromhex(sha(grade_path(path))))
                if digest(t["answer"]) != g.get("answer_hash", digest(t["answer"])):
                    raise ValueError("Incorrect answer digest")
                yield dict(repo=n, question=digest(q["id"])[:24], topic=digest(q["topic"])[:16],
                           trial=t["rollout"], arm=arm, budget=budget, score=g["score"],
                           prompt=t["input_tokens"], output=t["output_tokens"], tools=t["tool_calls"],
                           cached=t.get("cached_tokens", 0), empty=int(not t["answer"].strip()),
                           capped=int(t["calls"][-1]["finish_reason"] == "length"),
                           elided=t["calls"][-1].get("elided_tool_outputs", 0))
        receipts[n] = {k: v.hexdigest() for k, v in hashes.items()}
        print("Verified", n, len(hashes), "cells", flush=True)
    protect(DOC / "receipts.json", {"sha256": receipts})


if __name__ == "__main__":
    data = list(measurements())
    counts = Counter((r["repo"], r["arm"], r["budget"]) for r in data)
    expected = len(EXAM) * (sum(map(len, GRID.values())) + len(CONTROLS) * len(ALL))
    if len(counts) != expected or set(counts.values()) != {150}:
        raise ValueError("Incomplete cells")
    with (DOC / "measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(len(data), "observations")
