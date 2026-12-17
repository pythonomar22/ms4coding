"""Diagnostic (privileged, development sets only): an adapter answering development questions after a scripted opening
move that shows everything the question needs, so its score measures the answer turn alone, without search noise.

usage: python -m studybench.experiments.fixed_reads <codebase> --model tinker://... --run NAME [--rollouts 3]
           [--concurrency 40]
-> runs/<NAME>/trials/<codebase>/nostudy/k5/ (exam-style trials of both development sets; grade with ./run.sh grade)

The move reads (1) every evidence span of the question, in windows that each fit under the read tool's 8,000-character
cut (a window that would be cut is split), and (2) the opening lines (up to 40) of every definition the gold program
imports that the evidence does not already show: the API a program needs, which evidence spans often leave out. The
first oracle-read probe (2026-11-29, `after_f2/oracle_reads.py`) read 150-line windows, 153 of 501 of which the cut
shortened, and none of the API: it understated the answer turn's ceiling (NOTES.md, 2026-11-30). The budget stated in
the system prompt is the number of reads, so the exam's "You have used all N tool calls" follows them, as at k5.
Cost here is not the exam's (more reads than five): compare accuracy only.
"""
import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, DEVSET_DIR, ROOT
from ..practice import graph
from ..train import episode, study_exam

SETS = {"dev": DEVSET_DIR / "a", "dev-b": DEVSET_DIR / "b"}
HEAD = 40       # lines of a definition's opening shown as its API
PAD = 3         # lines of context around an evidence span
JOIN = 12       # spans in one file closer than this many lines share a window
CUT = "[cut at the size limit"


async def fits(name: str, path: str, lo: int, hi: int) -> list[tuple[int, int]]:
    """The window as reads that the tool shows whole: halved until no read is cut."""
    shown = await episode.repo(name).call("read_file", json.dumps({"path": path, "start_line": lo, "end_line": hi}))
    if CUT not in shown or hi - lo < 10:
        return [(lo, hi)]
    mid = (lo + hi) // 2
    return await fits(name, path, lo, mid) + await fits(name, path, mid + 1, hi)


def imported(name: str, program: str) -> list[tuple[str, str]]:
    """(module, name) for each name the gold program imports from the repository (standard library and packages
    left out: Python modules outside the code roots' packages, TypeScript modules that are not relative paths)."""
    out = []
    for module, names in re.findall(r"^from\s+([\w.]+)\s+import\s+(\([^)]*\)|[^\n]+)", program, re.M):
        out += [(module, n) for n in re.findall(r"\b(\w+)(?:\s+as\s+\w+)?\s*(?:,|\)|$)", names.strip("() \n") + ",")]
    for names, module in re.findall(r"^import\s*(?:type\s*)?\{([^}]*)\}\s*from\s*[\"']([^\"']+)[\"']", program, re.M):
        if module.startswith("."):
            out += [(module, n.replace("type ", "").split(" as ")[0].strip()) for n in names.split(",") if n.strip()]
    packages = {Path(n["path"]).parts[-2] for n in graph.load(name)["nodes"].values() if n["kind"] == "file"}
    return [(m, n) for m, n in out if m.startswith(".") or m.split(".")[0] in packages]


def definition(name: str, module: str, symbol: str) -> dict | None:
    """The code graph's top-level definition of `symbol` in the module a program imports it from."""
    tail = module.strip("./").replace(".", "/") if "/" not in module else module.strip("./")
    found = [n for n in graph.load(name)["nodes"].values()
             if n["kind"] != "file" and n["qual"] == symbol and not n.get("test")]
    near = [n for n in found if tail.split("/")[-1] in n["path"]]
    return near[0] if near else found[0] if len(found) == 1 else None


async def move(name: str, q: dict) -> tuple[dict, dict]:
    """The scripted opening move for a question, and what it covers."""
    files = {}
    for e in sorted(q["evidence"], key=lambda e: (e["path"], e["start_line"])):
        last = len(study_exam.units.lines_of(name, e["path"]))
        lo, hi = max(1, e["start_line"] - PAD), min(last, e["end_line"] + PAD)
        w = files.setdefault(e["path"], [])
        if w and lo <= w[-1][1] + JOIN:
            w[-1] = (w[-1][0], max(w[-1][1], hi))
        else:
            w.append((lo, hi))
    windows = [(p, a, b) for p, ws in files.items() for lo, hi in ws for a, b in await fits(name, p, lo, hi)]
    api, missing = [], []
    for module, symbol in imported(name, q["gold_answer"]):
        d = definition(name, module, symbol)
        if d is None:
            missing.append(symbol)
            continue
        lo, hi = d["start"], min(d["end"], d["start"] + HEAD - 1)
        if any(p == d["path"] and a <= lo and hi <= b for p, a, b in windows + api):
            continue
        api += [(d["path"], a, b) for a, b in await fits(name, d["path"], lo, hi)]
    reads = windows + api
    places = [text for _, text in study_exam.located(name, [{"path": p, "start": a, "end": b} for p, a, b in reads])]
    calls = [{"path": p, "start_line": a, "end_line": b} for p, a, b in sorted(reads)]
    return study_exam.turn(study_exam.LEAD, places, calls), {"evidence_reads": len(windows), "api_reads": len(api),
                                                              "api_unresolved": missing}


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(model_path=a.model)
    out = ROOT / "runs" / a.run / "trials" / a.codebase / "nostudy" / "k5"
    out.mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(a.concurrency)
    work = [(exam, json.loads(line)) for exam, d in SETS.items() for line in open(d / f"{a.codebase}.jsonl")]
    moves = {q["id"]: await move(a.codebase, q) for _, q in work}

    async def one(exam: str, q: dict, r: int):
        path = out / f"{q['id']}__r{r}.json"
        if path.exists():
            return
        turn, cover = moves[q["id"]]
        async with gate:
            t0 = time.time()
            ep = await episode.play(sampler, a.codebase, q["question"], len(turn["tool_calls"]), 40_000, 65_536,
                                    first_turn=turn, record_api_errors=True,
                                    seed=int.from_bytes(hashlib.sha256(f"{q['id']}|{r}".encode()).digest()[:4], "big") % 2**30)
        path.write_text(json.dumps({
            "codebase": a.codebase, "commit": CODEBASES[a.codebase].commit, "question_id": q["id"], "topic": q["topic"],
            "condition": "nostudy", "budget": "k5", "max_tool_calls": len(turn["tool_calls"]), "rollout": r,
            "model": a.model, "effort": None, "exam": exam, "harness": "fixed-reads", "seconds": round(time.time() - t0, 1),
            "answer": ep.answer, "tool_calls": ep.tool_calls, "nudges": 0, "model_calls": len(ep.calls),
            "input_tokens": ep.input_tokens, "output_tokens": ep.output_tokens, "cached_tokens": 0,
            "calls": [{"finish_reason": "length" if ep.truncated else "stop"}], "fixed_reads": cover,
            "messages": ep.messages}))
    await asyncio.gather(*(one(exam, q, r) for exam, q in work for r in range(a.rollouts)))
    reads = [moves[q["id"]][1] for _, q in work]
    print(f"[{a.codebase}] {a.run}: {len(work)} questions x {a.rollouts}; reads a question: evidence "
          f"{sum(r['evidence_reads'] for r in reads) / len(reads):.1f}, API {sum(r['api_reads'] for r in reads) / len(reads):.1f}; "
          f"imported names not found in the code graph: {sum(len(r['api_unresolved']) for r in reads)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--model", required=True, help="a sampler checkpoint (tinker://...)")
    p.add_argument("--run", required=True)
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=40)
    asyncio.run(main(p.parse_args()))
