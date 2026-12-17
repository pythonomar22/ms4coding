"""Diagnostic (development sets only): what a run's answers did, read from the trials without grading them.

usage: python -m studybench.experiments.judge_free runs/dev-<a> runs/dev-b-<a> [...] [--codebase commerce]

Per run and budget: trials, mean cost (input/6 + output), search turns per trial and the share with more than one,
tool calls, the share of the question's evidence lines the reads show over the whole episode (read_file outputs as
printed, cuts included), final-turn thinking characters, and answers whose program block is empty. For reading an
arm while the judge is unavailable; the final comparison uses the judge's grades.
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from ..config import EXAMS, ROOT

ROW = re.compile(r"^\s*(\d+)  ", re.M)


def evidence(exam: str, codebase: str) -> dict[str, list[tuple[str, int, int]]]:
    return {q["id"]: [(e["path"], e["start_line"], e["end_line"]) for e in q["evidence"]]
            for q in map(json.loads, open(EXAMS[exam] / f"{codebase}.jsonl"))}


def shown(messages: list[dict]) -> dict[str, set[int]]:
    asked = {c["id"]: json.loads(c["function"]["arguments"]) for m in messages if m["role"] == "assistant"
             for c in m.get("tool_calls") or [] if c["function"]["name"] == "read_file"}
    out = defaultdict(set)
    for m in messages:
        if m["role"] == "tool" and m.get("tool_call_id") in asked:
            out[str(asked[m["tool_call_id"]].get("path", "")).removeprefix("./")] |= {int(x) for x in ROW.findall(m["content"] or "")}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--codebase", default="")
    a = p.parse_args()
    print("| run | codebase | budget | trials | cost | search turns | >1 turn | calls | evidence shown | final thinking chars |")
    print("|---|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for run in a.runs:
        cells = defaultdict(list)
        for path in sorted((ROOT / run / "trials").rglob("*.json")):
            t = json.loads(path.read_text())
            if a.codebase and t["codebase"] != a.codebase:
                continue
            cells[t["codebase"], t.get("exam", "dev"), t["budget"]].append(t)
        for (cb, exam, budget), trials in sorted(cells.items()):
            ev = evidence(exam, cb)
            turns, share, think = [], [], []
            for t in trials:
                msgs = t["messages"]
                turns.append(sum(1 for m in msgs if m["role"] == "assistant" and m.get("tool_calls")))
                seen = shown(msgs)
                lines = [(p, i) for p, lo, hi in ev[t["question_id"]] for i in range(lo, hi + 1)]
                share.append(sum(i in seen.get(p, ()) for p, i in lines) / max(1, len(lines)))
                final = next((m for m in reversed(msgs) if m["role"] == "assistant"), {})
                think.append(len(final.get("reasoning_content") or ""))
            mean = statistics.fmean
            print(f"| {run} | {cb} {exam} | {budget} | {len(trials)} | {mean(t['input_tokens'] / 6 + t['output_tokens'] for t in trials):,.0f} "
                  f"| {mean(turns):.2f} | {mean(x > 1 for x in turns):.0%} | {mean(t['tool_calls'] for t in trials):.2f} "
                  f"| {mean(share):.0%} | {statistics.median(think):,.0f} |")


if __name__ == "__main__":
    main()
