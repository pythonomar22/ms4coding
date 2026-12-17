"""Diagnostic (development sets, measuring only; 2026-12-07): do the programs in a system's answers run? The exam's
judge scores an answer against its rubric and runs nothing (the paper's lenient grading); the paper's strict
grading gives an answer whose code fails its check a zero. This runs each answer's program in the practice sandbox
(the real repository, as a user would) and counts how it ends.

usage: python -m studybench.experiments.staged.programs_run <codebase> <budget> <label>=<run>[:condition][,<run>...] ...
           [--rollouts 3]
-> one line an arm: answers, share with a program, share whose program imports the repository's code and runs
   clean (exit 0 with output and no failed assertion printed), and how the others end (a program that runs
   without importing the repository is counted apart); with the judge of record's mean score of each group

Why: the audit of the student's own first-ranked closed-book answers (12-07) found 11 programs of 12 that would not
run; run, 5% of 672 do. Whether that is the studied adapters' own weakness or every system's is what this reads.
"""
import argparse
import asyncio
import collections
import glob
import json
import os
import statistics

import re

from ...config import ROOT
from ...practice import contracts
from ...practice.corpus import CORPORA

JUDGE = "codex_gpt-6.1-terra"
FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.S)
CODE = {"python", "py", "python3", "typescript", "ts", "javascript", "js", "tsx"}


def program(answer: str) -> str | None:
    """The answer's program: its last fenced block marked as code of the language, or, when none is marked, its
    last fenced block. (The unstudied model often ends with a second, unmarked block of the output it expects:
    the last block of all, which the practice pipeline takes from the student's answers, would be that listing.)"""
    blocks = FENCE.findall(answer)
    marked = [body for lang, body in blocks if lang.lower() in CODE]
    return marked[-1] if marked else blocks[-1][1] if blocks else None


async def main(a) -> None:
    cpu = asyncio.Semaphore(6)

    async def ran(text: str) -> str:
        code_text = program(text)
        if code_text is None:
            return "no program"
        async with cpu:
            code, output = await contracts.run_checked(a.codebase, code_text)
        if code == 0:  # (a closed-book program that models the behaviour in its own code runs too: told apart)
            return "runs clean" if re.search(CORPORA[a.codebase].imports, code_text, re.M) else "runs, without the repository"
        last = (output.strip().splitlines() or ["?"])[-1]
        return last.split(":")[0][:28] if code > 0 else output.split(":")[0][:28]

    for arm in a.arms:
        label, _, runs = arm.partition("=")
        trials = []
        for run in runs.split(","):
            run, _, condition = run.partition(":")
            for f in sorted(glob.glob(str(ROOT / "runs" / run / "trials" / a.codebase / (condition or "nostudy") / a.budget / "*.json"))):
                if int(f.rsplit("__r", 1)[1].split(".")[0]) < a.rollouts:
                    g = f.replace("/trials/", f"/grades/{JUDGE}/")
                    trials.append((json.load(open(f)), json.load(open(g)).get("score") if os.path.exists(g) else None))
        ends = await asyncio.gather(*(ran(t["answer"] or "") for t, _ in trials))
        count = collections.Counter(ends)
        score = lambda keep: [s for (_, s), e in zip(trials, ends) if s is not None and keep(e)]  # noqa: E731
        clean, rest = score(lambda e: e == "runs clean"), score(lambda e: e != "runs clean")
        print(f"{label} ({a.budget}): {len(trials)} answers; a program in {1 - count['no program'] / len(trials):.0%}; "
              f"runs the repository's code clean {count['runs clean'] / len(trials):.0%}"
              + (f" (their score {statistics.fmean(clean):.1f}; the others' {statistics.fmean(rest):.1f})" if clean and rest else "")
              + f"; the others end: {[(k, v) for k, v in count.most_common(6) if k != 'runs clean']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase")
    p.add_argument("budget", choices=["direct", "k5"])
    p.add_argument("arms", nargs="+", metavar="label=run[:condition][,run...]")
    p.add_argument("--rollouts", type=int, default=3)
    asyncio.run(main(p.parse_args()))
