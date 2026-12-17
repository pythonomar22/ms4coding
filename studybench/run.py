"""Generate the no-study and cheatsheet baselines: study, then answer. Grading is separate
(grade.py), and so is the summary (report.py).

usage: python -m studybench.run --run NAME [--codebases dspy,openclaw,commerce,openbot]
           [--conditions nostudy,cheatsheet] [--budgets direct,k5,k20] [--rollouts 3]
           [--limit N] [--study-calls 50] [--concurrency 512] [--model ID] [--effort E] [--exam test|dev|dev-b]
           [--context N] [--max-output N]
           [--answerer ID [--answerer-effort E]] [--opener ID]

--effort sets the reasoning effort of every call (0 to 0.99; default: the server's, 0.9), studying included: to
answer at another effort with the sheets of an earlier run, copy that run's cheatsheets/ into runs/NAME/ first.

Outputs go to runs/NAME/: cheatsheets/<codebase>.{json,md}, one JSON per trial under
trials/<codebase>/<condition>/<budget>/<question>__r<rollout>.json (full transcript and
per-call usage), progress.log and errors.log. Reruns skip finished cheatsheets and trials, so
an interrupted run resumes where it stopped.
"""
import argparse
import asyncio
import json
import tempfile
import time
import traceback
from pathlib import Path

from . import agent
from .config import (BUDGETS, CODEBASE_DIR, CODEBASES, CONDITIONS, EXAMS, HARNESS, MODEL, ROLLOUTS, RUNS_DIR,
                     STUDY_TOOL_CALLS, Codebase, tool_calls)
from .llm import LLM, Throttle
from .notebook import NAME as NOTEBOOK_TOOL, Notebook
from .tools import Repo


def write_json(path: Path, data: object, *, exclusive: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".json-write-") as scratch:
        tmp = Path(scratch) / "payload"
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        if exclusive:
            path.hardlink_to(tmp)
        else:
            tmp.replace(path)


def log(run_dir: Path, name: str, line: str):
    with open(run_dir / name, "a") as f:
        f.write(line + "\n")


class Run:
    def __init__(self, args):
        self.args = args
        self.dir = RUNS_DIR / args.run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.llm = LLM(args.model, Throttle(args.concurrency),
                       **({} if args.effort is None else {"reasoning_effort": args.effort}),
                       **({} if args.temperature is None else {"temperature": args.temperature}),
                       **({} if args.top_p is None else {"top_p": args.top_p}),
                       **({} if args.top_k is None else {"top_k": args.top_k}))
        if args.context:  # (the paid id's window is 1M: 65536 keeps the harness's own accounting as under the free id)
            self.llm.context = args.context
        if args.max_output:  # (the paid id's window is 1M: without this a looping answer runs on to its end)
            self.llm.max_output = args.max_output
        self.answerer = args.answerer and LLM(args.answerer, self.llm.throttle, **(
            {} if args.answerer_effort is None else {"reasoning_effort": args.answerer_effort}))
        self.opener = args.opener and LLM(args.opener, self.llm.throttle)
        for other in filter(None, (self.answerer, self.opener)):  # the same window and cap as --model's
            other.context = args.context or other.context
            other.max_output = args.max_output or None
        self.done = self.failed = self.skipped = 0
        self.total = 0

    async def cheatsheet(self, cb: Codebase, repo: Repo) -> str:
        path = self.dir / "cheatsheets" / f"{cb.name}.json"
        if not path.exists():
            start = time.monotonic()
            result = await agent.study(self.llm, repo, cb, self.args.study_calls)
            result.update(codebase=cb.name, commit=cb.commit, model=self.llm.model,
                          study_calls=self.args.study_calls, seconds=round(time.monotonic() - start))
            write_json(path, result)
            path.with_suffix(".md").write_text(result["answer"])
            log(self.dir, "progress.log", f"cheatsheet {cb.name}: {len(result['answer'].split())} words, "
                f"{result['tool_calls']} tool calls, {result['nudges']} nudges, {result['seconds']}s")
        return json.loads(path.read_text())["answer"]

    async def trial(self, cb: Codebase, repo: Repo, q: dict, condition: str, budget: str,
                    rollout: int, sheet: asyncio.Task | None):
        path = self.dir / "trials" / cb.name / condition / budget / f"{q['id']}__r{rollout}.json"
        if path.exists():
            self.skipped += 1
            return
        try:
            notes = await sheet if condition == "cheatsheet" else None
            async with self.llm.throttle:
                start = time.monotonic()
                result = await agent.answer(self.llm, repo, cb, q["question"], tool_calls(budget), notes,
                                            self.answerer or None, self.opener or None, self.args.opener_quiet,
                                            agent.scripted(NOTEBOOK_TOOL, self.args.notebook_first,
                                                           "practice" in (self.args.notebook or "").split("+"))
                                            if self.args.notebook_first else None)
            write_json(path, {"codebase": cb.name, "commit": cb.commit, "question_id": q["id"],
                              "topic": q["topic"], "condition": condition, "budget": budget,
                              "max_tool_calls": tool_calls(budget), "rollout": rollout, "model": self.llm.model,
                              "effort": self.args.effort, "temperature": self.args.temperature,
                              "top_p": self.args.top_p, "top_k": self.args.top_k,
                              "context": self.llm.context, "max_output": self.llm.max_output,
                              "exam": self.args.exam, "harness": HARNESS,
                              "answerer": self.args.answerer, "answerer_effort": self.args.answerer_effort,
                              "opener": self.args.opener, "opener_quiet": self.args.opener_quiet,
                              "notebook": self.args.notebook, "notebook_first": self.args.notebook_first,
                              "notebook_scripted": self.args.notebook_scripted,
                              "seconds": round(time.monotonic() - start, 1), **result})
            self.done += 1
        except Exception as e:
            self.failed += 1
            log(self.dir, "errors.log", f"{path.relative_to(self.dir)}: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}")

    async def progress(self):
        start, last = time.monotonic(), self.llm.stats.copy()
        while True:
            await asyncio.sleep(30)
            s, t = self.llm.stats, self.llm.throttle
            delta = s - last
            last = s.copy()
            log(self.dir, "progress.log", (
                f"[{time.monotonic() - start:6.0f}s] trials {self.done + self.skipped}/{self.total} "
                f"(failed {self.failed}) | active {t.active} cap {t.cap:.0f} | last 30s: "
                f"{delta['ok'] / 30:.1f} req/s, {delta['prompt_tokens'] / 30:.0f} in tok/s, "
                f"{delta['completion_tokens'] / 30:.0f} out tok/s, {delta['rate_limited']} rate-limited, "
                f"{sum(v for k, v in delta.items() if k.startswith('retry'))} retried, "
                f"{delta['bad_request']} prompt-too-long"))

    async def main(self):
        a = self.args
        log(self.dir, "progress.log", f"start {time.strftime('%Y-%m-%d %H:%M:%S')} {vars(a)}")
        jobs, sheets = [], {}
        for name in a.codebases:
            cb = CODEBASES[name]
            repo = Repo(CODEBASE_DIR / name, cb.hidden, Notebook.of(name, tuple(k for k in a.notebook.split("+") if k not in ("code", "practice")),
                                                             "practice" in a.notebook.split("+"))
                        if a.notebook is not None else None)
            repo.offered = not a.notebook_scripted
            questions = [json.loads(line) for line in open(EXAMS[a.exam] / f"{name}.jsonl")][:a.limit]
            if "cheatsheet" in a.conditions:  # (the baseline's sheet is written with the three tools, whatever the run offers)
                sheets[name] = asyncio.create_task(self.cheatsheet(cb, Repo(CODEBASE_DIR / name, cb.hidden)))
            for rollout in range(a.rollouts):
                for budget in a.budgets:
                    for condition in a.conditions:
                        for q in questions:
                            jobs.append((rollout, cb, repo, q, condition, budget, sheets.get(name)))
        jobs.sort(key=lambda j: j[0])  # every first rollout starts before any second one
        self.total = len(jobs)
        reporter = asyncio.create_task(self.progress())
        await asyncio.gather(*(self.trial(cb, repo, q, cond, budget, r, sheet)
                               for r, cb, repo, q, cond, budget, sheet in jobs))
        await asyncio.gather(*sheets.values(), return_exceptions=True)
        reporter.cancel()
        log(self.dir, "progress.log", f"finished: {self.done} new, {self.skipped} already done, "
            f"{self.failed} failed; llm stats {dict(self.llm.stats)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    csv = lambda s: s.split(",")
    p.add_argument("--run", required=True, help="run name; outputs go to runs/<run>/")
    p.add_argument("--codebases", type=csv, default=list(CODEBASES))
    p.add_argument("--conditions", type=csv, default=list(CONDITIONS))
    p.add_argument("--budgets", type=csv, default=list(BUDGETS))
    p.add_argument("--rollouts", type=int, default=ROLLOUTS)
    p.add_argument("--limit", type=int, default=None, help="first N questions per codebase")
    p.add_argument("--study-calls", type=int, default=STUDY_TOOL_CALLS)
    # 512, not thousands: a burst of ~1,000 new connections gets about half of them dropped by the server, and each
    # dropped socket then takes about a second to close on this machine, freezing the run for minutes (2026-11-28).
    p.add_argument("--concurrency", type=int, default=512, help="initial cap on concurrent trials")
    p.add_argument("--model", default=MODEL, help="model that studies and answers")
    p.add_argument("--effort", type=float, default=None, help="reasoning effort of every call (default: the server's)")
    p.add_argument("--temperature", type=float, default=None, help="sampling temperature of every call (default: the "
                   "server's, 1.0); a development probe of 12-06, not the protocol's")
    p.add_argument("--context", type=int, default=None, help="the window the harness assumes (default: the model "
                   "id's); with the paid id, 65536 answers as under the free one when the free tier is paused")
    p.add_argument("--max-output", type=int, default=None, help="the most tokens one call may write (default: the "
                   "window, which under the free id's 64K is what cuts a looping answer). For the 20-call budget "
                   "under the paid id: 65536, the number the harness asks for at the other budgets, while the "
                   "paid window holds the whole conversation and no tool output is removed")
    p.add_argument("--top-p", type=float, default=None, help="nucleus sampling of every call (default: the server's, "
                   "1.0); a development probe of 12-06 (the paper's Qwen runs used 0.95 with top-k 20)")
    p.add_argument("--top-k", type=int, default=None, help="top-k sampling of every call (default: the server's, none)")
    p.add_argument("--answerer", default=None, help="a second model that writes the final answer of tool-budget "
                   "trials from what --model searched (e.g. a studied adapter searches, the base model answers)")
    p.add_argument("--answerer-effort", type=float, default=None, help="the answerer's reasoning effort")
    p.add_argument("--opener", default=None, help="a second model that makes the first turn of tool-budget trials "
                   "(e.g. a studied adapter opens with the places it knows; --model, the base model, goes on "
                   "from there and answers)")
    p.add_argument("--opener-quiet", action="store_true", help="with --opener: its thinking is taken out of the "
                   "conversation, so --model goes on from its calls and their results alone")
    p.add_argument("--notebook", nargs="?", const="notes+questions", default=None,
                   help="offer search_notebook at tool budgets: the codebase indexed by the model's own study "
                        "writing (notebook.py). The value names the keys: notes+questions (default), notes, "
                        "questions, or code for the code's own text alone (the control: an index no study wrote); "
                        "+practice: the tool also gives the practice exam's points about the nearest questions, "
                        "and --notebook-first asks for them in one more scripted call")
    p.add_argument("--notebook-first", nargs="?", type=int, const=1, default=0, help="with --notebook: every "
                   "tool-budget trial opens with search_notebook on the question itself, a scripted call that no "
                   "model writes and that counts against the budget; the model goes on from its result. A number "
                   "N: the first N results of that search, N calls")
    p.add_argument("--notebook-scripted", action="store_true", help="with --notebook-first: the scripted search is "
                   "the only use of the notebook; search_notebook is not among the tools offered and the prompt "
                   "does not name it (the model goes on with grep, glob and read_file)")
    p.add_argument("--exam", choices=list(EXAMS), default="test",
                   help="test: the exams (testsets/); dev, dev-b: the development questions recipes are chosen on "
                        "(devsets/a exam-like, devsets/b stricter; config.EXAMS)")
    args = p.parse_args()
    if args.notebook_first and args.notebook is None:
        p.error("--notebook-first needs --notebook")
    if args.notebook_scripted and not args.notebook_first:
        p.error("--notebook-scripted needs --notebook-first")
    asyncio.run(Run(args).main())


if __name__ == "__main__":
    main()
