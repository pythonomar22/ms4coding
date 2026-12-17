"""Validation: a model on every held-out practice task, as exam questions, at each budget (the exam's own prompts).

The held-out tasks (data.WATCH, never trained on) are the validation set recipes are chosen on; the exam is the test
set, run only on frozen finalists. Each task is played as an exam question: direct (the exam's no-repository system
prompt, one call) and kN (the exam's tools and budget; episode.play), with the window as the only length limit, as on
the exam. Recorded per episode: hidden-case pass rate, exam cost (input/6 + output), tool calls, cut-offs, and what
the search showed (evidence.seen over the task's source definitions).

usage: ./run.sh train-validate <codebase> --name <label> [--model tinker://...sampler_weights/...] [--budgets 0,5]
       [--samples 4]
-> runs/validate/<label>/<codebase>/{episodes.jsonl, summary.json}; compare labels with `--compare a,b`
"""
import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import random
import statistics
import sys
import time

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..practice.corpus import CORPORA
from ..run import write_json
from . import data, episode, evidence, grade, render

BASE = ROOT / "runs" / "validate"
mean = lambda xs: statistics.fmean(xs) if xs else float("nan")  # noqa: E731


def held_out(name: str) -> list[data.Task]:
    return [t for t in data.tasks(name) if t.watch]


def multi_file(defs: list[dict]) -> bool:
    return len({d["path"] for d in defs}) > 1


def select_tasks(pool, ids):
    if not isinstance(ids, list) or not ids or not all(isinstance(k, str) for k in ids):
        raise ValueError("Expected a nonempty list of task IDs")
    selected = set(ids)
    tasks = [t for t in pool if t.id in selected]
    if len(tasks) != len(ids) or len(selected) != len(ids):
        raise ValueError("Unknown or duplicate task in population")
    return tasks


def population_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def population(name, pool, split):
    if split == "watch":
        return [t for t in pool if t.watch]
    train, challenge = data.grouped_split(pool)
    if split == "challenge":
        return challenge
    if split == "memory-transfer":
        from ..experiments.practice_memory import transfer_population
        return transfer_population(name, train)
    raise ValueError(f"Unknown split {split}")


async def run(a) -> None:
    load_dotenv(ROOT / ".env")
    out = BASE / a.name / a.codebase
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        await evaluate(a, out)


async def supplied_reads(name, pool, tasks, condition):
    if condition == "ordinary":
        return {}
    from ..tools import clip
    from .render import TOKENIZER
    repo = episode.repo(name)
    choices = {}
    for t in pool:
        d = t.defs[0]
        if d["id"] in choices:
            continue
        args = {"path": d["path"], "start_line": d["start"], "end_line": min(d["end"], d["start"] + 49)}
        obs = clip(await repo.read_file(**args))
        choices[d["id"]] = args, len(TOKENIZER.encode_ordinary(obs))
    reads = {}
    for t in tasks:
        args, length = choices[t.defs[0]["id"]]
        if condition == "unrelated":
            excluded = {d["path"] for d in t.defs}
            pool_by_size = [(abs(size - length), key, candidate) for key, (candidate, size) in choices.items()
                            if candidate["path"] not in excluded]
            _, _, args = min(pool_by_size)
        reads[t.id] = args
    return reads


def key(row):
    return row["task"], row["budget"], row["sample"]


def resume_rows(path):
    """Called with the run lock held. Preserve an interrupted append and retry its episode."""
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
                path.with_name(f"{path.name}.{time.time_ns()}.partial").write_bytes(line)
                stream.truncate(start)
                break
            if not line.endswith(b"\n"):
                stream.seek(0, 2)
                stream.write(b"\n")
                break
    return rows


async def evaluate(a, out):
    manifest = out / "config.json"
    if a.render_order is None:
        a.render_order = json.loads(manifest.read_text()).get("render_order", "legacy") if manifest.exists() else "server"
    pool = data.tasks(a.codebase)
    tasks = population(a.codebase, pool, a.split)
    if getattr(a, "task_list", None):
        from pathlib import Path
        tasks = select_tasks(tasks, json.loads(Path(a.task_list).read_text()))
    if not tasks or min(a.samples, a.window, a.max_tokens) < 1 or (a.concurrency is not None and a.concurrency < 1) or not a.budgets or min(a.budgets) < 0 or len(set(a.budgets)) != len(a.budgets):
        raise ValueError("Expected a nonempty unique budget grid, samples and tasks")
    if a.first_read != "ordinary" and 0 in a.budgets:
        raise ValueError("Supply a read only in a tool-using condition")
    sheet = None
    if a.cheatsheet:
        sheet = (ROOT / "runs/direct-k5/cheatsheets" / (a.codebase + ".md")).read_text()
    elif a.study_index:
        record = json.loads((ROOT / "runs/study-index" / a.codebase / "study.json").read_text())
        if record["codebase"] != a.codebase or record["commit"] != CODEBASES[a.codebase].commit:
            raise ValueError("Study index and evaluation checkout differ")
        sheet = record["index"]
    reads = await supplied_reads(a.codebase, pool, tasks, a.first_read)
    config = {k: v for k, v in vars(a).items() if k not in ("compare", "concurrency", "task_list", "final_effort", "practice_memory", "memory_bank", "sheet_passages")}
    notes, retrieval_ns = {}, {}
    bank = getattr(a, "memory_bank", "original")
    if bank != "original" and not getattr(a, "practice_memory", None):
        raise ValueError("Select a practice-memory condition when using a different bank")
    if getattr(a, "practice_memory", None):
        from ..experiments.practice_memory import REPEAT, sheets
        notes, selected, retrieval_ns = sheets(a.codebase, tasks, a.practice_memory, a.split == "memory-transfer",
                                               bank_root=REPEAT if bank == "replica" else None)
        config.update(practice_memory=a.practice_memory, retrieved=selected)
        if bank != "original":
            config["memory_bank"] = bank
    if passages := getattr(a, "sheet_passages", None):
        from ..experiments.cheatsheet_passages import sheets as from_sheet
        notes, selected, retrieval_ns, source_hash = from_sheet(a.codebase, tasks, passages == "shuffled")
        config.update(sheet_passages=passages, retrieved=selected, source_sheet_sha256=source_hash)
    final_effort = getattr(a, "final_effort", render.EFFORT)
    if final_effort != render.EFFORT:
        config["final_effort"] = final_effort
    if getattr(a, "task_list", None):
        config["task_subset_sha256"] = population_digest([t.id for t in tasks])
    config.update(schema=2, base_model=MODEL, commit=CODEBASES[a.codebase].commit,
                  pool_sha256=hashlib.sha256(CORPORA[a.codebase].out("contracts", "prompts.jsonl").read_bytes()).hexdigest(),
                  sheet_sha256=hashlib.sha256(sheet.encode()).hexdigest() if sheet else None,
                  tasks=[t.id for t in tasks], supplied_reads=reads)
    path = out / "episodes.jsonl"
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        prior.setdefault("render_order", "legacy")
        prior.setdefault("seed", None)
        prior.setdefault("study_index", False)
        if prior != config:
            raise ValueError(f"Evaluation configuration differs from {manifest}. Choose a fresh label.")
    if path.exists() and not manifest.exists():
        raise ValueError(f"Missing evaluation manifest for {path}")
    write_json(manifest, config)
    if retrieval_ns and not (out / "retrieval-time-ns.json").exists():
        write_json(out / "retrieval-time-ns.json", retrieval_ns)
    rows = resume_rows(path)
    done = {key(r) for r in rows}
    expected = {(t.id, b, k) for t in tasks for b in a.budgets for k in range(a.samples)}
    if len(rows) != len(done) or done - expected:
        raise ValueError(f"Duplicate or unexpected rows in {path}")
    jobs = [(t, b, k) for t in tasks for b in a.budgets for k in range(a.samples)
            if (t.id, b, k) not in done]
    if jobs:
        service = tinker.ServiceClient()
        sampler = (await service.create_sampling_client(model_path=a.model) if a.model
                   else await service.create_sampling_client(base_model=MODEL))
    print(f"[{a.codebase}] {a.name}: {len(jobs)} episodes to run ({len(done)} already done)", flush=True)
    admission = min(a.concurrency or len(jobs), len(jobs))
    t0, gate = time.time(), asyncio.Semaphore(admission)
    active = peak = 0

    errors = []

    async def one(task, budget, k):
        try:
            await play(task, budget, k)
        except Exception as e:  # recorded and reported, never silently dropped: the summary counts them
            errors.append(f"{task.id} k{budget}: {type(e).__name__}: {e}")
            print(f"[{a.codebase}] ERROR k{budget} {task.id[:60]}: {type(e).__name__}: {e}", flush=True)

    async def play(task, budget, k):
        nonlocal active, peak
        seed = (int.from_bytes(hashlib.sha256(f"{a.seed}|{task.id}|{budget}|{k}".encode()).digest()[:4],
                               "big") % (2**30) if a.seed is not None else None)
        async with gate:
            active += 1
            peak = max(peak, active)
            try:
                ep = await episode.play(sampler, a.codebase, task.question, budget, a.max_tokens, a.window,
                                        cheatsheet=notes.get(task.id, sheet), first_read=reads.get(task.id), seed=seed,
                                        render_order=a.render_order, final_effort=final_effort)
            finally:
                active -= 1
        g = await grade.score(a.codebase, ep.answer, task.hidden, task.expected)
        s = evidence.seen(task.defs, ep.messages)
        r = {"task": task.id, "budget": budget, "sample": k, "multi_file": multi_file(task.defs), **g,
             "cost": ep.cost, "input_tokens": ep.input_tokens, "output_tokens": ep.output_tokens,
             "tool_calls": ep.tool_calls, "model_calls": len(ep.calls), "truncated": ep.truncated, "failed": ep.failed,
             "seen": s, "seen_main": bool(s and s[0]), "seen_share": mean([float(x) for x in s]),
             "shown_spans": evidence.spans(ep.messages),
             "tools_used": [tc["function"]["name"] + " " + tc["function"]["arguments"]
                            for m in ep.messages if m["role"] == "assistant" for tc in m.get("tool_calls", [])],
             "answer": ep.answer, "seconds": round(ep.seconds), **last_reply(ep.messages)}
        with path.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[{a.codebase}] k{budget} {ep.tool_calls} tools  cost {ep.cost:>7.0f}  passed {g['passed']:.2f}"
              f"{'  CUT' if ep.truncated else ''}{'  FAILED ' + ep.failed if ep.failed else ''}  {ep.seconds:4.0f}s  "
              f"{task.id[:60]}", flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    if jobs:
        print(f"[{a.codebase}] {a.name}: peak {peak} active sampling episodes", flush=True)
    if errors:
        write_json(out / "errors.json", {"errors": errors})
        raise RuntimeError(f"{len(errors)} episodes failed; rerun this label to complete the grid")
    rows = list(map(json.loads, path.read_text().splitlines()))
    if len(rows) != len(expected) or {key(r) for r in rows} != expected:
        raise RuntimeError("Incomplete evaluation grid")
    summary = summarize(rows)
    summary["errors"] = []
    write_json(out / "summary.json", summary)
    (out / "errors.json").unlink(missing_ok=True)
    print(f"[{a.codebase}] {a.name}: done in {time.time() - t0:.0f}s")
    print(table({a.name: summary}))


def last_reply(messages: list[dict]) -> dict:
    """The final reply's shape, to tell why an answer is empty: a tool call where none was offered, or no text."""
    m = next((m for m in reversed(messages) if m["role"] == "assistant"), {})
    return {"last_tool_calls": [tc["function"]["name"] for tc in m.get("tool_calls", [])],
            "last_thinking": (m.get("reasoning_content") or "")[-800:]}


def per_task(rows: list[dict], key: str) -> dict[str, float]:
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(float(r[key]))
    return {t: mean(v) for t, v in by.items()}


def summarize(rows: list[dict]) -> dict:
    """Per budget: task-averaged pass rate, solved share, cost, cut-offs, tool use and evidence, overall and by slice."""
    out = {}
    for b in sorted({r["budget"] for r in rows}):
        rs = [r for r in rows if r["budget"] == b]
        s = {}
        for label, sub in (("all", rs), ("multi_file", [r for r in rs if r["multi_file"]]),
                           ("one_file", [r for r in rs if not r["multi_file"]])):
            if not sub:
                continue
            s[label] = {"tasks": len({r["task"] for r in sub}), "episodes": len(sub),
                        "passed": mean(list(per_task(sub, "passed").values())),
                        "solved": mean([r["passed"] == 1.0 for r in sub]),
                        "cost": mean([r["cost"] for r in sub]), "output_tokens": mean([r["output_tokens"] for r in sub]),
                        "truncated": mean([r["truncated"] for r in sub]), "failed": mean([bool(r["failed"]) for r in sub]),
                        "empty": mean([not r["answer"].strip() and not r["truncated"] for r in sub]),
                        "tool_calls": mean([r["tool_calls"] for r in sub])}
            if b:
                found = [r for r in sub if r["seen_main"]]
                voluntary = [r for r in sub if r["tool_calls"] < b and not r["failed"]
                             and not r["truncated"] and r["answer"].strip()]
                s[label] |= {"seen_main": mean([r["seen_main"] for r in sub]),
                             "seen_share": mean([r["seen_share"] for r in sub]),
                             "passed_when_seen": mean([r["passed"] for r in found]) if found else None,
                             "passed_when_not_seen": (mean([r["passed"] for r in sub if not r["seen_main"]])
                                                      if len(found) < len(sub) else None),
                             "stopped_early": len(voluntary) / len(sub),
                             "stopped_early_unseen": sum(not r["seen_main"] for r in voluntary) / len(sub)}
        out[f"k{b}"] = s
    return out


def table(summaries: dict[str, dict]) -> str:
    cols = ["passed", "solved", "cost", "truncated", "empty", "tool_calls", "seen_main", "passed_when_seen",
            "passed_when_not_seen", "stopped_early_unseen"]
    lines = ["| run | budget | slice | tasks | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 4)]
    for name, s in summaries.items():
        for b, slices in s.items():
            if b == "errors":
                continue
            for label, m in slices.items():
                vals = [("" if m.get(c) is None else format(m[c], ".0f" if c == "cost" else ".3f")) for c in cols]
                lines.append(f"| {name} | {b} | {label} | {m['tasks']} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def paired(a: list[dict], b: list[dict], budget: int, key: str = "passed", boots: int = 2000) -> tuple[float, float, float]:
    """Mean per-task difference b - a over tasks both ran, with a 95% bootstrap interval over tasks."""
    x = per_task([r for r in a if r["budget"] == budget], key)
    y = per_task([r for r in b if r["budget"] == budget], key)
    d = [y[t] - x[t] for t in x if t in y]
    rng = random.Random(0)
    bs = sorted(mean(rng.choices(d, k=len(d))) for _ in range(boots))
    return mean(d), bs[int(0.025 * boots)], bs[int(0.975 * boots)]


def compare(codebase: str, names: list[str]) -> None:
    rows = {n: list(map(json.loads, (BASE / n / codebase / "episodes.jsonl").read_text().splitlines())) for n in names}
    common = None
    for n in names:
        cfg = json.loads((BASE / n / codebase / "config.json").read_text())
        task_ids = cfg.get("tasks") or [t.id for t in held_out(codebase)]
        expected = {(t, b, k) for t in task_ids for b in cfg["budgets"] for k in range(cfg["samples"])}
        if {key(r) for r in rows[n]} != expected or len(rows[n]) != len(expected):
            raise ValueError(f"Incomplete or duplicated evaluation grid in {n}")
        signature = (expected, cfg["max_tokens"], cfg["window"], cfg.get("pool_sha256"), cfg.get("schema"),
                     cfg.get("render_order", "legacy"), cfg.get("seed"))
        if common is not None and common != signature:
            raise ValueError("Different evaluation grids or protocols")
        common = signature
    print(table({n: summarize(r) for n, r in rows.items()}))
    ref = names[0]
    for n in names[1:]:
        for b in sorted({r["budget"] for r in rows[n]} & {r["budget"] for r in rows[ref]}):
            for metric in ("passed", "cost"):
                m, lo, hi = paired(rows[ref], rows[n], b, metric)
                print(f"{n} - {ref}, k{b}, {metric}: {m:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["dspy", "openclaw", "commerce", "openbot"])
    p.add_argument("--name", help="label of this evaluation (e.g. base, opsd-2)")
    p.add_argument("--model", default="", help="a Tinker sampler checkpoint (tinker://...); default: the base model")
    p.add_argument("--budgets", default="0,5", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--split", choices=("watch", "challenge", "memory-transfer"), default="watch")
    p.add_argument("--task-list", help="Frozen JSON array of task IDs within the specified split")
    notes = p.add_mutually_exclusive_group()
    notes.add_argument("--cheatsheet", action="store_true", help="use the saved clean no-weight-study notes")
    notes.add_argument("--study-index", action="store_true", help="use the model's compact index of its clean notes")
    notes.add_argument("--practice-memory", choices=("card", "program", "shuffled-card"), help="retrieve two verified practice records")
    notes.add_argument("--sheet-passages", choices=("topical", "shuffled"), help="retrieve two short passages from the original sheet")
    p.add_argument("--memory-bank", choices=("original", "replica"), default="original",
                   help="Study draws used for retrieved practice records")
    p.add_argument("--first-read", choices=("ordinary", "relevant", "unrelated"), default="ordinary")
    p.add_argument("--render-order", choices=("legacy", "server"),
                   help="default: server for a new evaluation, original recorded protocol on resume")
    p.add_argument("--seed", type=int, help="reproducible sampling, paired by task, budget and replicate")
    p.add_argument("--final-effort", type=int, choices=(500, 900), default=render.EFFORT,
                   help="Effort in thousandths on tool-free calls. Tool-enabled calls always use normal effort.")
    p.add_argument("--max-tokens", type=int, default=65_536, help="per call; the window is the real limit, as on the exam")
    p.add_argument("--window", type=int, default=65_536)
    p.add_argument("--concurrency", type=int, help="Optional admission cap. Default submits all ready episodes, with backoff in Tinker.")
    p.add_argument("--compare", default="", help="comma-separated labels to compare (the first is the reference)")
    a = p.parse_args()
    if a.compare:
        compare(a.codebase, a.compare.split(","))
        sys.exit(0)
    if not a.name:
        p.error("--name is required to run an evaluation")
    # The SDK handles asample overload internally. Count the underlying HTTP responses
    # in this CLI process without logging prompts, URLs, or credentials.
    class SampleResponses(logging.Handler):
        def __init__(self):
            super().__init__()
            self.counts = {}

        def emit(self, record):
            args = record.args
            if isinstance(args, tuple) and len(args) == 5 and getattr(args[1], "path", "").endswith("/asample"):
                status = args[3]
                self.counts[status] = self.counts.get(status, 0) + 1
                if status == 429 and self.counts[status] == 1:
                    print("Tinker returned HTTP 429 and the SDK is backing off.", flush=True)

    http_log = logging.getLogger("httpx")
    http_log.propagate = False
    http_log.setLevel(logging.INFO)
    responses = SampleResponses()
    http_log.addHandler(responses)
    started = time.monotonic()
    try:
        asyncio.run(run(a))
    finally:
        print(f"Sampling HTTP responses {responses.counts}, elapsed {time.monotonic()-started:.1f}s", flush=True)
