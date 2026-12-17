"""Retrieve only the lines visible in the original fifty-call study transcript."""

import argparse
import asyncio
import itertools
import re
from collections import defaultdict
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement, dspy_workflows, oracle_locations, structural_coverage
from ..train import dependence, evidence, render
from . import corpus_passages as corpus
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/equal-exposure-retrieval-v1"
REPOS = (*agreement.REPOS, "dspy")
PAIRS = (
    ("observed", "base"),
    ("observed", "sheet"),
    ("observed", "observed_rotated"),
    ("observed", "retrieved"),
)
TRUNC = re.compile(r"\.\.\. \[truncated \d+ characters; narrow the request\]")
HIT = re.compile(r"^([^:\n]+):(\d+):(.*)$")


def observed_lines(messages):
    visible = defaultdict(dict)
    for m in messages:
        if m["role"] != "tool":
            continue
        lines = m["content"].split("\n")
        if lines and TRUNC.fullmatch(lines[-1]):
            lines = lines[:-2]
        if not lines:
            continue
        head, *body = lines
        read_header = evidence.READ.fullmatch(head)
        found = []
        if read_header:
            expected = int(read_header[2])
            end = int(read_header[3])
            for line in body:
                match = evidence.NUMBERED.match(line)
                if not match or int(match[1]) != expected or expected > end:
                    break
                found.append((read_header[1], expected, line[match.end() :]))
                expected += 1
        elif re.fullmatch(r"\d+ matching lines", head):
            for line in body:
                if match := HIT.fullmatch(line):
                    found.append((match[1], int(match[2]), match[3]))
        for path, num, text in found:
            record = visible[path.removeprefix("./")]
            if num in record:
                prior = record[num]
                if prior.startswith(text):
                    continue
                if not text.startswith(prior):
                    raise ValueError(f"Inconsistent observed source at {path}:{num}")
            record[num] = text
    return visible


@cache
def source(n):
    record = read(ROOT / "runs/direct-k5/cheatsheets" / (n + ".json"))
    if (
        record["commit"] != CODEBASES[n].commit
        or record["tool_calls"] != 50
        or record["messages"][-1]["role"] != "assistant"
    ):
        raise ValueError("Unexpected study transcript")
    shown = observed_lines(record["messages"][:-1])
    if any(p.split("/", 1)[0] in CODEBASES[n].hidden for p in shown):
        raise ValueError("Observed transcript includes a hidden path")
    entries = {}
    for p, lines in sorted(shown.items()):
        for _, group in itertools.groupby(
            enumerate(sorted(lines)), lambda x: x[1] - x[0]
        ):
            nums = [num for _, num in group]
            start = nums[0]
            for a, b, text in corpus.split_windows([lines[num] for num in nums]):
                lo, hi = start + a - 1, start + b - 1
                key = f"{p}:{lo}-{hi}"
                entries[key] = {
                    "path": p,
                    "a": lo,
                    "b": hi,
                    "content": text,
                    "text": f"{p}, lines {lo}–{hi}\n" + text,
                }
    tok = render.TOKENIZER.encode_ordinary
    summary = {
        "commit": record["commit"],
        "original_tool_calls": 50,
        "original_study_input": record["input_tokens"],
        "original_study_output": record["output_tokens"],
        "numbered_files": len(shown),
        "numbered_lines": sum(map(len, shown.values())),
        "unique_visible_tokens": sum(
            len(tok("\n".join(lines[i] for i in sorted(lines))))
            for lines in shown.values()
        ),
        "passages": len(entries),
        "stored_tokens": sum(len(tok(v["text"])) for v in entries.values()),
        "text_sha256": {k: dependence.digest(v["text"]) for k, v in entries.items()},
    }
    freeze(OUT / n / "study.json", summary)
    return entries, corpus.lexical_index(entries)


def prior(n, p):
    return (
        (dspy_workflows.OUT, dspy_workflows.design())
        if n == "dspy"
        else corpus.design(n, p)
    )


@cache
def design(n, p):
    ref, (q, _, cfg) = prior(n, p)
    entries, index = source(n)
    ids = {k: corpus.top_passages(entries, index, v["question"]) for k, v in q.items()}
    texts = {
        k: corpus.INTRO + "\n\n" + "\n\n".join(entries[j]["text"] for j in js)
        if js
        else None
        for k, js in ids.items()
    }
    rotate = cfg["rotated"]
    books = {"observed": texts, "observed_rotated": {k: texts[rotate[k]] for k in q}}
    folder = OUT / (n + "-" + p)
    frozen = {
        **cfg,
        "method": "BM25 on exactly the source lines visible during the original 50 study calls",
        "reference": str(ref.relative_to(ROOT)),
        "passages": ids,
        "context_sha256": {
            k: dependence.digest(t) if t else None for k, t in texts.items()
        },
    }
    freeze(folder / "config.json", frozen)
    measures = {}
    for a, which in (("observed", {k: k for k in q}), ("observed_rotated", rotate)):
        table = {}
        for k, j in which.items():
            visible = defaultdict(set)
            for key in ids[j]:
                x = entries[key]
                visible[x["path"]].update(range(x["a"], x["b"] + 1))
            table[k] = structural_coverage.coverage(
                visible, structural_coverage.evidence(q[k])
            )
        freq = {
            v["definition"]: sum(r["definition"] == v["definition"] for r in q.values())
            for v in q.values()
        }
        weights = [
            1 / freq[q[k]["definition"]] if p in ("primary", "documented") else 1
            for k in table
        ]
        measures[a] = dict(
            zip(
                structural_coverage.METRICS,
                np.average(list(table.values()), weights=weights, axis=0).tolist(),
                strict=True,
            )
        )
    freeze(folder / "overlap.json", measures)
    return folder, (q, books, frozen)


def summary(pt, bs):
    return ev.drop_unused(stats.interval_report(pt, bs, PAIRS))


def report(n, p):
    folder, ex = design(n, p)
    reference, old = prior(n, p)
    x, families, inv = ev.data_for_report(n, folder=folder, design=ex)
    baseline, others, _ = ev.data_for_report(n, folder=reference, design=old)
    if (
        families != others
        or ex[2]["seed"] != old[2]["seed"]
        or ex[2]["tasks"] != old[2]["tasks"]
    ):
        raise ValueError("Study and comparator populations differ")
    pt, bs = oracle_locations.distribute(
        {**baseline, **x}, families, n, "primary" if p == "documented" else p
    )
    write_json(folder / "result.json", {**summary(pt, bs), "episodes": inv})
    return pt, bs


async def main(only):
    groups = [(n, p) for n in agreement.REPOS for p in ("primary", "secondary")] + [
        ("dspy", "documented")
    ]
    jobs = [(n, design(n, p)) for n, p in groups]
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                ev.run(n, s, folder=d, design=ex, observe=oracle_locations.observe)
                for n, (d, ex) in jobs
            ]
        )
    pts = {k: report(*k) for k in groups}
    results = {}
    for p in ("primary", "secondary", "documented"):
        values = [v for k, v in pts.items() if k[1] == p]
        pt = {a: np.mean([v[0][a] for v in values], axis=0) for a in values[0][0]}
        bs = {
            m: {a: np.mean([v[1][m][a] for v in values], axis=0) for a in pt}
            for m in ("task", "definition")
        }
        results[p] = summary(pt, bs)
    checks = {
        p: all(
            r["contrasts"]["observed minus " + b]["E2"]["delta"] > 0
            for b in ("base", "sheet")
        )
        and r["contrasts"]["observed minus observed_rotated"]["E2"]["definition_95"][0]
        > 0
        for p, r in results.items()
    }
    write_json(
        OUT / "analysis/decision.json",
        {
            "results": results,
            "qualifies_by_population": checks,
            "all_populations": all(checks.values()),
        },
    )
    print(
        "Equal-exposure source retrieval",
        {p: r["contrasts"]["observed minus base"]["E2"] for p, r in results.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
