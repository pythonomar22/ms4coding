"""Rebuild the two supervised data mixtures from local practice records.

This optional check runs only the local example builder and chat renderer.
It compares the number of responses and input tokens for every shuffled
optimizer step to the original logs. It does not instantiate a model client.
The OpenBot question file was extended after the first training. We reconstruct
its earlier contents using the order and times of generation, before looking
at the optimizer logs. No source files or run directories are changed.
"""
import argparse
import asyncio
import csv
import gc
import gzip
import hashlib
import io
import itertools
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tables import EXAMPLE_MASKS, PAPER, ROOT, SHORT_TRAININGS, TRAININGS

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT))
from studybench.train import render, sft  # noqa: E402

OUTPUT = PAPER / "analysis/training.csv"
KEY = "examples/telecom/api/agent_config.py:1-89#1:0:"
TOOL_ARGS = [
    ("examples/telecom/api/agent_config.py", 1, 89),
    ("merchant-agent/core/merchant_agent/config.py", 1, 150),
    ("examples/demo_common/host.py", 60, 110),
]


# NOTES.md, "OpenBot's recitation adapter", 2026-11-29, local time.
# The run's config was written at 08:03 and its first metric at 08:04.
# No question group was saved between 07:30:34 and 08:48:01.
OPENBOT_START = "2026-11-29T08:02:00"
ARCHIVE_HASHES = {
    "calls": "87b7e66ea234c0cea5b7fa0f6c6d0c895bd5b6dd3d744f6a153a058fb0138ec4",
    "questions": "d1e627c664258ad6be03e9cb692b08d3e7b6cf1b1d21f320fa01e1f80d4728f2",
    "worked": "88a7629d3baa0c793682106766b88b5f93f223bb81ec9aed117c29398eb5b8fb",
}
PREFIX_HASH = "5587bda6cadd9a445b86dd2d656cec855acdeef0c11c18edb3ddd14547b96a80"


def openbot_first_pool():
    """Recover the complete question prefix from one contiguous writer run.

    Each successful writer call appends its questions for one group together.
    A previous version of the writer used many of the same group IDs, so a
    per-ID join would conflate attempts. Require a unique match in file order.
    """
    folder = ROOT / "runs/study/openbot"
    for stem, expected in ARCHIVE_HASHES.items():
        if hashlib.sha256((folder / (stem + ".jsonl")).read_bytes()).hexdigest() != expected:
            raise ValueError(f"OpenBot {stem} archive has changed")
    with (folder / "calls.jsonl").open() as f:
        calls = [r for r in map(json.loads, f) if r["stage"] == "study.exam.write" and not r["problems"]]
    lines = (folder / "questions.jsonl").read_bytes().splitlines(keepends=True)
    questions = list(map(json.loads, lines))
    blocks = [(key, sum(1 for _ in group)) for key, group in itertools.groupby(
        questions, key=lambda q: (q["group"], q.get("round", 1)))]
    expected = [key[0] for key, _ in blocks]
    items = [r["item"] for r in calls]
    offsets = [i for i in range(len(calls)-len(blocks)+1) if items[i:i+len(blocks)] == expected]
    if len(offsets) != 1:
        raise ValueError("Cannot align writer calls to question groups unambiguously")
    offset = offsets[0]
    times = [r["time"] for r in calls[offset:offset+len(blocks)]]
    if sorted(times) != times or not times[0] < OPENBOT_START < times[-1]:
        raise ValueError("Invalid OpenBot timeline")
    cutoff = sum(t < OPENBOT_START for t in times)
    n = sum(count for _, count in blocks[:cutoff])
    if hashlib.sha256(b"".join(lines[:n])).hexdigest() != PREFIX_HASH:
        raise ValueError("The writer timeline implies a different first-stage question pool")
    kept = sum(q.get("round", 1) <= 2 for q in questions[:n])
    print(f"OpenBot writer log matched {len(blocks)} groups after {offset} earlier calls. "
          f"{cutoff} groups and {n} questions predate training, {kept} in rounds 1 and 2.", flush=True)
    return questions[:n]


@dataclass(frozen=True)
class Record:
    kind: str
    tokens: int
    targets: int
    exercise: tuple[str, str] | None

    @property
    def loss_fn_inputs(self):
        # sft.batches only needs the number of weights. Avoid storing token IDs.
        return {"weights": SimpleNamespace(data=range(self.tokens))}


async def replay(repo, stage, name, exercises=None):
    folder = ROOT / "runs/train" / name / repo
    cfg = sft.Config(**json.loads((folder / "config.json").read_text()))
    if cfg.limit or cfg.holdout or cfg.challenge or cfg.epochs != 3:
        raise ValueError(f"Unexpected sampling settings for {name} on {repo}")
    before, removed, corpus = Counter(), Counter(), {}
    example = {}

    def count(e, effort, most):
        kind = e.kind
        if kind == "exam-taught":
            kind = "teacher-prefix" if e.thinking_only else "teacher-search"
        ids, weights = render.sft(e.messages, e.tools, effort, e.thinking_only)
        before[kind] += 1
        if len(ids) > most:
            removed[kind] += 1
            return None
        if len(ids) != len(weights) or set(weights) - {0.0, 1.0}:
            raise ValueError("Unexpected loss mask")
        # Record the original user turn for exercises, including those
        # which supplied only search or recall targets.
        prompt = None
        if e.kind.startswith("exam-"):
            # Two Commerce records share a request but cite different lines.
            match = re.match(r"(.+#[0-9]+):", e.id)
            if not match or e.messages[1]["role"] != "user":
                raise ValueError("Unexpected exercise identifier or opening turn.")
            prompt = match[1], e.messages[1]["content"]
        row = Record(kind, len(ids) - 1, int(sum(weights[1:])), prompt)
        if stage == 1 and repo == "commerce" and e.id.startswith(KEY):
            if kind == "exam-tools":
                calls = [json.loads(c["function"]["arguments"]) for msg in e.messages
                         for c in msg.get("tool_calls", [])]
                if [(c["path"], c["start_line"], c["end_line"]) for c in calls] != TOOL_ARGS:
                    raise ValueError("The telecom example no longer has the same source reads")
            example[kind] = [(int(bit), len(list(group))) for bit, group in itertools.groupby(weights[1:])]
        return row

    # Keep the actual sampler, filters and repetitions, changing only the
    # representation of a tokenized example in memory.
    first_pool = openbot_first_pool() if repo == "openbot" and stage == 1 else None
    read_rows = sft.study_set.rows

    def as_of_training(codebase, file):
        if first_pool is not None and codebase == "openbot" and file == "questions.jsonl":
            return first_pool
        return read_rows(codebase, file)

    with patch.object(sft, "datum", count), patch.object(sft.study_set, "rows", as_of_training):
        train, held, excluded = await sft.material(cfg)
    if held or excluded != sum(removed.values()):
        raise ValueError("Unexpected held-out or overlength count")
    if stage == 1 and repo == "commerce":
        if example != EXAMPLE_MASKS:
            raise ValueError("The programs used to illustrate the mixture changed")
    rng = random.Random(cfg.seed)
    rng.sample(train, min(sft.PROBE, len(train)))
    expected = []
    for epoch in range(1, cfg.epochs+1):
        batches = sft.batches(rng.sample(train, len(train)), cfg.batch, cfg.batch_tokens)
        for batch in batches:
            expected.append((epoch, len(batch), sum(row.tokens for row in batch)))
    with (folder / "metrics.jsonl").open() as f:
        logged = [(s["epoch"], s["examples"], s["tokens"]) for s in map(json.loads, f)]
    if logged != expected:
        exact = sum(a == b for a, b in zip(logged, expected))
        raise ValueError(f"{repo} stage {stage} matched {exact}/{len(logged)} batches. "
                         f"Replayed {len(expected)} steps and {len(train)} examples per epoch.")
    groups = defaultdict(Counter)
    for row in train:
        groups[row.kind].update(examples=1, tokens=row.tokens, targets=row.targets)
        if exercises is not None and row.exercise is not None:
            exercises.add(row.exercise)
    print(f"{repo} stage {stage} matched {len(logged)} batches, {len(train)} examples per epoch, "
          f"{excluded} overlength.", flush=True)
    for kind, total in sorted(before.items()):
        c = groups[kind]
        corpus[kind] = [repo, stage, kind, total, removed[kind], c["examples"], c["tokens"], c["targets"]]
    return list(corpus.values())


def trained_overlap(repo, questions, exercises):
    """Use the final two stages only. The short-search alternative is excluded."""
    from practice_records import compare

    with (ROOT / "runs/study" / repo / "questions.jsonl").open() as stream:
        records = [r for r in map(json.loads, stream) if (r["id"], r["question"]) in exercises]
    if not records or len(records) != len(exercises):
        raise ValueError(f"Matched {len(records)} of {len(exercises)} training records for {repo}.")
    print(f"{repo}: {len(records)} practice records used across the two training stages.", flush=True)
    return list(compare(records, questions))


def main():
    from practice_records import exam_requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the reconstructed CSV instead of comparing it.")
    parser.add_argument("--save-overlap", action="store_true",
                        help="Write the training-request overlap table instead of comparing it.")
    args = parser.parse_args()
    sink = io.StringIO()
    writer = csv.writer(sink, lineterminator="\n")
    writer.writerow(["repo", "stage", "task", "constructed", "overlength", "presentations", "tokens", "targets"])
    exams, overlap = exam_requests(), []
    for repo, first, second in TRAININGS:
        exercises = set()
        for stage, name in ((1, first), ("2-short", SHORT_TRAININGS[repo]), (2, second)):
            prompts = exercises if stage in (1, 2) else None
            writer.writerows(asyncio.run(replay(repo, stage, name, prompts)))
            gc.collect()
        overlap.extend(trained_overlap(repo, exams[repo], exercises))
    if args.output:
        args.output.write_text(sink.getvalue())
    elif OUTPUT.read_text() != sink.getvalue():
        raise ValueError("Stored training mix differs from the reconstructed records.")
    else:
        print("Training mixture and token counts agree.")
    if args.save_overlap:
        from export import write
        write("trained_overlap.csv.gz", overlap, tuple(overlap[0]))
    else:
        with gzip.open(PAPER / "analysis/trained_overlap.csv.gz", "rt") as stream:
            saved = list(csv.DictReader(stream))
        expected = [{k: str(v) for k, v in r.items()} for r in overlap]
        def key(x):
            return x["set"], x["repo"], x["item"]
        if sorted(saved, key=key) != sorted(expected, key=key):
            raise ValueError("Replayed overlap with training requests differs from the saved counts.")
        print("Exam overlap with training requests agrees.")


if __name__ == "__main__":
    main()
