"""Replay deterministic first-query retrieval and extract anonymous preparation counts.

Reads the original checkouts, saved study text, questions, and accounting logs.
No model calls, search over labels, training, or program execution are involved.
"""
import csv
import json
import math
from pathlib import Path
import sys

from export import write, CONTROL, PAPER, ROOT
from tables import TRAININGS

sys.path.insert(0, str(ROOT))
from studybench.experiments.publication import retrieval
from studybench.experiments.publication.fallback import source_indexes

REPOS = ("commerce", "openbot")


def replay():
    reference = json.loads((CONTROL / "retrieval.json").read_text())
    with (CONTROL / "measurements.csv").open() as f:
        keys = sorted({(r["repo"], r["topic"], r["question"]) for r in csv.DictReader(f)})
    assert len(keys) == 100
    for repo in REPOS:
        qs = list(map(json.loads, (ROOT / f"devsets/confirm/{repo}.jsonl").read_text().splitlines()))
        chunks, keys_by_window, _ = retrieval.material(repo)
        notes = [k for k in keys_by_window if k["id"].startswith("note:")]
        practice = [k for k in keys_by_window if not k["id"].startswith("note:")]
        rounds = {r["id"]: r.get("round", 1) for r in map(
            json.loads, (ROOT / f"runs/study/{repo}/questions.jsonl").read_text().splitlines())}
        assert {k["id"] for k in practice} == set(rounds)
        assert len(notes) == reference[repo]["facts"] and len(qs) == reference[repo]["n"] == 50
        full = retrieval.Notebook(chunks, keys_by_window)

        def measure(label, results, seed=None):
            # A full match with the previously saved summaries is required.
            saved = reference[repo][label]
            if seed is not None:
                saved = saved[seed]
            for page, value in retrieval.summarize(results).items():
                if not math.isclose(saved[page], value, abs_tol=1e-9):
                    raise ValueError(f"Replay differs from recorded result for {repo}/{label}/{seed}/{page}")
            for q in qs:
                item = keys.index((repo, q["topic"], q["id"]))
                counts = results[q["id"]]
                yield dict(repo=repo, item=item, index=label, seed="" if seed is None else seed,
                           spans=len(q["evidence"]), page1=sum(counts[1]), page5=sum(counts[5]))

        def index(label, book, seed=None):
            yield from measure(label, retrieval.scored(book, qs), seed)

        raw = retrieval.Notebook(chunks, [])
        raw_ranks = {q["question"]: raw.rank(q["question"]) for q in qs}
        yield from measure("raw", retrieval.scored(raw, qs, raw_ranks.get))
        # Also retain the archived control that restricts raw search to files with notes.
        files = {x["path"] for x in map(json.loads,
                    (ROOT / f"runs/study/{repo}/notes.jsonl").read_bytes().splitlines())}
        assert len(files) == reference[repo]["files_with_notes"]
        yield from index("raw_in_noted_files", retrieval.Notebook([c for c in chunks if c["path"] in files], []))
        yield from index("production", source_indexes(repo, chunks)[1])
        yield from index("notes", retrieval.Notebook(chunks, notes))
        yield from index("questions", retrieval.Notebook(chunks, practice))
        first_two = [k for k in keys_by_window if rounds.get(k["id"], 0) <= 2]
        yield from index("through_round_2", retrieval.Notebook(chunks, first_two))
        yield from index("full", full)
        for seed in range(3):
            yield from index("rotated", retrieval.Notebook(chunks, retrieval.rotate(full, seed)), seed)
            permuted = retrieval.shuffled(keys_by_window, seed)
            yield from index("shuffled", retrieval.Notebook(chunks, permuted), seed)
        # Stress test for a file that lacks any descriptions. Each span is scored
        # just once, under the fold that removed its own file's study terms.
        def mixed(book, rank):
            # Three expanded windows, then one source-only window. Skip duplicates.
            return retrieval.scored(book, qs, lambda q: retrieval.blend(rank(q), raw_ranks[q]))

        yield from measure("full_blend", mixed(full, full.rank))
        without, blended = [], []
        for fold in range(4):
            book = retrieval.Notebook(chunks, retrieval.without_fold(keys_by_window, fold))
            ranks = {q["question"]: book.rank(q["question"]) for q in qs}
            without.append(retrieval.scored(book, qs, ranks.get))
            blended.append(mixed(book, ranks.get))
        yield from measure("file_masked", retrieval.holdout(qs, without))
        yield from measure("file_masked_blend", retrieval.holdout(qs, blended))
        print(f"Replayed and verified saved retrieval summaries for {repo}.", flush=True)


def ledger():
    """Apply the same partial accounting to every repository and check the two archived totals."""
    raw = json.loads((CONTROL / "study-usage.json").read_text())
    ledger = {}
    runs = ROOT / "runs"
    for repo, first, second in TRAININGS:
        study = runs / "study" / repo
        guide = json.loads((runs / "test-base-e90/cheatsheets" / (repo + ".json")).read_bytes())
        counts = dict(input=0, output=0, training=0, guide_input=guide["input_tokens"],
                      guide_output=guide["output_tokens"])
        with (study / "calls.jsonl").open() as stream:
            for rec in map(json.loads, stream):
                if rec["stage"] in ("study.notes", "study.exam.write"):
                    counts["input"] += rec["prompt_tokens"]
                    counts["output"] += rec["completion_tokens"]
        for label in ("base", "long"):
            with (study / f"taught-{label}.jsonl").open() as stream:
                for rec in map(json.loads, stream):
                    for who in ("student", "teacher"):
                        if who in rec:
                            episode = rec[who]
                            counts["input"] += round(6 * (episode["cost"] - episode["output_tokens"]))
                            counts["output"] += episode["output_tokens"]
        for stage in (first, second):
            with (runs / "train" / stage / repo / "metrics.jsonl").open() as stream:
                counts["training"] += sum(json.loads(line)["tokens"] for line in stream)
        if repo in REPOS:
            parts = raw[repo]["components"]
            for name, field in (("input", "input"), ("output", "output"), ("training", "tokens")):
                if counts[name] != sum(p.get(field, 0) for p in parts.values()):
                    raise ValueError(f"Inconsistent {name} for {repo}")
        ledger[repo] = counts
    (PAPER / "analysis/preparation.json").write_text(json.dumps(ledger, indent=2) + "\n")


if __name__ == "__main__":
    ledger()
    data = list(replay())
    write("retrieval.csv.gz", data, tuple(data[0]))
