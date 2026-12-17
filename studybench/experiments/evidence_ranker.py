"""Learn a passage ranker from source-grounded synthetic questions, with no exam labels."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from functools import cache

import numpy as np

from .agreement import seed
from .evidence_index import OUT, ranked
from .evidence_study import TRAIN_SEED, edges, generate, material, study_root
from .opening_query import freeze
from .usage_example_index import tokens

FEATURES = (
    "keyword_rank",
    "keyword_file",
    "path_overlap",
    "graph_from_keyword",
    "graph_from_other_file",
    "study_question",
    "study_file",
    "is_test",
)
RULE = (
    "Advance to exams only if learned E2 beats both controls in each repository "
    "and beats keyword retrieval on the equal-repository mean."
)


@cache
def words(text):
    return frozenset(tokens(text).split())


class Corpus:
    def __init__(self, name, wide=False):
        self.root = study_root(name, wide)
        self.name = name
        with sqlite3.connect(OUT / name / "passages.sqlite") as db:
            self.spans = {
                (p, a): (p, a, b)
                for p, a, b in db.execute("select path,lo,hi from chunks")
            }
        self.graph = defaultdict(Counter)
        for a, b, weight, imported in edges(name, wide):
            if not imported:
                continue
            left = self.at(a["path"], a["start"])
            right = self.at(b["path"], b["start"])
            if left and right:
                self.graph[left][right] += weight
                self.graph[right][left] += weight
        self.lexical = {}

    def at(self, path, line):
        return self.spans.get((path, 1 + 28 * ((line - 1) // 28)))

    def search(self, question):
        if question not in self.lexical:
            self.lexical[question] = ranked(self.name, question, limit=48)
        return self.lexical[question]


def records(corpus):
    root = corpus.root
    pairs = json.loads((root / "study-pairs.json").read_text())
    rows = [
        json.loads(line) for line in (root / "study.jsonl").read_text().splitlines()
    ]
    if sorted(pairs) != sorted(row["pair"] for row in rows):
        raise ValueError("Incomplete study generation")
    result = []
    for row in sorted(rows, key=lambda r: r["pair"]):
        if not row["questions"]:
            continue
        endpoints = []
        for span, quote in zip(pairs[row["pair"]]["spans"], row["quotes"], strict=True):
            source = material(corpus.name, span)
            line = span[1] + source[: source.index(quote)].count("\n")
            endpoints.append((span[0], line))
        if all(corpus.at(*endpoint) for endpoint in endpoints):
            result.append(
                {
                    "pair": row["pair"],
                    "questions": row["questions"],
                    "endpoints": endpoints,
                }
            )
    return result


class Memory:
    def __init__(self, corpus, rows):
        self.entries = []
        frequency = Counter()
        for r in rows:
            endpoints = [corpus.at(*e) for e in r["endpoints"]]
            for q in r["questions"]:
                ws = words(q)
                self.entries.append((r["pair"], ws, endpoints))
                frequency.update(ws)
        self.default = math.log1p(len(self.entries))
        self.idf = {w: math.log1p(len(self.entries) / f) for w, f in frequency.items()}

    def neighbors(self, ws, excluded):
        def length(terms):
            return sum(self.idf.get(w, self.default) for w in sorted(terms))

        size = length(ws)
        hits = []
        for pair, other, spans in self.entries:
            if pair == excluded:
                continue
            common = ws & other
            if common:
                similarity = length(common) / math.sqrt(max(1, size * length(other)))
                hits.append((similarity, spans))
        by_span = Counter()
        for score, spans in sorted(hits, reverse=True)[:10]:
            for span in spans:
                by_span[span] = max(score, by_span[span])
        return by_span


def candidates(corpus, memory, q, excluded=None, extra=()):
    ws = words(q)
    lex = {v: 1 / math.log2(2 + i) for i, v in enumerate(corpus.search(q))}
    filelex = Counter()
    graph, other_file = Counter(), Counter()
    for v, value in lex.items():
        filelex[v[0]] = max(filelex[v[0]], value)
    for i, (sp, value) in enumerate(lex.items()):
        if i >= 16:
            break
        for nbr, w in sorted(
            corpus.graph.get(sp, {}).items(), key=lambda x: (-x[1], x[0])
        )[:8]:
            score = value * min(1.0, math.log2(1 + w) / 3)
            graph[nbr] = max(graph[nbr], score)
            other_file[nbr[0]] = max(other_file[nbr[0]], score)
    recalled = memory.neighbors(ws, excluded)
    file_recall = Counter()
    for span, value in recalled.items():
        file_recall[span[0]] = max(file_recall[span[0]], value)
    pool = sorted(set(lex) | set(graph) | set(recalled) | set(extra))
    features = []
    for sp in pool:
        p = sp[0]
        path = words(p)
        overlap = len(path & ws) / math.sqrt(max(1, len(ws) * len(path)))
        features.append(
            (
                lex.get(sp, 0),
                filelex[p],
                overlap,
                graph[sp],
                other_file[p],
                recalled[sp],
                file_recall[p],
                float("test" in p.lower()),
            )
        )
    return pool, np.asarray(features)


def fit(corpus, rows):
    memory = Memory(corpus, rows)
    diffs = []
    for r in rows:
        targets = [corpus.at(*e) for e in r["endpoints"]]
        files = {s[0] for s in targets}
        for q in r["questions"]:
            spans, feat = candidates(corpus, memory, q, r["pair"], targets)
            negatives = [i for i, s in enumerate(spans) if s[0] not in files]
            # Mine competitive lexical, structural and synthetic-query alternatives equally.
            neg = sorted(
                {
                    i
                    for col in (0, 3, 5)
                    for i in sorted(negatives, key=lambda j: -feat[j, col])[:6]
                }
            )
            for t in targets:
                for j in neg:
                    diffs.append(feat[spans.index(t)] - feat[j])
    if not diffs:
        raise ValueError("No source-grounded preference pairs")
    x = np.array(diffs)
    scale = np.maximum(0.12, np.sqrt(np.mean(x * x, axis=0)))
    x /= scale
    weights = np.zeros(len(FEATURES))
    for _ in range(150):
        error = 1 / (1 + np.exp(np.clip(x @ weights, -40, 40)))
        weights += 0.18 * (x.T @ error / len(x) - 0.07 * weights)
    return weights / scale


def order(corpus, memory, q, weights):
    spans, x = candidates(corpus, memory, q)
    scores = x @ weights
    return [
        spans[i]
        for i in sorted(
            range(len(spans)), key=lambda i: (-scores[i], -x[i, 0], spans[i])
        )
    ]


def check(corpus, training, heldout, weights):
    memory = Memory(corpus, training)
    results = defaultdict(list)
    for r in heldout:
        for q in r["questions"]:
            for label, spans in [
                ("keyword", corpus.search(q)),
                ("learned", order(corpus, memory, q, weights)),
            ]:
                matched = [
                    any(p == pp and a <= line <= b for pp, a, b in spans[:5])
                    for p, line in r["endpoints"]
                ]
                results[label].append([sum(matched) / len(matched), all(matched)])
    return {k: np.mean(v, axis=0).tolist() for k, v in results.items()}


def train(n, wide=False):
    corpus = Corpus(n, wide)
    rows = records(corpus)
    ordered = sorted(rows, key=lambda r: seed(TRAIN_SEED, n, r["pair"], "split"))
    cut = max(1, len(ordered) // 5)
    heldout, training = ordered[:cut], ordered[cut:]
    diagnostic = check(corpus, training, heldout, fit(corpus, training))
    weights = fit(corpus, rows)
    data_hash = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    freeze(
        corpus.root / "ranker.json",
        {
            "features": list(FEATURES),
            "weights": weights.tolist(),
            "practice_pairs": len(rows),
            "practice_hash": data_hash,
            "heldout_pairs": len(heldout),
            "recall_at_five": diagnostic,
            "rule": RULE,
        },
    )
    print(n, len(rows), "pairs, held-out synthetic recall", diagnostic, flush=True)


def apply(n, wide=False):
    from .evidence_ceiling import extract, pack

    root = study_root(n, wide)
    model = json.loads((root / "ranker.json").read_text())
    corpus = Corpus(n, wide)
    rows = records(corpus)
    if (
        hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        != model["practice_hash"]
    ):
        raise ValueError("Changed study set")
    memory = Memory(corpus, rows)
    # Only the visible question enters retrieval.
    queries = {
        k: q["question"]
        for k, q in json.loads((OUT / n / "questions.json").read_text()).items()
    }
    selected = {
        k: pack(n, order(corpus, memory, q, np.array(model["weights"])))
        for k, q in queries.items()
    }
    freeze(
        root / "learned-spans.json",
        {k: [list(s) for s in v] for k, v in selected.items()},
    )
    freeze(
        root / "learned-material.json", {k: extract(n, v) for k, v in selected.items()}
    )


def audit(n, wide=False):
    """Post-evaluation retrieval recall. Never used by train or apply."""
    from ..run import write_json
    from .evidence_ceiling import count

    root = study_root(n, wide)
    corpus = Corpus(n, wide)
    memory = Memory(corpus, records(corpus))
    questions = json.loads((OUT / n / "questions.json").read_text())
    config = json.loads((OUT / n / "config.json").read_text())["questions"]
    spans = json.loads((root / "learned-spans.json").read_text())
    shown = json.loads((root / "learned-material.json").read_text())
    summary = defaultdict(list)
    details = {}
    for k, q in questions.items():
        gold = {
            (e["path"], line)
            for e in q["evidence"]
            for line in range(e["start_line"], e["end_line"] + 1)
        }
        goldfiles = {p for p, _ in gold}
        opts, _ = candidates(corpus, memory, q["question"])
        levels = {
            "keyword_shown": config[k]["spans"]["keyword"],
            "learned_shown": spans[k],
            "keyword_48": corpus.search(q["question"]),
            "learned_candidates": opts,
        }
        details[k] = {}
        for label, passages in levels.items():
            files = {p for p, _, _ in passages}
            covered = {(p, l) for p, a, b in passages for l in range(a, b + 1)} & gold
            result = {
                "line_coverage": len(covered) / len(gold),
                "all_files": int(goldfiles <= files),
                "each_file_some_gold": int({p for p, _ in covered} == goldfiles),
            }
            details[k][label] = result
            summary[label].append(result)
    metrics = {
        label: {k: float(np.mean([v[k] for v in rows])) for k in rows[0]}
        for label, rows in summary.items()
    }
    write_json(
        root / "retrieval-audit.json",
        {
            "metrics": metrics,
            "questions": details,
            "mean_learned_tokens": float(np.mean([count(v) for v in shown.values()])),
        },
    )


def expanded(n):
    from ..run import write_json
    from .evidence_ceiling import run, summarize

    root = study_root(n, True)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".running").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(generate((n,), True))
        train(n, True)
        apply(n, True)
        audit(n, True)
        freeze(
            OUT / n / "scope-material.json",
            json.loads((root / "learned-material.json").read_text()),
        )
        asyncio.run(run("scope", (n,)))
        write_json(root / "comparison.json", summarize(n, ("learned", "scope")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "apply", "audit", "expanded"))
    parser.add_argument("repo")
    args = parser.parse_args()
    {"train": train, "apply": apply, "audit": audit, "expanded": expanded}[args.action](
        args.repo
    )
