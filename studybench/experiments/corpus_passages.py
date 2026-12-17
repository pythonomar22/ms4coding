"""Build and evaluate a static full-production source notebook."""

import argparse
import asyncio
import io
import math
import subprocess
import tarfile
from collections import Counter, defaultdict
from functools import cache
from pathlib import PurePosixPath

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement, api_cues, oracle_locations, practice_memory, structural_coverage
from ..train import dependence, render
from . import checkpoint_effort as ck
from . import explanation_eval as ev
from . import memory_replica_report as stats
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/corpus-passage-retrieval-v1"
PAIRS = (
    ("retrieved", "base"),
    ("retrieved", "sheet"),
    ("retrieved", "rotated"),
    ("rotated", "base"),
)
SEED = 690148
INTRO = "These passages from the repository were stored during study. Use them where they apply."


def split_windows(lines):
    i = 0
    while i < len(lines):
        j = min(i + 40, len(lines))
        # Binary search shortening by whole source lines. Verify the final serialized text.
        if len(render.TOKENIZER.encode_ordinary("\n".join(lines[i:j]))) > 480:
            lo, hi = i, j
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if (
                    len(render.TOKENIZER.encode_ordinary("\n".join(lines[i:mid])))
                    <= 480
                ):
                    lo = mid
                else:
                    hi = mid
            j = lo
        if i == j:
            i += 1
            continue
        text = "\n".join(lines[i:j])
        if text.strip():
            yield i + 1, j, text
        if j == len(lines):
            break
        i = j - min(8, (j - i) // 2)


@cache
def bank(n):
    repo = CORPORA[n]
    commit = CODEBASES[n].commit
    archive = subprocess.run(
        [
            "git",
            "-C",
            str(repo.repo),
            "archive",
            "--format=tar",
            commit,
            "--",
            *repo.roots,
        ],
        capture_output=True,
        check=True,
    )
    allowed = graph.PY if repo.lang == "python" else graph.TS
    entries, files, indexed_lines = {}, {}, 0
    source_tokens = 0
    with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tar:
        for member in tar:
            p = PurePosixPath(member.name)
            if (
                not member.isfile()
                or p.suffix not in allowed
                or p.name.endswith(".d.ts")
                or graph.is_test_path(str(p))
                or graph.SKIP_DIRS.intersection(p.parts)
                or p.parts[0] in CODEBASES[n].hidden
            ):
                continue
            text = tar.extractfile(member).read().decode("utf-8", errors="strict")
            files[str(p)] = dependence.digest(text)
            source_tokens += len(render.TOKENIZER.encode_ordinary(text))
            lines = text.splitlines()
            seen = set()
            for a, b, content in split_windows(lines):
                key = f"{p}:{a}-{b}"
                header = f"{p}, lines {a}–{b}"
                entries[key] = {
                    "path": str(p),
                    "a": a,
                    "b": b,
                    "content": content,
                    "text": header + "\n" + content,
                }
                seen.update(range(a, b + 1))
            indexed_lines += len(seen)
    stored = sum(
        len(render.TOKENIZER.encode_ordinary(v["text"])) for v in entries.values()
    )
    manifest = {
        "commit": commit,
        "files": len(files),
        "passages": len(entries),
        "unique_displayable_lines": indexed_lines,
        "source_tokens": source_tokens,
        "stored_tokens": stored,
        "file_sha256": files,
        "method": "Production source; <=40 lines/480 source tokens; overlap <=8 lines",
    }
    freeze(OUT / n / "bank.json", manifest)
    return entries


@cache
def postings(n):
    return lexical_index(bank(n))


def lexical_index(entries):
    counts = {
        k: Counter(practice_memory.terms(v["path"] + " " + v["content"]))
        for k, v in entries.items()
    }
    if not any(counts.values()):
        return {}
    avg = sum(c.total() for c in counts.values()) / len(counts)
    inverted = defaultdict(list)
    df = Counter(w for terms in counts.values() for w in terms)
    for k, terms in counts.items():
        norm = 1.2 * (0.25 + 0.75 * terms.total() / avg)
        for term, count in terms.items():
            idf = math.log1p((len(counts) - df[term] + 0.5) / (df[term] + 0.5))
            inverted[term].append((k, idf * 2.2 * count / (count + norm)))
    return inverted


def select(n, question):
    return top_passages(bank(n), postings(n), question)


def ranked_passages(ix, question):
    scores = Counter()
    for term in sorted(set(practice_memory.terms(question))):
        for k, v in ix.get(term, ()):
            scores[k] += v
    return sorted(scores, key=lambda k: (-scores[k], k))


def top_passages(entries, ix, question):
    chosen = []
    for k in ranked_passages(ix, question):
        v = entries[k]
        if any(
            entries[j]["path"] == v["path"]
            and entries[j]["a"] <= v["b"]
            and v["a"] <= entries[j]["b"]
            for j in chosen
        ):
            continue
        chosen.append(k)
        if len(chosen) == 2:
            break
    return chosen


@cache
def design(n, pop):
    folder = OUT / (n + "-" + pop)
    _, (qs, controls, prior) = ck.design(n, pop, "controls")
    return material(n, pop, folder, qs, controls, prior)


def material(n, pop, folder, qs, controls, prior):
    entries = bank(n)
    ids = {k: select(n, v["question"]) for k, v in qs.items()}
    texts = {
        k: INTRO + "\n\n" + "\n\n".join(entries[j]["text"] for j in picks)
        if picks
        else None
        for k, picks in ids.items()
    }
    rotated = api_cues.rotation(
        n + "-" + pop, {k: v["definition"] for k, v in qs.items()}
    )
    mappings = {"retrieved": {k: k for k in qs}, "rotated": rotated}
    sheets = {
        **controls,
        **{a: {k: texts[q] for k, q in order.items()} for a, order in mappings.items()},
    }
    cfg = {
        **prior,
        "seed": SEED,
        "final_effort": 900,
        "passages": ids,
        "rotated": rotated,
        "context_sha256": {
            k: dependence.digest(t) if t else None for k, t in texts.items()
        },
        "method": "question-only full production BM25",
    }
    freeze(folder / "config.json", cfg)
    overlap = {}
    for arm, order in mappings.items():
        observed = {}
        for k, q in order.items():
            lines = defaultdict(set)
            for j in ids[q]:
                v = entries[j]
                lines[v["path"]].update(range(v["a"], v["b"] + 1))
            observed[k] = structural_coverage.coverage(
                lines, structural_coverage.evidence(qs[k])
            )
        counts = Counter(v["definition"] for v in qs.values())
        w = np.array(
            [
                1 / counts[qs[k]["definition"]] if pop == "primary" else 1
                for k in observed
            ]
        )
        overlap[arm] = dict(
            zip(
                structural_coverage.METRICS,
                np.average(list(observed.values()), axis=0, weights=w).tolist(),
                strict=True,
            )
        )
    freeze(folder / "overlap.json", overlap)
    return folder, (qs, sheets, cfg)


def report():
    data = {}
    for n in agreement.REPOS:
        for pop in ck.COHORTS:
            folder, ex = design(n, pop)
            arrays, groups, inventory = ev.data_for_report(n, folder=folder, design=ex)
            pt, bs = oracle_locations.distribute(arrays, groups, n, pop)
            report = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
            write_json(
                folder / "result.json",
                {
                    **report,
                    "inventory": inventory,
                    "questions": len(groups),
                    "families": len(set(groups)),
                },
            )
            data[n, pop] = pt, bs
    pooled = {}
    for pop in ck.COHORTS:
        samples = [data[n, pop] for n in agreement.REPOS]
        pt = {a: np.mean([r[0][a] for r in samples], axis=0) for a in samples[0][0]}
        bs = {
            m: {a: np.mean([r[1][m][a] for r in samples], axis=0) for a in pt}
            for m in ("task", "definition")
        }
        pooled[pop] = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    c = pooled["primary"]["contrasts"]
    by = [
        ev.drop_unused(stats.interval_report(*data[n, "primary"], PAIRS))["conditions"]
        for n in agreement.REPOS
    ]
    checks = {
        "primary_three": c["retrieved minus base"]["E2"]["delta"] >= 3,
        "both_lower": all(
            c["retrieved minus " + b]["E2"]["definition_95"][0] > 0
            for b in ("base", "rotated")
        ),
        "both_repositories": all(
            x["retrieved"]["E2"] > max(x["base"]["E2"], x["sheet"]["E2"]) for x in by
        ),
        "retain_k5": all(
            x["retrieved"]["k5_passed"] >= x["base"]["k5_passed"] - 0.05 for x in by
        ),
        "practical": pooled["secondary"]["contrasts"]["retrieved minus base"]["E2"][
            "delta"
        ]
        >= 0,
    }
    write_json(
        OUT / "analysis/decision.json",
        {"results": pooled, "checks": checks, "advance": all(checks.values())},
    )
    print("Full-source notebook", c["retrieved minus base"]["E2"], checks, flush=True)


async def main(only):
    jobs = [(n, design(n, p)) for n in agreement.REPOS for p in ck.COHORTS]
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                ev.run(n, s, folder=folder, design=ex, observe=oracle_locations.observe)
                for n, (folder, ex) in jobs
            ]
        )
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
