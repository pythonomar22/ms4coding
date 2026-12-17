"""Static source coverage of cross-file study packets on the four pinned repository exams."""

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
import subprocess
from collections import defaultdict
from functools import cache

import numpy as np

from ..config import CODEBASE_DIR, CODEBASES, ROOT
from ..practice import catalog, graph
from ..run import write_json
from . import corpus_passages, usage_example_index
from .verified_notebook_exam import questions

OUT = ROOT / "runs/graph-exam-overlap"
SWEEP = {
    "dspy": (133, 31),
    "openbot": (212, 31),
    "commerce": (200, 41),
    "openclaw": (200, 41),
}


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def xfiles(g):
    """Original xfile packing and size-sum probabilities, applied to this project's pinned graph."""
    nodes = g["nodes"]
    groups = defaultdict(list)
    for key, d in nodes.items():
        if d["kind"] != "file" and not d["test"]:
            groups[d["path"]].append(key)
    ties = defaultdict(lambda: defaultdict(float))
    for kind in ("refs", "inherits"):
        for a, b, weight in g["edges"].get(kind, ()):
            if nodes[a]["path"] != nodes[b]["path"]:
                ties[a][b] += weight
                ties[b][a] += weight
    length = {k: v["end"] - v["start"] + 1 for k, v in nodes.items()}
    packs = []
    for keys in groups.values():
        keys = sorted(keys, key=lambda k: nodes[k]["start"])
        outer = {
            p
            for k in keys
            for i, ch in enumerate(k)
            if ch == "." and (p := k[:i]) in nodes
        }
        keys = [k for k in keys if k not in outer]
        chunk, size = [], 0
        for k in [*keys, None]:
            if chunk and (k is None or size + length[k] > 300):
                scores = defaultdict(float)
                for a in chunk:
                    for b, w in ties[a].items():
                        if nodes[b]["kind"] != "file" and not nodes[b]["test"]:
                            scores[b] += w
                for b in sorted(scores, key=lambda b: -scores[b]):
                    if size + length[b] <= 400:
                        chunk.append(b)
                        size += length[b]
                packs.append(chunk)
                chunk, size = [], 0
            if k is not None:
                chunk.append(k)
                size += length[k]
    mass = np.array([sum(np.log1p(length[k]) + 1e-3 for k in pack) for pack in packs])
    return packs, 0.7 * mass / mass.sum() + 0.3 / len(packs)


def draw(p, count, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            rng.choice(len(p), min(len(p), count - i), p=p, replace=False)
            for i in range(0, count, len(p))
        ]
    ).tolist()


def source_span(d):
    return d["path"], d["start"], d["end"]


def catalog_site(d):
    return d["path"], d["line"], d["line"]


def intersections(spans, packets):
    """One bit per annotated line, within its own span; retain the partial coverage of each packet."""
    by_path = defaultdict(list)
    for j, (path, lo, hi) in enumerate(spans):
        by_path[path].append((j, lo, hi))
    hits = []
    for packet in packets:
        local = {}
        for path, a, b in packet:
            for j, lo, hi in by_path.get(path, ()):
                start, end = max(a, lo), min(b, hi)
                if start <= end:
                    mask = ((1 << (end - start + 1)) - 1) << (start - lo)
                    local[j] = local.get(j, 0) | mask
        hits.append(local)
    return hits


def summary(qids, lengths, hit, packets, scopes, ranking=None, claims=None):
    counts = defaultdict(int)
    per_question = {}
    for k, js in qids.items():
        if not js:
            continue
        selected = ranking[k] if ranking is not None else range(len(hit))
        best_half = best_touch = 0
        best_weight = 0
        union = {}
        rubric = claims[k] if claims else []
        files = {scopes[j] for j in js}
        any_file = False
        for i in selected:
            any_file |= bool(files & packets[i])
            local = hit[i]
            if not any(j in local for j in js):
                continue
            half = touch = 0
            for j in js:
                if j in local:
                    bits = local[j]
                    union[j] = union.get(j, 0) | bits
                    half += 2 * bits.bit_count() >= lengths[j]
                    touch += 1
            best_half = max(best_half, half)
            best_touch = max(best_touch, touch)
            if rubric and half:
                half_spans = {
                    j for j in js if 2 * local.get(j, 0).bit_count() >= lengths[j]
                }
                best_weight = max(
                    best_weight, sum(w for cites, w in rubric if cites <= half_spans)
                )
        per_question[k] = {
            "spans": len(js),
            "any_file": int(any_file),
            "any_line": int(any(union.get(j) for j in js)),
            "one_touches_all": int(best_touch == len(js)),
            "one_half_each": int(best_half == len(js)),
            "one_half_of_spans": int(2 * best_half >= len(js)),
            "union_touches_all": int(all(union.get(j) for j in js)),
            "union_half_each": int(
                all(2 * union.get(j, 0).bit_count() >= lengths[j] for j in js)
            ),
            "best_fraction_spans_touched": best_touch / len(js),
            "union_fraction_spans_touched": sum(bool(union.get(j)) for j in js)
            / len(js),
        }
        if rubric:
            sufficient = {
                j for j in js if 2 * union.get(j, 0).bit_count() >= lengths[j]
            }
            per_question[k]["one_supported_rubric_weight"] = best_weight
            per_question[k]["union_supported_rubric_weight"] = sum(
                w for cites, w in rubric if cites <= sufficient
            )
        for key, v in per_question[k].items():
            counts[key] += v
    return dict(counts), per_question


def reference(n, qs):
    spans, all_js, prod_js = [], {}, {}
    base = CODEBASE_DIR / n
    if (
        subprocess.check_output(
            ["git", "-C", str(base), "rev-parse", "HEAD"], text=True
        ).strip()
        != CODEBASES[n].commit
    ):
        raise ValueError("Checkout does not match pinned exam")
    for k, q in qs.items():
        all_js[k], prod_js[k] = [], []
        for e in q["evidence"]:
            p, lo, hi = e["path"], e["start_line"], e["end_line"]
            if lo < 1 or hi < lo:
                raise ValueError("Invalid evidence coordinates")
            actual = (base / p).read_text().splitlines()[lo - 1 : hi]
            expected = [
                re.sub(r"^\s*\d+: ?", "", line) for line in e["excerpt"].splitlines()
            ]
            if [s.rstrip() for s in actual] != [s.rstrip() for s in expected]:
                raise ValueError(f"Excerpt differs from source: {p}:{lo}-{hi}")
            j = len(spans)
            spans.append((p, lo, hi))
            all_js[k].append(j)
            if not graph.is_test_path(p):
                prod_js[k].append(j)
    return spans, {"all": all_js, "production": prod_js}


def test_packets(n, g, packs, pack_spans, qs):
    """Anchor up to three complementary xfile packets to calls visible in a named upstream test."""
    defs = g["nodes"]
    refs = defaultdict(lambda: defaultdict(set))
    for a, b, _ in g["edges"].get("refs", ()):
        src, dst = defs[a], defs[b]
        if (
            src["test"]
            and not dst["test"]
            and dst["kind"] in ("function", "method", "class")
        ):
            refs[src["path"]][dst["name"]].add(b)
    owners = defaultdict(list)
    for i, pack in enumerate(packs):
        for d in pack:
            owners[d].append(i)
    bank = []
    keys = {}
    histogram = defaultdict(int)
    # Test declarations and comments do not count as calls. Targets with multiple
    # definitions linked from this test file are ambiguous and contribute no seed.
    call = re.compile(r"\b([a-zA-Z_$][a-zA-Z0-9_$]*)\s*\(")
    db_path = usage_example_index.OUT / "index" / n / "examples.sqlite"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        if db.execute("select commit_hash,version from meta").fetchone() != (
            CODEBASES[n].commit,
            usage_example_index.VERSION,
        ):
            raise ValueError("Mismatched test index")
        for rowid, path, lo, body in db.execute(
            "select id,path,line,body from examples order by id"
        ):
            if path not in defs or not defs[path]["test"]:
                continue
            lines = body.splitlines()
            names = {
                name
                for line in lines[1:]
                if not line.lstrip().startswith(("#", "//", "*"))
                for name in call.findall(line)
            }
            targets = {
                next(iter(ids))
                for name in names
                if len(ids := refs[path].get(name, ())) == 1
            }
            remaining = set(targets)
            material = [(path, lo, lo + len(lines) - 1)]
            picked = 0
            while remaining and picked < 3:
                choices = {i for d in remaining for i in owners[d]}
                if not choices:
                    break
                i = max(
                    choices,
                    key=lambda j: (
                        len(remaining.intersection(packs[j])),
                        -len(packs[j]),
                        -j,
                    ),
                )
                remaining.difference_update(packs[i])
                material.extend(pack_spans[i])
                picked += 1
            histogram[picked] += 1
            if picked:
                keys[rowid] = len(bank)
                bank.append(material)
        # Use the exact case-name/path/body BM25 score used by the running exam.
        # Fetch until three graph-linked tests pass the fixed eligibility rule.
        rankings = {}
        for k, q in qs.items():
            words = sorted(set(usage_example_index.tokens(q["question"]).split()))
            loc = []
            if words:
                for (rowid,) in db.execute(
                    "select e.id from terms join examples e on terms.rowid=e.id where terms match ? order by bm25(terms,5,2,1),e.path,e.line",
                    (" OR ".join('"' + w + '"' for w in words),),
                ):
                    if rowid in keys:
                        loc.append(keys[rowid])
                        if len(loc) == 3:
                            break
            rankings[k] = loc
    return bank, rankings, dict(histogram)


def min_packets(spans, packets, groups):
    """Exact set cover over annotated spans: each assigned span needs a half-covering packet."""
    hit = intersections(spans, packets)
    out = {}
    for name, ids in groups.items():
        counts = defaultdict(int)
        for js in ids.values():
            full = (1 << len(js)) - 1
            options = set()
            for row in hit:
                mask = 0
                for b, j in enumerate(js):
                    if (
                        j in row
                        and 2 * row[j].bit_count() >= spans[j][2] - spans[j][1] + 1
                    ):
                        mask |= 1 << b
                if mask:
                    options.add(mask)
            costs = {0: 0}
            for option in options:
                for prior, c in list(costs.items()):
                    now = prior | option
                    costs[now] = min(costs.get(now, 100), c + 1)
            counts[str(costs[full]) if full in costs else "uncovered"] += 1
        out[name] = dict(counts)
    return out


def run(n):
    qs = questions(n)
    spans, targets = reference(n, qs)
    lengths = [hi - lo + 1 for p, lo, hi in spans]
    paths = [p for p, lo, hi in spans]
    claims = {}
    for k, q in qs.items():
        index_by_span = dict(
            zip([e["span_id"] for e in q["evidence"]], targets["all"][k], strict=True)
        )
        if (
            len(index_by_span) != len(q["evidence"])
            or abs(sum(r["weight"] for r in q["rubric"]) - 100) > 1e-6
        ):
            raise ValueError("Unexpected exam rubric")
        claims[k] = [
            ({index_by_span[s] for s in r["span_ids"]}, r["weight"])
            for r in q["rubric"]
        ]
        if not all(c for c, w in claims[k]):
            raise ValueError("Uncited rubric claim")
    root = ROOT / "runs/practice" / n
    g = graph.load(n)
    packs, prob = xfiles(g)
    defs = g["nodes"]
    sweep, seed = SWEEP[n]
    order = draw(prob, sweep, seed)
    pack_spans = [[source_span(defs[k]) for k in pack] for pack in packs]
    results, question_rows = {}, {}

    def store(label, material, ranking=None):
        hits = intersections(spans, material)
        ps = [{p for p, _, _ in pack} for pack in material]
        results[label] = {"packets": len(material)}
        question_rows[label] = {}
        for view, ids in targets.items():
            agg, detail = summary(
                ids,
                lengths,
                hits,
                ps,
                paths,
                ranking,
                claims if view == "all" else None,
            )
            results[label][view] = agg
            question_rows[label][view] = detail

    index = corpus_passages.lexical_index(
        {
            i: {
                "path": " ".join(dict.fromkeys(defs[k]["path"] for k in pack)),
                "content": " ".join(defs[k]["qual"] for k in pack),
            }
            for i, pack in enumerate(packs)
        }
    )
    ranks = {
        k: corpus_passages.ranked_passages(index, q["question"]) for k, q in qs.items()
    }
    # The original sweep can wrap around small populations; count the distinct source packets.
    for tag, selected in (
        ("xfile15", order[:15]),
        ("xfile50", order[:50]),
        ("xfile_sweep", order),
        ("xfile_all", range(len(packs))),
    ):
        selected = list(dict.fromkeys(selected))
        store(tag, [pack_spans[i] for i in selected])
        if tag in ("xfile_all", "xfile_sweep"):
            local = {i: j for j, i in enumerate(selected)}
            rank = {k: [local[i] for i in js if i in local] for k, js in ranks.items()}
            for count in (1, 3):
                store(
                    tag + "_bm25_" + str(count),
                    [pack_spans[i] for i in selected],
                    {k: v[:count] for k, v in rank.items()},
                )
    sweep_packs = [pack_spans[i] for i in dict.fromkeys(order)]

    @cache
    def source_lines(p):
        return (CODEBASE_DIR / n / p).read_text(errors="replace").splitlines()

    # The writer would see the contents as well as the names. Make an additional
    # question-only retrieval measurement indexing that same material in full.
    source_index = corpus_passages.lexical_index(
        {
            i: {
                "path": " ".join(dict.fromkeys(p for p, _, _ in pack)),
                "content": "\n".join(
                    line for p, a, b in pack for line in source_lines(p)[a - 1 : b]
                ),
            }
            for i, pack in enumerate(sweep_packs)
        }
    )
    source_ranks = {
        k: corpus_passages.ranked_passages(source_index, q["question"])
        for k, q in qs.items()
    }
    for count in (1, 3):
        store(
            "xfile_sweep_source_bm25_" + str(count),
            sweep_packs,
            {k: v[:count] for k, v in source_ranks.items()},
        )
    store("home_only_sweep", [[s for s in p if s[0] == p[0][0]] for p in sweep_packs])
    few = {
        "xfile_sweep": min_packets(spans, sweep_packs, targets),
        "xfile_all": min_packets(spans, pack_spans, targets),
    }
    anchored, rankings, hist = test_packets(n, g, packs, pack_spans, qs)
    store("test_anchored", anchored)
    for m in (1, 3):
        store(
            "test_anchored_bm25_" + str(m),
            anchored,
            {k: ids[:m] for k, ids in rankings.items()},
        )
    site_rows = catalog.todo_sites(n)
    for m in (50, 200, len(site_rows)):
        store(
            "sites_" + ("all" if m == len(site_rows) else str(m)),
            [[catalog_site(d)] for d in site_rows[:m]],
        )
    if (root / "contracts/prompts.jsonl").exists():
        prompts = rows(root / "contracts/prompts.jsonl")
        val = {r["id"]: r for r in rows(root / "contracts/validated.jsonl")}
        store(
            "contract_defs",
            [[source_span(d) for d in r["source_defs"]] for r in prompts],
        )
        store(
            "contract_decisions",
            [
                [
                    (p, int(line), int(line))
                    for mark, ok in val[r["id"]]["sites"].items()
                    if ok
                    for p, line in [mark.rsplit(":", 1)]
                ]
                for r in prompts
            ],
        )
        bank = json.loads(
            (
                ROOT / "runs/train/behavior-lessons-explanations-v1" / n / "bank.json"
            ).read_text()
        )
        store("verified_notebook", [d["definitions"] for d in bank.values()])
    detail_path = OUT / "analysis" / (n + "-questions.json.gz")
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_bytes(
        gzip.compress(
            json.dumps(question_rows, sort_keys=True, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    write_json(
        OUT / "analysis" / (n + ".json"),
        {
            "questions": len(qs),
            "commit": CODEBASES[n].commit,
            "graph_sha256": hashlib.sha256(
                (root / "graph.json").read_bytes()
            ).hexdigest(),
            "anchored_test_links": hist,
            "minimum_packets": few,
            "graph_units": len(packs),
            "study_draws": sweep,
            "seed": seed,
            "results": results,
            "per_question_file": detail_path.name,
        },
    )
    print(
        n,
        "units",
        len(packs),
        {
            k: [r["all"]["one_half_each"], r["production"]["one_half_each"]]
            for k, r in results.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", choices=CODEBASES)
    run(parser.parse_args().repo)
