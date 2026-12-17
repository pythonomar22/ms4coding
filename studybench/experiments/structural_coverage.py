"""Measure what question-blind access to a repository's public code graph can cover."""

from collections import Counter, defaultdict

import numpy as np

from ..config import CODEBASES, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement, checkpoint_effort, paired_passages, study_trace_coverage
from .explanation_pool import read

OUT = ROOT / "runs/train/structural-study-coverage-v1"
POLICIES = ("definition_uniform", "file_uniform", "production_reach", "file_test_reach")
BUDGETS = (10, 25, 50, 100)
METRICS = ("any_file", "any_line", "half_union", "half_each", "all_lines")


def frame(name, include_tests=False):
    g = graph.load(name)
    all_nodes = g["nodes"]
    roots = set(CORPORA[name].roots)
    nodes = {
        key: row
        for key, row in all_nodes.items()
        if row["kind"] in ("function", "method", "class")
        and (include_tests or not row["test"])
        and row["path"].split("/", 1)[0] in roots
        and 0 < row["start"] <= row["end"]
    }
    production, tests = defaultdict(set), defaultdict(set)
    for src, target, _ in g["edges"]["refs"]:
        if target in nodes:
            caller = all_nodes[src]
            if caller["path"] != nodes[target]["path"]:
                uses = tests if caller["test"] else production
                uses[target].add(caller["path"])
    ranks = {k: (len(tests[k]), len(production[k])) for k in nodes}
    return nodes, ranks


def schedule(nodes, ranks, policy, seed):
    tie = lambda k: (agreement.seed("structural-read", seed, k), k)
    if policy == "definition_uniform":
        return sorted(nodes, key=tie)
    if policy == "production_reach":
        return sorted(nodes, key=lambda k: (-ranks[k][1], tie(k)))
    if policy not in ("file_test_reach", "file_uniform"):
        raise ValueError(policy)
    files = defaultdict(list)
    for k, v in nodes.items():
        files[v["path"]].append(k)
    for keys in files.values():
        keys.sort(
            key=lambda k: (
                (*(-r for r in ranks[k]), tie(k))
                if policy == "file_test_reach"
                else tie(k)
            )
        )
    paths = sorted(
        files,
        key=lambda p: (
            (*(-v for v in ranks[files[p][0]]), tie(p))
            if policy == "file_test_reach"
            else tie(p)
        ),
    )
    return [
        files[p][i]
        for i in range(max(map(len, files.values())))
        for p in paths
        if i < len(files[p])
    ]


def exposures(nodes, ordered, budgets=BUDGETS):
    total = 0
    visible = defaultdict(set)
    for i, k in enumerate(ordered[: max(budgets)], start=1):
        v = nodes[k]
        lines = range(v["start"], min(v["end"], v["start"] + 79) + 1)
        total += len(lines)
        visible[v["path"]].update(lines)
        if i in budgets:
            stats = {
                "unique_files": len(visible),
                "unique_lines": sum(map(len, visible.values())),
                "lines_read": total,
            }
            yield i, visible, stats


def evidence(q):
    spans = []
    unique = defaultdict(set)
    for e in q["evidence"]:
        path = e["path"]
        lines = set(range(e["start_line"], e["end_line"] + 1))
        if not lines:
            raise ValueError("Empty annotated source span")
        spans.append((path, lines))
        unique[path].update(lines)
    if not spans:
        raise ValueError("Question lacks source evidence")
    return spans, unique


def coverage(visible, target):
    spans, unique = target
    total = sum(map(len, unique.values()))
    observed = sum(
        len(lines.intersection(visible.get(p, ()))) for p, lines in unique.items()
    )
    each = all(
        2 * len(lines.intersection(visible.get(p, ()))) >= len(lines)
        for p, lines in spans
    )
    return [
        any(p in visible for p in unique),
        observed > 0,
        2 * observed >= total,
        each,
        observed == total,
    ]


def population(name):
    if name == "dspy":
        questions = {"upstream": paired_passages.design(name)[0]}
    else:
        questions = {
            p: checkpoint_effort.design(name, p, "controls")[1][0]
            for p in checkpoint_effort.COHORTS
        }
    result = {}
    for cohort, qs in questions.items():
        records = [qs[k] for k in sorted(qs)]
        w = np.ones(len(records))
        if cohort == "primary":
            counts = Counter(v["definition"] for v in records)
            w = np.array([1 / counts[v["definition"]] for v in records])
        result[cohort] = ([evidence(q) for q in records], w / w.sum())
    return result


def coverage_means(visible, population):
    return {
        c: np.dot(w, [coverage(visible, t) for t in targets]).tolist()
        for c, (targets, w) in population.items()
    }


def repository(name, include_tests=False):
    nodes, ranks = frame(name, include_tests)
    plans = {
        p: [schedule(nodes, ranks, p, s)[: max(BUDGETS)] for s in range(32)]
        for p in POLICIES
    }
    questions = population(name)
    _, entire, _ = next(exposures(nodes, sorted(nodes), (len(nodes),)))
    reachable = coverage_means(entire, questions)
    all_results = {}
    for policy, seeds in plans.items():
        for seed, plan in enumerate(seeds):
            if len(plan) < max(BUDGETS) or len(set(plan)) != len(plan):
                raise ValueError("Incomplete or duplicate study reads")
            for budget, visible, stats in exposures(nodes, plan):
                r = all_results.setdefault(policy, {}).setdefault(str(budget), [])
                r.append(
                    {
                        "seed": seed,
                        "exposure": stats,
                        "coverage": coverage_means(visible, questions),
                    }
                )
    trace = read(ROOT / "runs/direct-k5/cheatsheets" / (name + ".json"))
    if trace["commit"] != CODEBASES[name].commit or trace["tool_calls"] != 50:
        raise ValueError("Original study provenance changed")
    original = coverage_means(
        study_trace_coverage.line_map(trace["messages"][:-1]), questions
    )
    results = {}
    for p, budgets in all_results.items():
        for budget, seeds in budgets.items():
            summary = {}
            for c in questions:
                samples = np.array([s["coverage"][c] for s in seeds])
                summary[c] = {
                    metric: {
                        "mean": float(samples[:, i].mean()),
                        "seed_central_90": np.quantile(
                            samples[:, i], [0.05, 0.95]
                        ).tolist(),
                    }
                    for i, metric in enumerate(METRICS)
                }
            results.setdefault(p, {})[budget] = {
                "coverage": summary,
                "mean_reads": {
                    k: np.mean([s["exposure"][k] for s in seeds]).item()
                    for k in seeds[0]["exposure"]
                },
            }
    write_json(
        (OUT / "include-tests" if include_tests else OUT) / (name + ".json"),
        {
            "commit": CODEBASES[name].commit,
            "eligible": len(nodes),
            "files": len({v["path"] for v in nodes.values()}),
            "questions": {c: len(t) for c, (t, _) in questions.items()},
            "all_eligible_definitions": {
                c: dict(zip(METRICS, vals, strict=True))
                for c, vals in reachable.items()
            },
            "original_study": {
                c: dict(zip(METRICS, vals, strict=True)) for c, vals in original.items()
            },
            "policies": results,
        },
    )
    return results


def main():
    results = {n: repository(n) for n in (*agreement.REPOS, "dspy")}
    checks = {}
    for policy in POLICIES:
        reads = {n: d[policy]["50"]["coverage"] for n, d in results.items()}
        coverage_gate = all(
            v["half_each"]["mean"] >= 0.20
            for groups in reads.values()
            for v in groups.values()
        )
        better = all(
            v["half_each"]["mean"]
            > results[n]["definition_uniform"]["50"]["coverage"][p]["half_each"]["mean"]
            + 1e-12
            for n, groups in reads.items()
            for p, v in groups.items()
            if p != "secondary"
        )
        checks[policy] = {
            "coverage_floor": coverage_gate,
            "beats_uniform_on_primary": better,
            "advance": coverage_gate and better,
        }
    pooled = {
        p: {
            b: {
                c: {
                    m: float(
                        np.mean(
                            [
                                results[n][p][b]["coverage"][c][m]["mean"]
                                for n in agreement.REPOS
                            ]
                        )
                    )
                    for m in METRICS
                }
                for c in ("primary", "secondary")
            }
            for b in map(str, BUDGETS)
        }
        for p in POLICIES
    }
    write_json(
        OUT / "decision.json",
        {"by_policy": checks, "equal_application_repository": pooled},
    )
    print(checks)
    for name in results:
        repository(name, include_tests=True)


if __name__ == "__main__":
    main()
