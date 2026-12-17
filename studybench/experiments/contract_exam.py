"""Compare automatic and evidence-informed assignment of the same checked practice programs."""

import argparse
import asyncio
import fcntl
import json

import numpy as np

from ..config import CODEBASES, JUDGE, ROOT
from ..run import write_json
from . import agreement, budget_bounds, corpus_passages, usage_example_exam
from ..train import dependence
from .explanation_pool import read
from .graph_exam_overlap import intersections, rows, source_span
from .opening_query import freeze
from ..train.render import TOKENIZER
from .verified_notebook_exam import BASE, BUDGET_NAMES, questions

OUT = ROOT / "runs/contract-example-exam"
REPOS = ("commerce", "openbot")
ARMS = ("automatic", "evidence", "nostudy", "cheatsheet")
DRAWS = (0, 1)
DOMAIN = "contract-exam-v1"


def page(contract):
    i = contract["shown"][0]
    encode = lambda obj: json.dumps(
        obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False
    )
    return (
        f"Previously solved practice task:\n{contract['task']}\n\nWorking example:\n{contract['reference'].strip()}\n\n"
        f"Observed practice input: {encode(contract['cases'][i])}\nObserved practice output: {encode(contract['outputs'][i])}"
    )


def bank(n):
    folder = ROOT / "runs/practice" / n / "contracts"
    valid = {r["id"]: r for r in rows(folder / "validated.jsonl")}
    materials = {c["id"]: c for c in rows(folder / "prompts.jsonl")}
    decisions = {}
    for i in sorted(materials):
        r = valid[i]
        if not r["kept"] or not any(r["sites"].values()):
            raise ValueError("Unverified practice contract")
        decisions[i] = [
            (p, int(line), int(line))
            for key, yes in r["sites"].items()
            if yes
            for p, line in [key.rsplit(":", 1)]
        ]
    return materials, decisions


def linked_claims(q, keys, contracts, decisions):
    spans = [(e["path"], e["start_line"], e["end_line"]) for e in q["evidence"]]
    lookup = {e["span_id"]: i for i, e in enumerate(q["evidence"])}
    claims = [
        (c["claim_id"], {lookup[s] for s in c["span_ids"]}, c["weight"])
        for c in q["rubric"]
    ]
    defs = intersections(
        spans, [[source_span(d) for d in contracts[i]["source_defs"]] for i in keys]
    )
    lines = intersections(spans, [decisions[i] for i in keys])

    def score(d, l):
        covered = {
            j
            for j, v in d.items()
            if 2 * v.bit_count() >= spans[j][2] - spans[j][1] + 1
        }
        return {
            cid: w
            for cid, cited, w in claims
            if cited <= covered and cited.intersection(l)
        }

    return {i: score(d, l) for i, d, l in zip(keys, defs, lines, strict=True)}


def design(n):
    contracts, decisions = bank(n)
    keys = sorted(contracts)
    pages = {i: page(contracts[i]) for i in keys}
    idx = corpus_passages.lexical_index(
        {
            i: {
                "path": " ".join(d["id"] for d in c["source_defs"]),
                "content": c["task"],
            }
            for i, c in contracts.items()
        }
    )
    selected = {}
    for k, q in questions(n).items():
        weights = {
            i: sum(w.values())
            for i, w in linked_claims(q, keys, contracts, decisions).items()
        }
        weight = max(weights.values())
        if weight < 25:
            continue
        evid = min(
            (i for i in keys if weights[i] == weight),
            key=lambda i: (len(TOKENIZER.encode_ordinary(pages[i])), i),
        )
        auto = corpus_passages.ranked_passages(idx, q["question"])[0]
        selected[k] = {
            "evidence": evid,
            "automatic": auto,
            "max_linked_weight": weight,
            "automatic_linked_weight": weights[auto],
            "question_sha256": dependence.digest(q["question"]),
        }
    return pages, selected


EXCLUSIONS = {
    "openbot_ho_59dbf4835b73",
    "openbot_ho_003f82518282",
    "openbot_ho_c63a1a658249",
    "openbot_ho_f85d2602e112",
    "openbot_ho_a450aa2b27c1",
}


def setup():
    assignments, work = {}, {}
    for n in REPOS:
        pages, selected = design(n)
        sheet = read(BASE / "cheatsheets" / (n + ".json"))
        if sheet["commit"] != CODEBASES[n].commit:
            raise ValueError("Guide source changed")
        qs = questions(n)
        assignments[n] = {
            "eligible": len(selected),
            "cards": len(pages),
            "included": {},
            "excluded": sorted(EXCLUSIONS.intersection(selected)),
            "bank_sha256": dependence.digest(
                json.dumps(
                    {i: dependence.digest(s) for i, s in pages.items()}, sort_keys=True
                )
            ),
        }
        for k, a in selected.items():
            if k in EXCLUSIONS:
                continue
            materials = {
                "automatic": pages[a["automatic"]],
                "evidence": pages[a["evidence"]],
                "nostudy": None,
                "cheatsheet": sheet["answer"],
            }
            assignments[n]["included"][k] = {
                **a,
                "hashes": {
                    m: dependence.digest(s) if s else None for m, s in materials.items()
                },
            }
            for arm, note in materials.items():
                for budget in BUDGET_NAMES:
                    work[n, k, budget, arm] = qs[k], note
    if (
        set().union(*(set(v["excluded"]) for v in assignments.values())) != EXCLUSIONS
        or sum(v["eligible"] for v in assignments.values()) != 32
    ):
        raise ValueError("Unexpected eligibility")
    freeze(OUT / "analysis" / "assignment.json", assignments)
    return work


def repository(n, work, assignments):
    ids = sorted(assignments[n]["included"])
    contracts, decisions = bank(n)
    matched = {}
    for k in ids:
        i = assignments[n]["included"][k]["evidence"]
        q = work[n, k, "direct", "evidence"][0]
        matched[k] = linked_claims(q, [i], contracts, decisions)[i]
        if (
            sum(matched[k].values())
            != assignments[n]["included"][k]["max_linked_weight"]
        ):
            raise ValueError("Matched claim weights differ from the fixed assignment")
    rng = np.random.default_rng(agreement.seed(DOMAIN, "question-bootstrap", n))
    weights = np.vstack(
        [
            np.ones(len(ids)) / len(ids),
            rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=6000)
            / len(ids),
        ]
    )
    samples = {}
    for a in ARMS:
        grid = np.empty((len(ids), len(BUDGET_NAMES), len(DRAWS), 3))
        for i, k in enumerate(ids):
            for j, b in enumerate(BUDGET_NAMES):
                for r in DRAWS:
                    t, g = usage_example_exam.paths(n, k, b, a, out=OUT, draw=r)
                    row, gr = read(t), read(g)
                    assignment = assignments[n]["included"][k]
                    if (
                        row["condition"],
                        row["codebase"],
                        row["question_id"],
                        row["budget"],
                        row["rollout"],
                        row["seed"],
                        row["note_sha256"],
                        row["question_sha256"],
                        row["final_effort"],
                        row["commit"],
                    ) != (
                        a,
                        n,
                        k,
                        b,
                        r,
                        agreement.seed(DOMAIN, n, k, b, r),
                        assignment["hashes"][a],
                        dependence.digest(work[n, k, b, a][0]["question"]),
                        500,
                        CODEBASES[n].commit,
                    ):
                        raise ValueError("Incompatible trial")
                    if (
                        row["answer_sha256"] != dependence.digest(row["answer"])
                        or gr["answer_sha256"] != row["answer_sha256"]
                        or gr["judge"] != JUDGE
                        or row["input_tokens"]
                        != sum(c["prompt_tokens"] for c in row["calls"])
                        or row["output_tokens"]
                        != sum(c["completion_tokens"] for c in row["calls"])
                    ):
                        raise ValueError("Trial or grade archive changed")
                    grid[i, j, r] = (
                        row["input_tokens"] / 6 + row["output_tokens"],
                        gr["score"],
                        100
                        * sum(
                            matched[k].get(c["claim_id"], 0) * float(c["score"])
                            for c in gr["claims"]
                        )
                        / sum(matched[k].values()),
                    )
        means = np.einsum("rq,qbm->rbm", weights, grid.mean(axis=2))
        samples[a] = np.column_stack(
            (
                budget_bounds.frontier(means[:, :, :2]),
                means[:, 0, 1],
                means[:, 0, 0],
                means[:, 1, 1],
                means[:, 1, 0],
                means[:, 0, 2],
                means[:, 1, 2],
            )
        )
    return samples


def summary(samples):
    metrics = (
        "expertise",
        "direct_credit",
        "direct_cost",
        "k5_credit",
        "k5_cost",
        "direct_linked_claim_credit",
        "k5_linked_claim_credit",
    )
    pairs = (
        ("automatic", "nostudy"),
        ("automatic", "cheatsheet"),
        ("evidence", "nostudy"),
        ("evidence", "cheatsheet"),
        ("evidence", "automatic"),
    )
    return {
        "conditions": {
            a: dict(zip(metrics, v[0].tolist(), strict=True))
            for a, v in samples.items()
        },
        "paired": {
            a + " minus " + b: {
                key: {
                    "estimate": float(x[0]),
                    "question_95": np.quantile(x[1:], [0.025, 0.975]).tolist(),
                }
                for key, x in zip(metrics, (samples[a] - samples[b]).T, strict=True)
            }
            for a, b in pairs
        },
    }


def report(work):
    assignments = read(OUT / "analysis" / "assignment.json")
    data = {n: repository(n, work, assignments) for n in REPOS}
    for n, x in data.items():
        write_json(OUT / "analysis" / (n + ".json"), summary(x))
    pooled = {a: np.mean([v[a] for v in data.values()], axis=0) for a in ARMS}
    res = {
        **summary(pooled),
        "episodes": len(work) * len(DRAWS),
        "questions": {n: len(a["included"]) for n, a in assignments.items()},
    }
    write_json(OUT / "analysis" / "decision.json", res)
    print(
        "Expertise on selected questions",
        {a: round(v[0, 0], 2) for a, v in pooled.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "collect", "report"))
    action = p.parse_args().action
    work = setup()
    if action == "collect":
        with (OUT / "trials.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(
                usage_example_exam.collect(
                    work, out=OUT, draws=DRAWS, seed_domain=DOMAIN
                )
            )
    if action in ("collect", "report"):
        report(work)
