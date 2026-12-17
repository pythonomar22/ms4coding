"""Run the locked independent notebooks and cost the complementary and pretest policies."""

import argparse
import asyncio
import itertools
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, budget_bounds, guide_applicability, rule_transfer
from ..train import dependence
from . import (
    corpus_passages as corpus,
)
from . import (
    curriculum_study as study,
)
from . import (
    predict_correct_eval as exact,
)
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_api_inputs import wire
from .paired_behavior import run_all

BOOKS = ("A", "B")
GROUPS = ("covered", "uncovered")
ARMS = (
    "base",
    "sheet",
    "full_source",
    "assigned",
    "priority",
    "uniform",
    *[a + "_" + g for g in GROUPS for a in ("retrieved", "gate")],
    "gate_mixture",
    "retrieved_mixture",
)
PAIRS = (
    [
        ("gate_" + g, b)
        for g in (*GROUPS, "mixture")
        for b in ("base", "sheet", "full_source", "retrieved_" + g)
    ]
    + [("retrieved_" + g, "base") for g in (*GROUPS, "mixture")]
    + [(a, b) for a in ("priority", "uniform", "assigned") for b in ("base", "sheet")]
    + [("priority", "uniform")]
)


def design(n):
    folder = study.OUT / n
    qs = read(folder / "assessment-questions.json")
    books = read(folder / "assignment.json")["books"]
    cfgstudy = read(folder / "study-config.json")
    records = ledger(
        folder / "lessons.jsonl",
        ["view", "kind", "edition"],
        {(k, "passive", 0) for k in qs},
    )
    pages = {k: v["lesson"] for (k, _, _), v in records.items() if v["lesson"]}
    sels = {}
    texts = {}
    for b in BOOKS:
        index = corpus.lexical_index(
            {
                k: {"path": "", "content": txt}
                for k, txt in pages.items()
                if books[k] == b
            }
        )
        sels[b] = {
            k: next(iter(corpus.ranked_passages(index, v["question"])), None)
            for k, v in qs.items()
        }
        texts[b] = {k: pages.get(j) for k, j in sels[b].items()}
    bank = corpus.bank(n)
    ids = {k: corpus.select(n, v["question"]) for k, v in qs.items()}
    sheets = ROOT / "runs/direct-k5/cheatsheets"
    sheet = (sheets / (n + ".md")).read_text()
    if sheet.strip() != read(sheets / (n + ".json"))["answer"].strip():
        raise ValueError("Original sheet changed")
    texts.update(
        base=None,
        sheet=sheet,
        assigned={k: pages.get(k) for k in qs},
        full_source={
            k: corpus.INTRO + "\n\n" + "\n\n".join(bank[j]["text"] for j in ps)
            if ps
            else None
            for k, ps in ids.items()
        },
    )
    cfg = {
        "model": MODEL,
        "seed": study.ASSESS_SEED,
        "samples": 2,
        "budgets": [0, 5],
        "final_effort": 900,
        "window": 65536,
        "temperature": 1,
        "study": dependence.digest(wire(cfgstudy)),
        "questions": dependence.digest(wire(qs)),
        "books": books,
        "choices": sels,
        "full_source": ids,
        "published_pages": sorted(pages),
        "reader_threshold": 0.9,
        "pages_sha256": {k: dependence.digest(v) for k, v in pages.items()},
        "reader_prompt": guide_applicability.PROMPT,
        "original_sheet": dependence.digest(sheet),
    }
    freeze(folder / "assessment/config.json", cfg)
    return qs, texts, cfg


async def gates(n, s, x):
    qs, texts, _ = x
    folder = study.OUT / n
    keys = {(b, k, f) for b in BOOKS for k in qs if texts[b][k] for f in (False, True)}
    dest = folder / "readers.jsonl"
    fields = ["book", "task", "flip"]
    old = ledger(dest, fields, keys)

    async def one(b, k, f):
        r = await guide_applicability.reader(
            s,
            qs[k]["question"],
            texts[b][k],
            f,
            agreement.seed("independent-behavior-reader", n, b, k, f),
        )
        agreement.append(dest, {"book": b, "task": k, "flip": f, **r})

    await run_all([one(*key) for key in sorted(keys - old.keys())])
    rows = ledger(dest, fields, keys)
    decisions = {}
    for b in BOOKS:
        decisions[b] = {}
        for k in qs:
            pair = [rows[b, k, f] for f in (False, True)] if texts[b][k] else []
            decisions[b][k] = {
                "show": bool(pair) and all(r["p_accept"] >= 0.9 for r in pair),
                "calls": [[r["input"], r["output"]] for r in pair],
            }
    freeze(folder / "decisions.json", decisions)


def combine(a, b, share):
    x = (1 - share) * a + share * b
    x[:, 0] = budget_bounds.frontier(np.stack((x[:, [2, 1]], x[:, [4, 3]]), axis=1))
    return x


def random_allocations(raw, qs, limit):
    ids = sorted(qs)
    averages = {}
    for a in ("base", "assigned"):
        averages[a] = np.array(
            [
                [
                    [
                        np.mean([raw[a, k, b, i][m] for i in (0, 1)])
                        for m in ("cost", "credit")
                    ]
                    for b in (0, 5)
                ]
                for k in ids
            ]
        )
        averages[a][:, :, 1] *= 100
    sets = np.array(list(itertools.combinations(range(len(ids)), limit)))
    delta = averages["assigned"] - averages["base"]
    return budget_bounds.frontier(
        averages["base"].mean(axis=0) + delta[sets].sum(axis=1) / len(ids)
    )


def measured(n, ex):
    qs, sheets, cfg = ex
    root = study.OUT / n
    expected = {
        (a, k, b, i)
        for a in sheets
        for k in qs
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    raw = ledger(root / "assessment/episodes.jsonl", rule_transfer.FIELDS, expected)
    if raw.keys() != expected:
        raise ValueError("Incomplete independent assessment")
    dec = read(root / "decisions.json")
    priority = read(root / "priority.json")
    selected = set(priority["selected"])
    derived = (
        "base",
        "sheet",
        "full_source",
        "assigned",
        "priority",
        *[a + "_" + g for g in GROUPS for a in ("retrieved", "gate")],
    )
    folder = root / "policy"
    folder.mkdir(exist_ok=True)
    dest = folder / "episodes.jsonl"
    keys = {
        (a, k, b, i)
        for a in derived
        for k in qs
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    old = ledger(dest, rule_transfer.FIELDS, keys)
    routing = {
        g: {"accepted": 0, "correct_page": 0, "available": 0, "questions": len(qs)}
        for g in GROUPS
    }
    for k in qs:
        own = cfg["books"][k]
        for g, book in (
            ("covered", own),
            ("uncovered", next(b for b in BOOKS if b != own)),
        ):
            routing[g]["accepted"] += int(dec[book][k]["show"])
            routing[g]["correct_page"] += int(cfg["choices"][book][k] == k)
            routing[g]["available"] += int(
                g == "covered" and k in cfg["published_pages"]
            )
    for key in sorted(keys):
        a, k, b, i = key
        context = a
        calls = []
        if a == "priority":
            context = "assigned" if k in selected else "base"
        elif a.startswith(("retrieved_", "gate_")):
            own = cfg["books"][k]
            source = (
                own
                if a.endswith("_covered")
                else next(book for book in BOOKS if book != own)
            )
            context = source
            if a.startswith("gate_"):
                decision = dec[source][k]
                calls = decision["calls"]
                context = source if decision["show"] else "base"
        r = raw[context, k, b, i]
        total = calls + r["calls"]
        inp = sum(c[0] for c in total)
        out = sum(c[1] for c in total)
        row = {
            **r,
            "arm": a,
            "native_assignment": context,
            "calls": total,
            "input": inp,
            "output": out,
            "cost": inp / 6 + out,
            "reader_calls": len(calls),
        }
        if key in old and old[key] != row:
            raise ValueError("Policy replay changed")
        if key not in old:
            agreement.append(dest, row)
            old[key] = row
    seed = agreement.seed("independent-curriculum-files", n)

    def estimate(questions):
        rows = {key: row for key, row in old.items() if key[1] in questions}
        pt, inventory, _ = exact.exact_results(
            n, (questions, dict.fromkeys(derived), cfg), folder, seed, rows=rows
        )
        # Excluding a question does not change the original random allocation policy.
        pt["uniform"] = combine(pt["base"], pt["assigned"], len(selected) / len(qs))
        for a in ("gate", "retrieved"):
            pt[a + "_mixture"] = combine(pt[a + "_covered"], pt[a + "_uncovered"], 0.5)
        assert set(pt) == set(ARMS)
        return pt, inventory

    pts, inv = estimate(qs)
    reviewed = {k: v for k, v in qs.items() if not v["wording_fallback"]}
    reviewed_points = pts if len(reviewed) == len(qs) else estimate(reviewed)[0]
    draws = random_allocations(raw, qs, len(selected))
    notes = list(map(json.loads, (root / "lessons.jsonl").read_text().splitlines()))
    cost = {
        r["view"]: sum(
            u["input"] / 6 + u["output"]
            for u in (r["initial_usage"], *[t["usage"] for t in r["attempts"]])
        )
        for r in notes
    }
    spending = {
        "all_page_writing": sum(cost.values()),
        "pretest": priority["pretest_cost"],
        "pretest_plus_selected": priority["pretest_cost"]
        + sum(cost[k] for k in selected),
        "uniform_mean_page_writing": len(selected)
        * float(np.mean(list(cost.values()))),
    }
    extra = {
        "question_count": len(qs),
        "wording_fallback": sum(q["wording_fallback"] for q in qs.values()),
        "without_fallback": exact.summarize(reviewed_points, PAIRS),
        "routing": routing,
        "inventory": inv,
        "native_assignments": len(raw),
        "new_native_draws": sum("reused" not in r for r in raw.values()),
        "page_study_cost": spending,
        "uniform_realized_allocations": {
            "n": len(draws),
            "mean_E2": float(np.mean(draws)),
            "range": [float(draws.min()), float(draws.max())],
            "central_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        },
    }
    write_json(root / "result.json", {**exact.summarize(pts, PAIRS), **extra})
    return pts, draws, reviewed_points


def report(ex):
    per = {n: measured(n, x) for n, x in ex.items()}
    pts = {a: np.mean([x[0][a] for x in per.values()], axis=0) for a in ARMS}
    r = exact.summarize(pts, PAIRS)
    contrasts = r["comparisons"]
    c = contrasts["gate_covered minus base"]["E2"]
    replication = {
        "covered_positive": c["estimate"] >= 3 and c["source_95"][0] > 0,
        "above_sheet_in_each": all(
            x[0]["gate_covered"][0, 0] > x[0]["sheet"][0, 0] for x in per.values()
        ),
        "unfamiliar_safe": contrasts["gate_uncovered minus base"]["E2"]["estimate"]
        >= -2,
        "retain_k5_each": all(
            x[0]["gate_covered"][0, 3] >= x[0]["base"][0, 3] - 5 for x in per.values()
        ),
        "mixture_above_both": all(
            contrasts["gate_mixture minus " + b]["E2"]["estimate"] > 0
            for b in ("base", "sheet")
        ),
    }
    d = contrasts["priority minus uniform"]["E2"]
    allocation = {
        "two_points_and_lower": d["estimate"] >= 2 and d["source_95"][0] > 0,
        "positive_each": all(
            x[0]["priority"][0, 0] > x[0]["uniform"][0, 0] for x in per.values()
        ),
        "retain_k5_each": all(
            x[0]["priority"][0, 3] >= x[0]["uniform"][0, 3] - 5 for x in per.values()
        ),
    }
    random = np.add.outer(*[per[n][1] for n in agreement.REPOS]).ravel() / 2
    write_json(
        study.OUT / "analysis/decision.json",
        {
            **r,
            "without_fallback": exact.summarize(
                {a: np.mean([x[2][a] for x in per.values()], axis=0) for a in ARMS},
                PAIRS,
            ),
            "replication_checks": replication,
            "replicated": all(replication.values()),
            "allocation_checks": allocation,
            "prefer_pretest": all(allocation.values()),
            "realized_uniform_E2": {
                "count": len(random),
                "mean": float(random.mean()),
                "central_95": np.quantile(random, [0.025, 0.975]).tolist(),
            },
        },
    )
    print("Notebook replication", c, replication, "pretest", d, allocation, flush=True)


async def main(only):
    if read(study.OUT / "analysis/published.json")["repositories"] != list(
        agreement.REPOS
    ):
        raise ValueError("Study publication is incomplete")
    ex = {n: design(n) for n in agreement.REPOS}
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all([gates(n, s, x) for n, x in ex.items()])
        await run_all(
            [
                rule_transfer.run(
                    n,
                    s,
                    folder=study.OUT / n / "assessment",
                    experiment=x,
                    shared_draws={},
                )
                for n, x in ex.items()
            ]
        )
    report(ex)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
