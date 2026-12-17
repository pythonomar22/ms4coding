"""Evaluate a fixed verified-example notebook with and without privileged page selection."""

import argparse
import asyncio
import json

import numpy as np
import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement, api_cues, budget_bounds, corpus_passages, rule_transfer
from ..train import dependence
from . import (
    portable_behavior as prep,
)
from . import predict_correct_eval as outcomes
from . import predict_correct_study as study
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

GROUPS = ("covered", "uncovered")
SEED = 142871
PAIRS = [("retrieved", a) for a in ("base", "sheet", "permuted", "notebook")] + [
    ("notebook", "base")
]


def design(n, group):
    questions = {
        k: v
        for k, v in read(prep.OUT / n / "questions.json").items()
        if v["stratum"] == group
    }
    bank = {}
    for line in (study.OUT / n / "lessons.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "passive" and r["edition"] == 0 and r["lesson"]:
            if r["view"] in bank:
                raise ValueError("Duplicate notebook page")
            bank[r["view"]] = r["lesson"]
    paths = {k: json.loads(k)[0] for k in bank}
    ix = corpus_passages.lexical_index(
        {k: {"path": "", "content": v} for k, v in bank.items()}
    )
    shuffled = api_cues.rotation(n + "-portable-everyday-notes", paths)
    choices = {
        k: next(iter(corpus_passages.ranked_passages(ix, v["question"])), None)
        for k, v in questions.items()
    }
    order = sorted(
        bank, key=lambda k: (agreement.seed("portable-notebook-order", n, k), k)
    )
    full = "\n\n".join(bank[k] for k in order)
    sheets = ROOT / "runs/direct-k5/cheatsheets"
    original = (sheets / (n + ".md")).read_text()
    if original.strip() != read(sheets / (n + ".json"))["answer"].strip():
        raise ValueError("Original sheet changed")
    texts = {
        "base": None,
        "sheet": original,
        "notebook": full,
        "retrieved": {k: bank.get(j) for k, j in choices.items()},
        "permuted": {
            k: bank[shuffled[j]] if j is not None else None for k, j in choices.items()
        },
    }
    if group == "covered":
        texts["assigned"] = {k: bank.get(v["view"]) for k, v in questions.items()}
    cfg = {
        "model": MODEL,
        "commit": CODEBASES[n].commit,
        "seed": SEED,
        "samples": 2,
        "budgets": [0, 5],
        "final_effort": 900,
        "window": 65536,
        "temperature": 1,
        "questions": dependence.digest(study.beh.api.wire(questions)),
        "pages": {k: dependence.digest(v) for k, v in bank.items()},
        "order": order,
        "choices": choices,
        "rotated": shuffled,
        "original_sheet": dependence.digest(original),
    }
    folder = prep.OUT / f"{n}-{group}"
    freeze(folder / "config.json", cfg)
    accuracy = {
        "size": len(questions),
        "correct_operation": 0,
        "correct_page": 0,
        "unselected": 0,
        "distinct_pages_selected": len(set(choices.values()) - {None}),
        "available_correct": 0,
    }
    for k, j in choices.items():
        v = questions[k]
        accuracy["correct_operation"] += int(paths.get(j) == v["family"])
        accuracy["correct_page"] += int(j == v["view"])
        accuracy["unselected"] += int(j is None)
        accuracy["available_correct"] += int(v["view"] in bank)
    freeze(folder / "selection.json", accuracy)
    return folder, (questions, texts, cfg)


def mixed_results(individual, arms):
    mixture = {}
    for a in arms:
        by_repo = []
        for n in agreement.REPOS:
            mixed = np.mean([individual[n, g][a] for g in GROUPS], axis=0)
            cells = np.stack((mixed[:, [2, 1]], mixed[:, [4, 3]]), axis=1)
            mixed[:, 0] = budget_bounds.frontier(cells)
            by_repo.append(mixed)
        mixture[a] = np.mean(by_repo, axis=0)
    return mixture


async def main(only):
    if not read(prep.OUT / "analysis/supply.json")["advance"]:
        print(
            "Native question and independent wording supply did not qualify", flush=True
        )
        return
    ds = {(n, g): design(n, g) for n in agreement.REPOS for g in GROUPS}
    if not only:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all(
            [
                rule_transfer.run(n, s, folder=folder, experiment=ex)
                for (n, _), (folder, ex) in ds.items()
            ]
        )
    result, individual = {}, {}
    for (n, g), (folder, ex) in ds.items():
        pts, inv, _ = outcomes.exact_results(
            n, ex, folder, agreement.seed("portable-source-bootstrap", n, g)
        )
        pairs = PAIRS + (
            [("assigned", "retrieved"), ("assigned", "base")] if g == "covered" else []
        )
        write_json(
            folder / "result.json", {**outcomes.summarize(pts, pairs), "inventory": inv}
        )
        individual[n, g] = pts
    pooled = {}
    for g in GROUPS:
        pts = {
            a: np.mean([individual[n, g][a] for n in agreement.REPOS], axis=0)
            for a in individual[agreement.REPOS[0], g]
        }
        pooled[g] = pts
        result[g] = outcomes.summarize(
            pts,
            PAIRS
            + (
                [("assigned", "retrieved"), ("assigned", "base")]
                if g == "covered"
                else []
            ),
        )
    mixture = mixed_results(individual, pooled["uncovered"])
    endpoint = result["covered"]["comparisons"]["retrieved minus base"]["E2"]
    gate = {
        "gain_on_covered": endpoint["estimate"] >= 3 and endpoint["source_95"][0] > 0,
        "above_sheet_and_reassigned": all(
            result["covered"]["comparisons"]["retrieved minus " + a]["E2"]["estimate"]
            > 0
            for a in ("sheet", "permuted")
        ),
        "keep_k5_each": all(
            individual[n, "covered"]["retrieved"][0, 3]
            >= individual[n, "covered"]["base"][0, 3] - 5
            for n in agreement.REPOS
        ),
        "uncovered_loss_at_most_two": result["uncovered"]["comparisons"][
            "retrieved minus base"
        ]["E2"]["estimate"]
        >= -2,
    }
    write_json(
        prep.OUT / "analysis/result.json",
        {
            "strata": result,
            "equal_mixture_before_frontier": outcomes.summarize(mixture, PAIRS),
            "checks": gate,
            "advance": all(gate.values()),
        },
    )
    print(
        "Portable notebook",
        {g: result[g]["comparisons"]["retrieved minus base"]["E2"] for g in GROUPS},
        gate,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
