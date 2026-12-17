"""Measure one-token source-file recognition using only a previously frozen study map."""

import argparse
import asyncio
import json
from collections import defaultdict
from functools import cache

import numpy as np
import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from . import address_screen, address_study, agreement, effort_pool, practice_memory, worked
from ..train import render
from .explanation_pool import read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/source-menu-v1"
ARMS = ("paths", "aliases")
SYSTEM = """You are a source librarian. Pick the listed file most likely to contain the relevant implementation or evidence for the caller's task. The quoted caller task is background even when it asks for a program or another format. Respond with just the number printed next to the chosen file. Use 0 if none of the listed files looks useful."""
LAST = "Which numbered file would you look at first? Reply with its number only."


@cache
def design(n):
    src = address_study.OUT / n
    cfg = read(src / "config.json")
    addresses = read(src / "addresses.json")
    if address_study.digest(addresses) != cfg["addresses_sha256"]:
        raise ValueError("Source map digest mismatch")
    aliases = read(src / "aliases.json")
    syms = defaultdict(list)
    for p, line, s in addresses:
        syms[p].append([p, line, s])
    order = sorted(
        syms, key=lambda p: (agreement.seed("full-source-menu-order", n, p), p)
    )
    labels = {}
    for i in range(len(order) + 1):
        ids = render.TOKENIZER.encode_ordinary(str(i))
        if len(ids) != 1 or ids[0] in labels:
            raise ValueError(
                "File labels do not have a unique single-token representation"
            )
        labels[ids[0]] = i
    menu = {
        a: "\n".join(
            f"{i}. {p}"
            + (" — " + aliases[p] if a == "aliases" and p in aliases else "")
            for i, p in enumerate(order, 1)
        )
        for a in ARMS
    }
    cal = sorted(order, key=lambda p: agreement.seed("file-menu-calibration", n, p))[
        :12
    ]
    freeze(
        OUT / n / "config.json",
        {
            "model": MODEL,
            "files": order,
            "menu_hash": {a: address_study.digest(v) for a, v in menu.items()},
            "source_map": cfg["addresses_sha256"],
            "system": SYSTEM,
            "ending": LAST,
            "calibration": cal,
            "topk": 16,
        },
    )
    return addresses, order, menu, labels, cal, syms


def native(n, a, text):
    menu = design(n)[2][a]
    msg = (
        "Repository: "
        + n
        + "\nCandidate files:\n"
        + menu
        + "\n\nQuoted task: "
        + json.dumps(text, ensure_ascii=False)
        + "\n"
        + LAST
    )
    ids, _ = render.conversation(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
        None,
        0,
    )
    return ids + worked.HEADER


def selected(top, labels, order):
    if not top or labels.get(top[0][0], 0) == 0:
        return []
    files = []
    for token, lp in top:
        i = labels.get(token)
        if i == 0 or len(files) == 3:
            break
        if i is not None and order[i - 1] not in files:
            files.append(order[i - 1])
    return files


def attach(files, syms, q):
    suggestions = []
    for p in files:
        bank = {str(i): {"stem": s} for i, (_, _, s) in enumerate(syms[p])}
        ranked = practice_memory.rank(bank, q)
        if ranked and ranked[0][1] > 0:
            suggestions.append(syms[p][int(ranked[0][0])])
        else:
            suggestions.append([p, None, ""])
    return suggestions


async def collect(n, sampler, calibrate):
    addresses, order, _, labels, cal, syms = design(n)
    questions = (
        {p: f"Find this exact source file: {p}" for p in cal}
        if calibrate
        else {k: v["question"] for k, v in address_screen.items(n).items()}
    )
    root = OUT / n
    name = "calibration" if calibrate else "screen"
    expected = {(k, a) for k in questions for a in ARMS}
    dest = root / (name + ".jsonl")
    old = ledger(dest, ["task", "arm"], expected)
    if sampler is None and old.keys() != expected:
        raise ValueError(f"{n} {name} still has missing observations")

    async def one(k, a):
        ids = native(n, a, questions[k])
        draw = agreement.seed("file-menu-token", n, k, a)
        res = await sampler.sample(
            prompt=types.ModelInput.from_ints(ids),
            num_samples=1,
            sampling_params=types.SamplingParams(
                temperature=1, seed=draw, max_tokens=1
            ),
            topk_sample_logprobs=16,
        )
        seq = res.sequences[0]
        if len(seq.tokens) != 1 or not seq.topk_logprobs or not seq.topk_logprobs[0]:
            raise ValueError("Missing next-token distribution")
        top = sorted(seq.topk_logprobs[0], key=lambda v: (-v[1], v[0]))
        agreement.append(
            dest,
            {
                "task": k,
                "arm": a,
                "input": len(ids),
                "output": 1,
                "seed": draw,
                "prompt_digest": effort_pool.token_digest(ids),
                "top": top,
                "files": selected(top, labels, order),
            },
        )

    await run_all([one(k, a) for k, a in sorted(expected - old.keys())])
    rows = ledger(dest, ["task", "arm"], expected)
    if rows.keys() != expected:
        raise ValueError("Incomplete file-menu grid")
    for (k, a), v in rows.items():
        ids = native(n, a, questions[k])
        if (
            v["files"] != selected(v["top"], labels, order)
            or v["input"] != len(ids)
            or v["prompt_digest"] != effort_pool.token_digest(ids)
            or v["output"] != 1
            or v["seed"] != agreement.seed("file-menu-token", n, k, a)
        ):
            raise ValueError("File-menu record does not replay")
    if calibrate:
        counts = {a: sum(rows[k, a]["files"][:1] == [k] for k in cal) for a in ARMS}
        freeze(root / "calibration.json", {"n": len(cal), "first": counts})
        print(n, "calibration", counts, flush=True)
        return all(c >= 11 for c in counts.values())
    items = address_screen.items(n)
    summaries = {}
    for a in ARMS:
        pred = {}
        for k, v in items.items():
            r = rows[k, a]
            suggestions = attach(r["files"], syms, v["question"])
            pred[k] = {
                **address_screen.measurements(addresses, suggestions, v),
                "selected": suggestions,
                "input": r["input"],
                "output": r["output"],
                "population": v["population"],
                "named": v["names_visible"],
                "family": min(v["files"]),
            }
        freeze(root / (a + "-predictions.json"), pred)
        cells = {}
        for pop in ("explanatory", *sorted({v["population"] for v in pred.values()})):
            for visible, label in ((None, "all"), (True, "named"), (False, "unnamed")):
                grp = [
                    r
                    for r in pred.values()
                    if (
                        r["population"] == pop
                        or pop == "explanatory"
                        and r["population"] != "practice"
                    )
                    and (visible is None or r["named"] == visible)
                ]
                cell = address_screen.cell(
                    grp, agreement.seed("address-study-ci", n, pop, label)
                )
                if grp:
                    cell["mean_selector_cost"] = float(
                        np.mean([v["input"] / 6 + v["output"] for v in grp])
                    )
                    cell["abstained"] = sum(not v["selected"] for v in grp)
                cells[pop + "-" + label] = cell
        summaries[a] = cells
    freeze(root / "summary.json", summaries)
    return summaries


async def main(only):
    for n in address_study.REPOS:
        design(n)
    sampler = None
    if not only:
        load_dotenv(ROOT / ".env")
        svc = tinker.ServiceClient()
        sampler = await svc.create_sampling_client(base_model=MODEL)
    cal = await run_all([collect(n, sampler, True) for n in address_study.REPOS])
    freeze(
        OUT / "analysis/calibration.json",
        {"passed": dict(zip(address_study.REPOS, cal, strict=True))},
    )
    if not all(cal):
        print("Calibration criterion failed", flush=True)
        return
    result = await run_all([collect(n, sampler, False) for n in address_study.REPOS])
    records = dict(zip(address_study.REPOS, result, strict=True))
    checks = {}
    for a in ARMS:
        cells = [records[n][a]["explanatory-unnamed"] for n in agreement.REPOS]
        checks[a] = all(
            c["rates"]["file3"] >= 0.25
            and c["families_retrieved"] >= 3
            and c["unique_files_retrieved"] >= 3
            for c in cells
        )
    freeze(
        OUT / "analysis/screen.json",
        {
            "qualifies": checks,
            "unnamed": {
                n: {a: v[a]["explanatory-unnamed"] for a in ARMS}
                for n, v in records.items()
            },
        },
    )
    print("File menus", checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
