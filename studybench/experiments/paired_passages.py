"""Run a registered two-passage source-memory comparison with exact cost-matched placebo texts."""

import argparse
import asyncio
import json
from collections import Counter

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..run import write_json
from . import agreement, note_ceiling
from ..train import dependence
from . import dspy_confirmation as dsp
from . import explanation_eval as ev
from . import explanation_pool as pool
from . import memory_replica_report as stats
from . import paired_behavior as pb
from . import paired_note_eval as paired
from . import practice_memory as bm
from . import selective_notes as prior
from .opening_query import freeze

OUT = ROOT / "runs/train/paired-source-passages-v1"
REPOS = (*agreement.REPOS, "dspy")
INTRO = "These study notes describe particular operations. Check which operation the question concerns. Use a note only to the extent that it applies."
PAIRS = (
    ("passages", "base"),
    ("passages", "sheet"),
    ("passages", "shuffled"),
    ("shuffled", "base"),
)


def retrieve(name, q):
    bank, ps = prior.study_data(name)
    return retrieve_from_bank(bank, ps["index"], q)


def retrieve_from_bank(bank, prototypes, q):
    idx = {k: {"stem": v} for k, v in prototypes.items()}
    selected = {}
    for k, r in sorted(q.items()):
        question = r["question"]
        literal = prior.named_hits(bank, question)
        ranking = bm.rank(bank, question)
        key1 = (
            literal[0]
            if len(literal) == 1
            else ranking[0][0]
            if ranking and ranking[0][1] > 0
            else None
        )
        protos = bm.rank(idx, question)
        key2 = protos[0][0] if protos and protos[0][1] > 0 else None
        selected[k] = list(dict.fromkeys(v for v in (key1, key2) if v is not None))
    text = {
        k: (
            INTRO
            + "\n\n"
            + "\n\n".join(bank[d]["locator"] + "\n" + bank[d]["note"] for d in docs)
        )
        if docs
        else None
        for k, docs in selected.items()
    }
    return text, selected


def design(name):
    root = OUT / name
    if name == "dspy":
        if not pool.read(root / "calibration.json")["advance"]:
            raise ValueError("DSPy question calibration did not qualify")
        q = pool.read(root / "questions.json")
        seed = 12987
    else:
        all_q, _, _ = paired.design(name)
        q = {k: r for k, r in all_q.items() if k.endswith("-unnamed")}
        seed = paired.SEED
    sheetroot = ROOT / "runs/direct-k5/cheatsheets"
    full = (sheetroot / (name + ".md")).read_text()
    if full.strip() != pool.read(sheetroot / (name + ".json"))["answer"].strip():
        raise ValueError("Original sheet changed")
    text, selected = retrieve(name, q)
    order = sorted(
        q, key=lambda k: (agreement.seed("paired-passage-placebo-v1", name, k), k)
    )
    shift = {k: order[(i + 1) % len(order)] for i, k in enumerate(order)}
    ss = {
        "base": dict.fromkeys(q),
        "sheet": dict.fromkeys(q, full),
        "passages": text,
        "shuffled": {k: text[shift[k]] for k in q},
    }
    if Counter(text.values()) != Counter(ss["shuffled"].values()):
        raise ValueError("Placebo distribution changed")
    tasks = {
        k: {
            "definition": v["definition"],
            "question_sha256": dependence.digest(v["question"]),
            "rubric_sha256": dependence.digest(json.dumps(v, sort_keys=True)),
            "selected": selected[k],
            "shuffled": selected[shift[k]],
        }
        for k, v in q.items()
    }
    cfg = {
        "model": MODEL,
        "commit": CODEBASES[name].commit,
        "seed": seed,
        "samples": 2,
        "budgets": [0, 5],
        "effort": 500,
        "tool_effort": 900,
        "temperature": 1,
        "window": 65536,
        "max_tokens": 65536,
        "sheet_sha256": dependence.digest(full),
        "intro": INTRO,
        "tasks": tasks,
    }
    freeze(root / "evaluation.json", cfg)
    return q, ss, cfg


async def one(name, sampler):
    root = OUT / name
    if (
        name == "dspy"
        and not (root / "calibration.json").exists()
        and not await dsp.author_questions(sampler, root, {"method": OUT.name})
    ):
        return
    cfg = design(name)
    if name != "dspy":
        note_ceiling.reuse_paired(name, root, cfg[0], cfg[1])
    await ev.run(name, sampler, folder=root, design=cfg, share_draws=name == "dspy")
    report(name)


def report(name):
    q, ss, cfg = design(name)
    root = OUT / name
    arr, defs, inv = ev.data_for_report(name, folder=root, design=(q, ss, cfg))
    pt, bs = stats.distribution(arr, defs, agreement.seed("paired-passages-ci", name))
    r = ev.drop_unused(stats.interval_report(pt, bs, PAIRS))
    c = r["conditions"]
    diff = r["contrasts"]["passages minus base"]
    r.update(
        tasks=len(q),
        inventory=inv,
        identical_placebo=sum(ss["shuffled"][k] == ss["passages"][k] for k in q),
        covered_by_notes=sum(bool(s) for s in ss["passages"].values()),
        beats_both=c["passages"]["E2"] > max(c["sheet"]["E2"], c["base"]["E2"]),
    )
    if name == "dspy":
        labels = [k.split("::")[0] for k in sorted(q)]
        mod = {}
        for m in sorted(set(labels)):
            mod[m] = {}
            for stay in (True, False):
                ix = [i for i, l in enumerate(labels) if (l == m) == stay]
                pts = {
                    a: stats.endpoints(x[ix].mean(axis=0)[None])[0]
                    for a, x in arr.items()
                }
                mod[m]["alone" if stay else "leave_out"] = {
                    "tasks": len(ix),
                    "E2": {a: float(x[0]) for a, x in pts.items()},
                    "gain": float(pts["passages"][0] - pts["base"][0]),
                }
        r["modules"] = mod
        r["advance"] = bool(
            r["beats_both"]
            and diff["E2"]["delta"] >= 3
            and diff["E2"]["task_95"][0] > 0
            and c["passages"]["E2"] > c["shuffled"]["E2"]
            and diff["k5_passed"]["delta"] >= -0.05
            and all(v["leave_out"]["gain"] >= 0 for v in mod.values())
        )
    write_json(root / "result.json", r)
    print(
        name,
        len(q),
        {a: round(x["E2"], 2) for a, x in c.items()},
        diff["E2"],
        flush=True,
    )
    return r


async def main(names, only):
    if only:
        for n in names:
            report(n)
    else:
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await pb.run_all([one(n, s) for n in names])
    if all((OUT / n / "result.json").is_file() for n in REPOS):
        results = {n: pool.read(OUT / n / "result.json") for n in REPOS}
        write_json(
            OUT / "analysis" / "decision.json",
            {
                "advance": all(r["beats_both"] for r in results.values())
                and results["dspy"]["advance"],
                "beats_both": {n: r["beats_both"] for n, r in results.items()},
                "dspy_primary": results["dspy"]["advance"],
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repos", nargs="+", choices=REPOS, default=REPOS)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    asyncio.run(main(args.repos, args.report_only))
