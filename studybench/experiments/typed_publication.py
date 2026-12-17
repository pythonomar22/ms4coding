"""Measure the same author inputs when the entire seven-function notebook is published."""

import asyncio

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement, rule_transfer, typed_transfer_report
from ..train import dependence
from . import typed_transfer as study
from .explanation_pool import parse_json
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/typed-behavior-publication-v1" / study.NAME


def design():
    qs, original, cfg = study.design()
    cases = study.inputs()
    keys = {(k, a) for k in cases for a in study.ARMS}
    notes = ledger(study.OUT / "notes.jsonl", ["function", "arm"], keys)
    if notes.keys() != keys:
        raise ValueError("Incomplete study notes")
    aids = {k: original[k] for k in ("base", "sheet")}
    lengths = {}
    for a in study.ARMS:
        entries = []
        lengths[a] = {}
        for k in sorted(cases, key=lambda k: agreement.seed("typed-notebook-order", k)):
            text = None
            for c in notes[k, a]["calls"]:
                parsed = parse_json(c["text"])
                if (
                    isinstance(parsed, dict)
                    and isinstance(parsed.get("note"), str)
                    and parsed["note"].strip()
                    and not c["usage"]["cut"]
                ):
                    text = parsed["note"].strip()
                    break
            if text is None:
                raise ValueError("No valid author text; matched publication impossible")
            lengths[a][k] = len(study.render.TOKENIZER.encode_ordinary(text))
            entries.append(k + "(" + ", ".join(cases[k]["fn"]["params"]) + ")\n" + text)
        aids[a] = "\n\n".join(entries)
    cfg = {
        **cfg,
        "publication": "first complete valid note per function, full text",
        "sheets": {k: dependence.digest(v) if v else None for k, v in aids.items()},
        "lengths": lengths,
    }
    freeze(OUT / "config.json", cfg)
    freeze(OUT / "notebooks.json", {a: aids[a] for a in study.ARMS})
    return qs, aids, cfg


async def main():
    exp = design()
    qs, aids, cfg = exp
    oldq, old_aids, oldcfg = study.design()
    for key in (
        "seed",
        "samples",
        "questions",
        "model",
        "final_effort",
        "source_revision",
        "budgets",
    ):
        if oldcfg[key] != cfg[key]:
            raise ValueError("New comparison does not match original")
    if oldq != qs:
        raise ValueError("Questions changed")
    keys = {
        (a, k, b, i)
        for a in aids
        for k in qs
        for b in cfg["budgets"]
        for i in range(cfg["samples"])
    }
    native = ledger(study.OUT / "episodes.jsonl", rule_transfer.FIELDS, keys)
    current = ledger(OUT / "episodes.jsonl", rule_transfer.FIELDS, keys)
    if native.keys() != keys:
        raise ValueError("Prior evaluation incomplete")
    reused = 0
    for key in sorted(keys):
        a = key[0]
        if aids[a] != old_aids[a]:
            continue
        r = {**native[key], "reused": "original identical context"}
        if key in current and current[key] != r:
            raise ValueError("Archived baseline differs on resume")
        if key not in current:
            agreement.append(OUT / "episodes.jsonl", r)
        reused += 1
    print(
        "Assignments",
        len(keys),
        "reused",
        reused,
        "new",
        len(keys) - reused,
        flush=True,
    )
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await rule_transfer.run(study.NAME, sampler, folder=OUT, experiment=exp)
    typed_transfer_report.report(OUT, exp)


if __name__ == "__main__":
    asyncio.run(main())
