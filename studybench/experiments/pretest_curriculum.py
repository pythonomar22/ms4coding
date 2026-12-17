"""Enroll a file-balanced, training-only curriculum and independently verify new outcome pairs."""

import asyncio
import json
from collections import Counter, defaultdict

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from . import agreement
from ..train import data, dependence
from . import predict_correct_study as study
from . import rehearsal_behavior as beh
from .explanation_pool import completion, parse_json
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/pretest-study-curriculum-v1"
FEATURES = {
    "commerce": (
        "examples/retail/api/",
        "examples/travel/api/",
        "examples/entertainment/api/",
        "examples/demo_common/merchant_fixtures.py",
        "commerce-common/commerce_common/presentation.py",
        "merchant-agent/core/merchant_agent/enrichment.py",
        "shopping-agent/core/shopping_agent/enrichment.py",
    ),
    "openbot": (
        "server/src/routines/",
        "server/src/people/store.ts",
        "shared/user-content.ts",
        "server/src/channels/summary.ts",
        "server/src/channels/text.ts",
        "server/src/channels/attachment-parts.ts",
        "server/src/channels/attachment-mime.ts",
        "server/src/voice/sessions.ts",
    ),
}


def select(n):
    frame = beh.frame(n)[0]
    reserved = defaultdict(list)
    for k in {v["family"] for v in study.materials(n).values()}:
        for d in frame[k]["t"].defs:
            reserved[d["path"]].append((d["start"], d["end"]))
    train, _ = data.grouped_split(data.tasks(n))
    choices = defaultdict(list)
    for t in train:
        d = t.defs[0]
        p = d["path"]
        if (
            t.id.startswith("probe:")
            and p.startswith(FEATURES[n])
            and "/tests/" not in p
            and p.split("/")[-1] not in ("main.py", "__init__.py")
            and not any(
                x in (p + " " + d["qual"]).lower()
                for x in (
                    "credential",
                    "auth_header",
                    "permissions",
                    "provenance",
                    "guardrail",
                    "sanitize",
                    "token_secret",
                    "host_access",
                )
            )
            and not any(d["start"] <= hi and lo <= d["end"] for lo, hi in reserved[p])
        ):
            choices[d["id"]].append(t)
    byfile = defaultdict(list)
    for group in choices.values():
        t = min(
            group,
            key=lambda t: (
                agreement.seed("pretest-curriculum-contract", n, t.id),
                t.id,
            ),
        )
        byfile[t.defs[0]["path"]].append(t)
    paths = sorted(
        byfile, key=lambda p: (agreement.seed("pretest-curriculum-file", n, p), p)
    )
    for p in paths:
        byfile[p].sort(
            key=lambda t: (
                agreement.seed("pretest-curriculum-def", n, t.defs[0]["id"]),
                t.id,
            )
        )
    tasks = [byfile[p][i] for i in range(3) for p in paths if len(byfile[p]) > i][:20]
    freeze(
        OUT / n / "curriculum.json",
        {
            "commit": CODEBASES[n].commit,
            "available_definitions": len(choices),
            "available_files": len(byfile),
            "tasks": {
                t.id: {"path": t.defs[0]["path"], "definition": t.defs[0]["id"]}
                for t in tasks
            },
            "excluded_old_intervals": {
                p: sorted([list(v) for v in vs]) for p, vs in reserved.items() if vs
            },
        },
    )
    return {t.id: t for t in tasks}


def stable(inputs, first, reverse, mutated):
    if any(
        not isinstance(rows, list) or len(rows) != len(inputs)
        for rows in (first, reverse, mutated)
    ):
        return []
    result = []
    for x, y, again, m in zip(inputs, first, reversed(reverse), mutated, strict=True):
        if not all(beh.clean(s) for s in (y, again, m)) or beh.api.canon(
            y
        ) != beh.api.canon(again):
            continue
        vals, alt = map(beh.schema_study.leaves, (y, m))
        result.append(
            {
                "input": x,
                "stable": vals,
                "changed": {
                    p
                    for p in vals.keys() & alt.keys()
                    if beh.api.canon(vals[p]) != beh.api.canon(alt[p])
                },
                "copied": {
                    beh.api.canon(v) for v in beh.schema_study.leaves(x).values()
                },
            }
        )
    return result


def lesson_cases(n, k, rows):
    paths = {p for r in rows for p in r["changed"]}
    usable = {}
    for path in paths:
        records = {beh.api.canon(r["input"]): r for r in rows if path in r["stable"]}
        if (
            len(records) < 4
            or len({beh.api.canon(r["stable"][path]) for r in records.values()}) < 2
        ):
            continue
        if not any(
            beh.api.canon(r["stable"][path]) not in r["copied"]
            for r in records.values()
        ):
            continue
        usable[path] = records
    if not usable:
        return None
    path = min(
        usable,
        key=lambda p: (
            agreement.seed("pretest-curriculum-property", n, k, beh.api.canon(p)),
            beh.api.canon(p),
        ),
    )
    records = usable[path]
    order = sorted(
        records,
        key=lambda x: (agreement.seed("pretest-curriculum-old-cases", n, k, x), x),
    )
    old = [
        {"input": records[key]["input"], "value": records[key]["stable"][path]}
        for key in order
    ]
    return {
        "path": list(path),
        "old": old,
        "pretest_cases": old[:2],
        "study_examples": old[:6],
    }


async def supply(n, s):
    folder = OUT / n
    ts = select(n)
    records = {
        r["id"]: r
        for r in map(
            json.loads,
            beh.CORPORA[n].out("contracts", "prompts.jsonl").read_text().splitlines(),
        )
        if r["id"] in ts
    }
    keys = {(k,) for k in ts}
    archive = folder / "native-old.jsonl"
    prior = ledger(archive, ["task"], keys)

    async def calibrate(k):
        t, r = ts[k], records[k]
        ref, inputs = r["reference"], r["cases"]
        w = await dependence.calibrate(t, ref)
        enrollment = None
        reason = w["status"]
        if reason == "calibrated":
            m = beh.changed_source(n, w)
            first, reverse, mut = await run_all(
                [
                    beh.original_outputs(n, ref, inputs),
                    beh.original_outputs(n, ref, inputs[::-1]),
                    dependence.outputs_on(n, w["path"], m, ref, inputs),
                ]
            )
            if first is not None and beh.api.canon(first) == beh.api.canon(
                r["outputs"]
            ):
                enrollment = lesson_cases(n, k, stable(inputs, first, reverse, mut))
                reason = (
                    "has_study_cases" if enrollment else "no_variable_stable_property"
                )
            else:
                reason = "reference_mismatch_all_cases"
        agreement.append(
            archive,
            {"task": k, "witness": w, "enrollment": enrollment, "reason": reason},
        )

    await run_all([calibrate(k) for (k,) in sorted(keys - prior.keys())])
    olds = ledger(archive, ["task"], keys)
    eligible = {k for (k,), r in olds.items() if r["enrollment"]}
    print(n, "old supply", len(eligible), "/", len(ts), flush=True)
    prompt_file = folder / "new-input-authors.jsonl"
    expected = {(k, i) for k in eligible for i in (0, 1)}
    already = ledger(prompt_file, ["task", "edition"], expected)

    async def author(k, i):
        r = records[k]
        msg = (
            beh.AUTHOR
            + "\nWorkflow:\n"
            + r["task"]
            + "\nOld input examples, without their outputs:\n"
            + beh.api.wire(r["cases"][:6])
        )
        txt, usage = await completion(
            s,
            msg,
            agreement.seed("pretest-curriculum-inputs", n, k, i),
            cap=6000,
            temperature=0.8,
        )
        agreement.append(
            prompt_file,
            {
                "task": k,
                "edition": i,
                "text": txt,
                "usage": usage,
                "prompt_sha256": dependence.digest(msg),
            },
        )

    await run_all([author(*x) for x in sorted(expected - already.keys())])
    proposed = ledger(prompt_file, ["task", "edition"], expected)
    newfile = folder / "native-new.jsonl"
    need = {(k,) for k in eligible}
    old = ledger(newfile, ["task"], need)

    async def fresh(k):
        r, o = records[k], olds[k,]
        old_inputs = {beh.api.canon(x) for x in r["cases"]}
        available = {}
        for i in (0, 1):
            y = proposed[k, i]
            if not y["usage"]["cut"]:
                for x in beh.data_values(parse_json(y["text"]), old_inputs):
                    available.setdefault(beh.api.canon(x), x)
        xs = list(available.values())
        path = tuple(o["enrollment"]["path"])
        pairs = []
        if xs:
            ref, w = r["reference"], o["witness"]
            first, back, mut = await run_all(
                [
                    beh.original_outputs(n, ref, xs),
                    beh.original_outputs(n, ref, xs[::-1]),
                    dependence.outputs_on(
                        n, w["path"], beh.changed_source(n, w), ref, xs
                    ),
                ]
            )
            valid = stable(xs, first, back, mut)
            for row in valid:
                row["stable"] = (
                    {path: row["stable"][path]} if path in row["stable"] else {}
                )
                row["changed"] &= {path}
            pairs = beh.select(n, k, valid)[:1]
        agreement.append(
            newfile,
            {"task": k, "fresh_inputs": len(xs), "pair": pairs[0] if pairs else None},
        )

    await run_all([fresh(k) for (k,) in sorted(need - old.keys())])
    new = ledger(newfile, ["task"], need)
    items = {}
    for (k,), r in new.items():
        if r["pair"]:
            t = ts[k]
            items[k] = {
                "family": t.defs[0]["id"],
                "file": t.defs[0]["path"],
                "spec": records[k]["task"],
                "defs": t.defs,
                **olds[k,]["enrollment"],
                "assessment": r["pair"],
            }
    freeze(folder / "items.json", items)
    out = {
        "attempted": len(ts),
        "old_verified": len(eligible),
        "enrolled": len(items),
        "files": len({x["file"] for x in items.values()}),
        "new_inputs": sum(r["fresh_inputs"] for r in new.values()),
        "old_supply_reasons": dict(Counter(x["reason"] for x in olds.values())),
    }
    out["eligible"] = out["enrolled"] >= 6 and out["files"] >= 4
    freeze(folder / "supply.json", out)
    print(n, out, flush=True)
    return out["eligible"]


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    ok = await run_all([supply(n, s) for n in agreement.REPOS])
    freeze(OUT / "analysis/supply.json", {"advance": all(ok)})


if __name__ == "__main__":
    asyncio.run(main())
