"""Write paired active and passive lessons and collect unseen, execution-verified questions."""

import asyncio
import json
from collections import Counter

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from ..run import write_json
from . import agreement, behavioral_teacher, rule_transfer
from ..train import data, dependence, render
from . import rehearsal_behavior as beh
from .explanation_pool import completion, parse_json
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/predict-correct-lessons-v1"
EDITIONS = (0, 1)
KINDS = ("active", "passive")
TASK = "This is a study session on an ordinary repository operation. The source and working program describe the environment. Study the behavior at the specified output path."
FIRST = {
    "active": "For every numbered old input, predict the exact JSON scalar at the requested output path, in order. Return a JSON object with predictions, an array of those scalar values.",
    "passive": "Outline the relevant steps and conditions that determine this output across the supplied inputs. Leave out predictions of the individual numbered values. Return a JSON object with outline, a string.",
}
SECOND = "The actual old observations are now supplied. Write a standalone lesson that lets a colleague predict new inputs for this workflow and output path without seeing the code or the old examples. Explain reusable conditions, transformations and precise literal output formats where supported. Correct earlier misconceptions. Aim for 150 tokens; use complete sentences. Return JSON with one string field lesson."


def family_path(family, path):
    return beh.api.wire([family, path])


def materials(n):
    root = behavioral_teacher.OUT / n
    bank = beh.frame(n)[0]
    raw = [
        json.loads(s) for s in (root / "demonstrations.jsonl").read_text().splitlines()
    ]
    materials = {}
    for r in raw:
        k = r["task"]
        v = bank[k]
        program = v["study_program"]
        source = data.source_block(n, v["t"].defs)
        for path, demos in zip(r["paths"], r["by_question"], strict=True):
            tag = family_path(k, path)
            item = {
                "family": k,
                "path": path,
                "demos": demos,
                "context": TASK
                + "\nWorkflow:\n"
                + v["record"]["task"]
                + "\nVerified program:\n"
                + program
                + "\nProduction definitions:\n"
                + source
                + "\nOutput path: "
                + beh.api.wire(path),
            }
            if tag in materials and materials[tag] != item:
                raise ValueError("Mismatched views of one output path")
            materials[tag] = item
    return dict(sorted(materials.items()))


def token_cost(text):
    return len(render.TOKENIZER.encode_ordinary(text))


async def study(n, s, items, *, folder=None, kinds=KINDS, editions=EDITIONS):
    folder = folder or OUT / n
    folder.mkdir(parents=True, exist_ok=True)
    freeze(
        folder / "study-config.json",
        {
            "model": MODEL,
            "corpus": n,
            "input_fingerprints": {
                k: dependence.digest(beh.api.wire(v)) for k, v in items.items()
            },
            "first": {a: FIRST[a] for a in kinds},
            "second": SECOND,
            "editions": list(editions),
        },
    )
    firstfile = folder / "initial.jsonl"
    lessonfile = folder / "lessons.jsonl"
    fields = ["view", "kind", "edition"]
    keys = {(k, a, i) for k in items for a in kinds for i in editions}
    old = ledger(firstfile, fields, keys)
    complete = ledger(lessonfile, fields, keys)

    async def one(k, a, i):
        v = items[k]
        key = (k, a, i)
        ids = [x["input"] for x in v["demos"]]
        msg = (
            v["context"]
            + "\nUnlabeled inputs, in order:\n"
            + beh.api.wire(ids)
            + "\n"
            + FIRST[a]
        )
        info = dict(zip(fields, key, strict=True))
        if key in old:
            first = old[key]
            if first["prompt_sha256"] != dependence.digest(msg):
                raise ValueError("Initial study prompt changed")
        else:
            txt, u = await completion(
                s,
                msg,
                agreement.seed("behavior-lesson-first", n, k, i, a),
                cap=4500,
                temperature=0.7,
            )
            first = {
                **info,
                "prompt_sha256": dependence.digest(msg),
                "text": txt,
                "usage": u,
            }
            agreement.append(firstfile, first)
        obj = parse_json(first["text"]) if not first["usage"]["cut"] else None
        obj = obj if isinstance(obj, dict) else {}
        hits = None
        if a == "active":
            preds = obj.get("predictions")
            valid = (
                isinstance(preds, list)
                and len(preds) == len(ids)
                and all(v is None or type(v) in (str, float, int, bool) for v in preds)
            )
            scratch = (
                beh.api.wire(preds)
                if valid
                else "(No complete initial prediction grid.)"
            )
            if valid:
                hits = [
                    rule_transfer.match(p, d["value"])
                    for p, d in zip(preds, v["demos"], strict=True)
                ]
                scratch += "\nExact matches, in order: " + beh.api.wire(hits)
        else:
            draft = obj.get("outline")
            valid = isinstance(draft, str) and bool(draft.strip())
            scratch = draft if valid else "(No complete initial outline.)"
        full = (
            v["context"]
            + "\nEarlier work:\n"
            + scratch
            + "\nVerified old observations:\n"
            + beh.api.wire(v["demos"])
            + "\n"
            + SECOND
        )
        if key in complete:
            if complete[key]["prompt_sha256"] != dependence.digest(full):
                raise ValueError("Lesson prompt changed")
            return
        attempts = []
        lesson = None
        for j in range(2):
            txt, u = await completion(
                s,
                full
                + (
                    ""
                    if not j
                    else "\nReturn a single JSON object with lesson containing the complete entry."
                ),
                agreement.seed("behavior-lesson-write", n, k, i, a, j),
                cap=3500,
                temperature=0.7,
            )
            attempts.append({"text": txt, "usage": u})
            result = parse_json(txt) if not u["cut"] else None
            if (
                isinstance(result, dict)
                and isinstance(result.get("lesson"), str)
                and result["lesson"].strip()
            ):
                lesson = result["lesson"].strip()
                break
        agreement.append(
            lessonfile,
            {
                **info,
                "initial_valid": valid,
                "initial_hits": hits,
                "initial_usage": first["usage"],
                "prompt_sha256": dependence.digest(full),
                "attempts": attempts,
                "lesson": lesson,
                "lesson_tokens": token_cost(lesson) if lesson else 0,
            },
        )

    await run_all([one(*key) for key in sorted(keys)])
    records = ledger(lessonfile, fields, keys)
    if records.keys() != keys:
        raise ValueError("Incomplete lesson study")
    summary = {}
    for a in kinds:
        group = [v for (k, kind, i), v in records.items() if kind == a]
        usage = [
            u
            for v in group
            for u in [v["initial_usage"], *[t["usage"] for t in v["attempts"]]]
        ]
        hits = [x for v in group for x in (v["initial_hits"] or [])]
        summary[a] = {
            "lessons": len(group),
            "published": sum(bool(v["lesson"]) for v in group),
            "initial_valid": sum(v["initial_valid"] for v in group),
            "predicted": len(hits),
            "correct": sum(hits),
            "lesson_tokens": [v["lesson_tokens"] for v in group],
            "study_usage": {
                key: sum(t[key] for t in usage) for key in ("input", "output", "cut")
            },
        }
    freeze(folder / "study-summary.json", summary)
    print(
        n,
        "wrote lessons",
        [(a, r["published"]) for a, r in summary.items()],
        flush=True,
    )


async def assess_supply(n, s, items):
    folder = OUT / n
    folder.mkdir(parents=True, exist_ok=True)
    cases = beh.frame(n)[0]
    oldnative = ledger(beh.OUT / n / "native.jsonl", ["task"], {(k,) for k in cases})
    tasks = sorted({v["family"] for v in items.values()})
    prompts = {
        k: beh.AUTHOR
        + "\nWorkflow:\n"
        + cases[k]["record"]["task"]
        + "\nInput shapes only:\n"
        + beh.api.wire(cases[k]["record"]["cases"][:6])
        for k in tasks
    }
    keys = {(k, i) for k in tasks for i in range(4)}
    p = folder / "input-proposals.jsonl"
    old = ledger(p, ["task", "edition"], keys)

    async def generate(k, i):
        txt, u = await completion(
            s,
            prompts[k],
            agreement.seed("new-behavior-lesson-inputs", n, k, i),
            cap=5200,
            temperature=0.8,
        )
        agreement.append(
            p,
            {
                "task": k,
                "edition": i,
                "text": txt,
                "usage": u,
                "prompt_sha256": dependence.digest(prompts[k]),
            },
        )

    await run_all([generate(*key) for key in sorted(keys - old.keys())])
    generated = ledger(p, ["task", "edition"], keys)
    if generated.keys() != keys or any(
        v["prompt_sha256"] != dependence.digest(prompts[k])
        for (k, _), v in generated.items()
    ):
        raise ValueError("Missing or changed independent input authoring")
    pf = folder / "new-native.jsonl"
    taskkeys = {(k,) for k in tasks}
    prior = ledger(pf, ["task"], taskkeys)

    async def one(k):
        v = cases[k]
        rec = v["record"]
        blocked = {beh.api.canon(x) for x in rec["cases"]}
        blocked.update(
            beh.api.canon(x)
            for z in oldnative[k,]["confirmed_pairs"]
            for x in z["args"]
        )
        inputs = {}
        for i in range(4):
            t = generated[k, i]
            if not t["usage"]["cut"]:
                for x in beh.data_values(parse_json(t["text"]), blocked):
                    inputs.setdefault(beh.api.canon(x), x)
        fresh = list(inputs.values())
        rows = []
        issues = {}
        if fresh:
            pr = (rec["reference"], v["study_program"])
            outputs = await run_all(
                [beh.original_outputs(n, p, fresh) for p in pr]
                + [beh.original_outputs(n, p, fresh[::-1]) for p in pr]
                + [
                    dependence.outputs_on(
                        n, v["w"]["path"], beh.changed_source(n, v["w"]), p, fresh
                    )
                    for p in pr
                ]
            )
            rows, issues = beh.checked(outputs, fresh)
        r = {}
        used = set()
        for t, item in items.items():
            if item["family"] != k:
                continue
            target = tuple(item["path"])
            relevant = [
                {**row, "stable": {target: row["stable"][target]}}
                for row in rows
                if target in row["stable"] and beh.api.canon(row["input"]) not in used
            ]
            pairs = beh.select(n, "prospective-lesson|" + k, relevant)
            used.update(beh.api.canon(x) for z in pairs for x in z["args"])
            r[t] = pairs
        agreement.append(
            pf,
            {
                "task": k,
                "pairs": r,
                "unique_inputs": len(inputs),
                "native_rows": len(rows),
                "issues": issues,
                "proposal_digests": [
                    dependence.digest(generated[k, i]["text"]) for i in range(4)
                ],
            },
        )

    await run_all([one(k) for k in tasks if (k,) not in prior])
    out = ledger(pf, ["task"], taskkeys)
    if out.keys() != taskkeys or any(
        v["proposal_digests"]
        != [dependence.digest(generated[k, i]["text"]) for i in range(4)]
        for (k,), v in out.items()
    ):
        raise ValueError("Incomplete fresh exposure")
    qs = {}
    for (k,), record in sorted(out.items()):
        for tag, pairs in record["pairs"].items():
            seen = {beh.api.canon(x["value"]) for x in items[tag]["demos"]}
            for i, pair in enumerate(pairs):
                key = k + "#" + dependence.digest(tag)[:10] + "#" + str(i)
                qs[key] = {
                    **beh.problem(k, cases[k], pair),
                    "view": tag,
                    "seen_values": [beh.api.canon(x) in seen for x in pair["outputs"]],
                }
    freeze(folder / "questions.json", qs)
    good = len({v["family"] for v in qs.values()})
    files = len({v["file"] for v in qs.values()})
    summary = {
        "attempted": len(tasks),
        "enrolled": good,
        "files": files,
        "questions": len(qs),
        "fresh_inputs": sum(v["unique_inputs"] for v in out.values()),
        "native_rows": sum(v["native_rows"] for v in out.values()),
        "eligible": good >= 4 and files >= 3,
        "label_overlap": dict(
            Counter(str(v) for q in qs.values() for v in q["seen_values"])
        ),
    }
    freeze(folder / "supply.json", summary)
    print(n, "prospective input supply", summary, flush=True)
    return summary["eligible"]


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    items = {n: materials(n) for n in agreement.REPOS}
    results = await run_all(
        [study(n, s, items[n]) for n in items]
        + [assess_supply(n, s, items[n]) for n in items]
    )
    write_json(OUT / "analysis/supply.json", {"advance": all(results[len(items) :])})


if __name__ == "__main__":
    asyncio.run(main())
