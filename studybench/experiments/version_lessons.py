"""Verify two versions of the same ordinary behavior and let Inkling study the old observations."""

import asyncio
import json
from collections import defaultdict

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement
from ..train import dependence
from . import portable_behavior as portable
from . import predict_correct_study as study
from . import rehearsal_behavior as beh
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/version-sensitive-lessons-v1"
VERSIONS = ("original", "alternate")
WRITE = """Your team studied this version of a product by running some cases. Write a short, reusable lesson so a colleague can predict the specified observable result on different inputs. Use only the specification and the observed input/output pairs supplied. Where the data leave alternatives open, say so. Describe supported conditions, literal formatting and transformations. Aim for 120–180 tokens. Return a JSON object with a single string field lesson."""


def values(raw, index, path):
    leaves = [beh.schema_study.leaves(x[index]) for x in raw]
    vals = [v.get(tuple(path)) for v in leaves]
    if (
        all(tuple(path) in v for v in leaves)
        and len({beh.api.canon(v) for v in vals}) == 1
    ):
        return True, vals[0]
    return False, None


async def verify(n):
    folder = OUT / n
    folder.mkdir(parents=True, exist_ok=True)
    source = read(portable.OUT / n / "source.json")
    accepted = read(portable.OUT / n / "questions.json")
    qs = {k: source[k] for k, v in accepted.items() if v["stratum"] == "covered"}
    materials = study.materials(n)
    frame = beh.frame(n)[0]
    by_view = defaultdict(list)
    for k, v in qs.items():
        by_view[v["view"]].append(k)
    dest = folder / "native.jsonl"
    keys = {(tag,) for tag in by_view}
    previous = ledger(dest, ["view"], keys)

    async def one(tag):
        item, ids = materials[tag], sorted(by_view[tag])
        f, path = item["family"], item["path"]
        v = frame[f]
        demos = item["demos"]
        old = [x["input"] for x in demos]
        fresh = [x for k in ids for x in qs[k]["args"]]
        if {beh.api.canon(x) for x in fresh} & {beh.api.canon(x) for x in old}:
            raise ValueError("Future input leaked into study")
        inputs = old + fresh
        progs = (v["study_program"], v["record"]["reference"])
        w = v["w"]
        mutated = beh.changed_source(n, w)

        def execute(ver, p, cases):
            return (
                beh.original_outputs(n, p, cases)
                if ver == "original"
                else dependence.outputs_on(n, w["path"], mutated, p, cases)
            )

        builds = await run_all(
            [
                execute(ver, p, inputs[::-1] if rev else inputs)
                for ver in VERSIONS
                for p in progs
                for rev in (False, True)
            ]
        )
        result = {
            "view": tag,
            "family": f,
            "file": qs[ids[0]]["file"],
            "source_sha256": w["sha256"],
            "alternate_sha256": dependence.digest(mutated),
            "old": {},
            "questions": {},
        }
        if any(not isinstance(x, list) or len(x) != len(inputs) for x in builds):
            result["reason"] = "incomplete native replay"
        else:
            all_values = {}
            for i, ver in enumerate(VERSIONS):
                chunk = builds[4 * i : 4 * i + 4]
                raw = [x[::-1] if j % 2 else x for j, x in enumerate(chunk)]
                all_values[ver] = [values(raw, j, path) for j in range(len(inputs))]
            known = [x["value"] for x in demos] + [
                x for k in ids for x in qs[k]["outputs"]
            ]
            stable = [
                all(all_values[ver][j][0] for ver in VERSIONS)
                for j in range(len(inputs))
            ]
            if any(
                ok and beh.api.canon(x) != beh.api.canon(y)
                for (ok, x), y in zip(all_values["original"], known, strict=True)
            ):
                raise ValueError(
                    "Original labels differ from verified study or question"
                )
            if not all(stable[: len(old)]):
                result["reason"] = "unstable or missing old scalar"
            elif not any(
                beh.api.canon(all_values["original"][j][1])
                != beh.api.canon(all_values["alternate"][j][1])
                for j in range(len(old))
            ):
                result["reason"] = "old evidence shows no changed scalar"
            else:
                for ver in VERSIONS:
                    result["old"][ver] = [
                        {"input": x, "value": all_values[ver][j][1]}
                        for j, x in enumerate(old)
                    ]
                for i, k in enumerate(ids):
                    j = len(old) + 2 * i
                    if not all(stable[j : j + 2]):
                        continue
                    targets = {
                        ver: [x[1] for x in all_values[ver][j : j + 2]]
                        for ver in VERSIONS
                    }
                    changed = [
                        beh.api.canon(a) != beh.api.canon(b)
                        for a, b in zip(
                            targets["original"], targets["alternate"], strict=True
                        )
                    ]
                    if any(changed):
                        result["questions"][k] = {
                            "targets": targets,
                            "changed_slots": changed,
                        }
                result["reason"] = (
                    "eligible"
                    if result["questions"]
                    else "no stable changed assessment slot"
                )
        agreement.append(dest, result)

    await run_all([one(k) for (k,) in sorted(keys - previous.keys())])
    rows = ledger(dest, ["view"], keys)
    valid = [r for r in rows.values() if r["reason"] == "eligible"]
    result = {
        "views_attempted": len(rows),
        "eligible_views": len(valid),
        "operations": len({v["family"] for v in valid}),
        "files": len({v["file"] for v in valid}),
        "questions": sum(len(v["questions"]) for v in valid),
        "changed_slots": sum(
            sum(q["changed_slots"]) for v in valid for q in v["questions"].values()
        ),
        "reasons": {k[0]: r["reason"] for k, r in rows.items()},
    }
    result["eligible"] = result["operations"] >= 3 and result["files"] >= 3
    freeze(folder / "supply.json", result)
    print(n, {k: v for k, v in result.items() if k != "reasons"}, flush=True)
    return result["eligible"]


async def lessons(n, sampler):
    folder = OUT / n
    rows = {
        r["view"]: r
        for r in map(json.loads, (folder / "native.jsonl").read_text().splitlines())
        if r["reason"] == "eligible"
    }
    frame = beh.frame(n)[0]
    items = study.materials(n)
    dest = folder / "lessons.jsonl"
    fields = ["view", "version", "edition"]
    keys = {(k, ver, i) for k in rows for ver in VERSIONS for i in (0, 1)}
    prior = ledger(dest, fields, keys)

    async def one(k, ver, i):
        r = rows[k]
        msg = (
            WRITE
            + "\nWorkflow specification:\n"
            + frame[r["family"]]["record"]["task"]
            + "\nRequested observable property:\n"
            + beh.api.wire(items[k]["path"])
            + "\nOld observations:\n"
            + beh.api.wire(r["old"][ver])
        )
        result, attempts = "", []
        for trial in (0, 1):
            text, u = await completion(
                sampler,
                msg,
                agreement.seed("version-sensitive-lesson", n, k, i, trial),
                cap=6000 * (trial + 1),
                temperature=0.7,
            )
            attempts.append({"usage": u, "text": text})
            obj = parse_json(text)
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("lesson"), str)
                and obj["lesson"].strip()
                and not u["cut"]
            ):
                result = obj["lesson"].strip()
                break
        agreement.append(
            dest,
            {
                "view": k,
                "version": ver,
                "edition": i,
                "lesson": result or None,
                "attempts": attempts,
                "prompt_sha256": dependence.digest(msg),
            },
        )

    await run_all([one(*key) for key in sorted(keys - prior.keys())])
    saved = ledger(dest, fields, keys)
    freeze(
        folder / "study.json",
        {
            "pages": len(saved),
            "published": sum(bool(v["lesson"]) for v in saved.values()),
            "input": sum(
                a["usage"]["input"] for v in saved.values() for a in v["attempts"]
            ),
            "output": sum(
                a["usage"]["output"] for v in saved.values() for a in v["attempts"]
            ),
        },
    )


async def main():
    eligible = await run_all([verify(n) for n in agreement.REPOS])
    freeze(OUT / "analysis/supply.json", {"advance": all(eligible)})
    if all(eligible):
        load_dotenv(ROOT / ".env")
        s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        await run_all([lessons(n, s) for n in agreement.REPOS])


if __name__ == "__main__":
    asyncio.run(main())
