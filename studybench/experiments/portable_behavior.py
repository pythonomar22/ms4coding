"""Prepare everyday outcome questions where the answerer must find any applicable lesson."""

import asyncio
import json
from collections import Counter, defaultdict

import tinker
from dotenv import load_dotenv

from ..config import MODEL, ROOT
from . import agreement
from ..train import data, dependence
from . import predict_correct_study as study
from . import rehearsal_behavior as beh
from .explanation_pool import completion, parse_json, read
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/portable-behavior-notebook-v1"
FILES = {
    "commerce": {
        "commerce-common/commerce_common/presentation.py",
        "commerce-common/commerce_common/grounding.py",
        "shopping-agent/core/shopping_agent/grounding.py",
        "examples/demo_common/memory.py",
        "examples/travel/api/mock_travel.py",
    },
    "openbot": {
        "shared/user-content.ts",
        "server/src/voice/routes.ts",
        "server/src/channels/routes.ts",
        "server/src/computer/page-frames.ts",
    },
}
WRITE = """Rewrite this workflow as an independent user's ordinary question about one specific observable result for each record they will supply. The records and requested response format will be appended automatically. Preserve every setup detail necessary for the requested output, and explain the meaning of the inputs. Ask for exactly the specified observable value in ordinary language. The original interface sometimes returns bound strings, booleans, or null; preserve those needs without giving away the answer. Preserve the meaning of a named field, list position or whole scalar. Omit instructions to write a program or use any tools. Omit unrelated output fields and long illustrative cases. Do not add filenames, symbols, formulas, examples, conditions or hints beyond the original request. Use plain natural prose. Return JSON with one string 'question'."""
REVIEW = """Review a proposed user question against the original workflow, the requested output property and the fact that two concrete input records will be supplied separately. Verify that it identifies the same operation and its setup, the same meanings of the inputs, and exactly the same observable result including any required formatting. Reject any added outcome, unsupported assumption, new identifying name, implementation hint, or instruction to write code. Concise restatements of facts already available in the workflow are allowed. Return one JSON object with boolean fields same_operation, same_inputs, same_value, clean and a brief reason."""
FLAGS = ("same_operation", "same_inputs", "same_value", "clean")


def covered(n):
    frame = beh.frame(n)[0]
    frozen = read(study.OUT / n / "questions.json")
    natives = {
        x["task"]: x
        for x in map(
            json.loads, (study.OUT / n / "new-native.jsonl").read_text().splitlines()
        )
    }
    ref = {}
    for k, v in frozen.items():
        family, tag = v["family"], v["view"]
        pair = natives[family]["pairs"][tag][int(k.rsplit("#", 1)[1])]
        if v["expected"] != pair["outputs"]:
            raise ValueError("Frozen input pair changed")
        ref[k] = {
            "family": family,
            "file": v["file"],
            "view": tag,
            "stratum": "covered",
            "spec": frame[family]["record"]["task"],
            **pair,
        }
    producers = {x["family"] for x in study.materials(n).values()}
    blocked = {d["path"] for k in producers for d in frame[k]["t"].defs}
    return ref, blocked


async def uncovered(n, blocked):
    folder = OUT / n
    candidates = {}
    for w in map(
        json.loads,
        (ROOT / "runs/validate/witness-v1-challenge" / n / "witnesses.jsonl")
        .read_text()
        .splitlines(),
    ):
        if (
            w["status"] == "calibrated"
            and w["task"].startswith("probe:")
            and w["path"] in FILES[n] - blocked
        ):
            candidates[w["task"]] = w
    ts = {
        t.id: t
        for t in data.tasks(n)
        if t.id in candidates and not any(d["path"] in blocked for d in t.defs)
    }
    records = {
        r["id"]: r
        for r in map(
            json.loads,
            beh.CORPORA[n].out("contracts", "prompts.jsonl").read_text().splitlines(),
        )
        if r["id"] in ts
    }
    cells = {(k,) for k in ts}
    dest = folder / "uncovered-native.jsonl"
    prior = ledger(dest, ["task"], cells)

    async def one(k):
        t, w, rec = ts[k], candidates[k], records[k]
        prog, inputs = rec["reference"], t.hidden
        m = beh.changed_source(n, w)
        forward, backward, changed = await run_all(
            [
                beh.original_outputs(n, prog, inputs),
                beh.original_outputs(n, prog, inputs[::-1]),
                dependence.outputs_on(n, w["path"], m, prog, inputs),
            ]
        )
        pairs = []
        error = None
        if (
            not isinstance(backward, list)
            or forward != t.expected
            or backward[::-1] != forward
            or changed != w["outputs"]
        ):
            error = "replay mismatch"
        else:
            rows = []
            for inp, a, b in zip(inputs, forward, changed, strict=True):
                if not beh.clean(a) or not beh.clean(b):
                    continue
                vals, other = map(beh.schema_study.leaves, (a, b))
                rows.append(
                    {
                        "input": inp,
                        "stable": vals,
                        "changed": {
                            p
                            for p in vals.keys() & other.keys()
                            if beh.api.canon(vals[p]) != beh.api.canon(other[p])
                        },
                        "copied": {
                            beh.api.canon(z)
                            for z in beh.schema_study.leaves(inp).values()
                        },
                    }
                )
            pairs = beh.select(n, k, rows)[:1]
        agreement.append(
            dest, {"task": k, "file": w["path"], "pairs": pairs, "error": error}
        )

    await run_all([one(k) for (k,) in sorted(cells - prior.keys())])
    results = ledger(dest, ["task"], cells)
    picked, count = {}, Counter()
    for k in sorted(
        ts, key=lambda k: (agreement.seed("portable-native-features", n, k), k)
    ):
        row = results[k,]
        if row["pairs"] and count[row["file"]] < 2:
            pair = row["pairs"][0]
            count[row["file"]] += 1
            picked["uncovered-" + k] = {
                "family": k,
                "file": row["file"],
                "view": study.family_path(k, pair["path"]),
                "stratum": "uncovered",
                "spec": records[k]["task"],
                **pair,
            }
    return picked


async def wordings(n, sampler, folder, views):
    expected = {(k, i) for k in views for i in (0, 1)}
    path = folder / "wordings.jsonl"
    saved = ledger(path, ["view", "draft"], expected)

    async def author(k, i):
        v = views[k]
        context = (
            "\n\nOriginal workflow:\n"
            + v["spec"]
            + "\nRequested output property (JSON path; empty means entire scalar): "
            + beh.api.wire(v["path"])
        )
        draft, u = await completion(
            sampler,
            WRITE + context,
            agreement.seed("portable-phrasing", n, k, i),
            cap=4700,
            temperature=0.7,
        )
        obj = parse_json(draft)
        question = obj.get("question", "") if isinstance(obj, dict) else ""
        valid = (
            isinstance(question, str)
            and 35 <= len(question.strip()) <= 3000
            and not u["cut"]
        )
        reviews = []
        if valid:
            msg = REVIEW + context + "\nProposed question:\n" + question
            for txt, usage in await run_all(
                [
                    completion(
                        sampler,
                        msg,
                        agreement.seed("portable-meaning-check", n, k, i, j),
                        cap=3500,
                        temperature=0.6,
                    )
                    for j in (0, 1)
                ]
            ):
                out = parse_json(txt)
                reviews.append(
                    {
                        "valid": isinstance(out, dict)
                        and all(out.get(f) is True for f in FLAGS)
                        and not usage["cut"],
                        "output": out,
                        "usage": usage,
                    }
                )
        agreement.append(
            path,
            {
                "view": k,
                "draft": i,
                "question": question,
                "usage": u,
                "reviews": reviews,
                "accepted": valid
                and len(reviews) == 2
                and all(r["valid"] for r in reviews),
                "prompt_sha256": dependence.digest(WRITE + context),
            },
        )

    await run_all([author(*key) for key in sorted(expected - saved.keys())])
    saved = ledger(path, ["view", "draft"], expected)
    return {
        k: next(
            (saved[k, i]["question"] for i in (0, 1) if saved[k, i]["accepted"]), None
        )
        for k in views
    }


async def prepare(n, sampler):
    folder = OUT / n
    folder.mkdir(parents=True, exist_ok=True)
    source, blocked = covered(n)
    source.update(await uncovered(n, blocked))
    freeze(folder / "source.json", source)
    views = {v["view"]: v for v in source.values()}
    texts = await wordings(n, sampler, folder, views)
    q = {}
    for key, v in source.items():
        text = texts[v["view"]]
        if text:
            q[key] = {k: v[k] for k in ("family", "file", "stratum", "view")}
            q[key].update(
                expected=v["outputs"],
                question=text.strip()
                + "\n\nFor the two inputs below, return only a JSON array containing the two scalar results in input order.\n"
                + "\n".join(
                    f"Input {i}: {beh.api.wire(x)}" for i, x in enumerate(v["args"], 1)
                ),
            )
    freeze(folder / "questions.json", q)
    groups = defaultdict(dict)
    for g, needed, files in (("covered", 4, 3), ("uncovered", 3, 2)):
        rows = [x for x in q.values() if x["stratum"] == g]
        groups[g] = {
            "questions": len(rows),
            "operations": len({x["family"] for x in rows}),
            "files": len({x["file"] for x in rows}),
        }
        groups[g]["eligible"] = (
            groups[g]["operations"] >= needed and groups[g]["files"] >= files
        )
    freeze(folder / "supply.json", groups)
    print(n, dict(groups), flush=True)
    return all(v["eligible"] for v in groups.values())


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    ok = await run_all([prepare(n, s) for n in agreement.REPOS])
    freeze(OUT / "analysis/supply.json", {"advance": all(ok)})


if __name__ == "__main__":
    asyncio.run(main())
