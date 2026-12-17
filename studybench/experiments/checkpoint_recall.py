"""Build source-checked minimal pairs and measure order-balanced factual recall in frozen weights."""

import argparse
import asyncio
import json
import math

import numpy as np
import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement, worked
from ..train import dependence, render
from . import checkpoint_explanation as ck
from . import closed_transfer as original
from . import explanation_pool as pool
from . import paired_behavior as pb
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/checkpoint-recall-v1"
POLICIES = ("base", "own", "swap", "source", "options")
AUTHOR = """Design one factual minimal pair about the ordinary behavior asked about. Produce a self-contained sentence with exactly one _____ gap, plus a true fill and a plausible but false fill. Identify the public operation and all relevant conditions. If one method or domain record needs to be distinguished from a similar one, give enough context, including its public name if necessary. Avoid copying the chosen answer into the question. Changing only the fill must make the other statement false. The two fills must be grammatically interchangeable, similar in length and at most eight words each. Avoid true/false labels. Question-writing metadata, the word 'source', and grading directions do not belong in the sentence. Evidence is the authority; correct any assumption in the original draft that contradicts the public code. Return JSON with stem, true_fill, false_fill, and quote (a short exact substring of source supporting the true fill)."""
REVIEW = """Independently check a fill-in-the-blank behavioral minimal pair. Is the stem self-contained and precise enough to identify the operation and input? Does the public source support the designated true completed sentence and contradict the other, without relying on unstated defaults or data? Do both fills fit grammatically, with no giveaway? If a helper decides the answer and its result is unknown, reject the pair. Return JSON booleans specific, supported, contradicted, parallel, neutral and one short reason."""
COMPARE = """Select the fill that makes the statement accurate for this repository. Answer with exactly A or B. Use the implementation's actual behavior."""


def sources(n):
    q, _, config = original.design(n, "own")
    nodes = graph.load(n)["nodes"]
    result = {}
    for k, v in sorted(q.items()):
        node = nodes[v["definition"]]
        file = (CORPORA[n].repo / node["path"]).read_text().splitlines()
        src = "\n".join(file[node["start"] - 1 : node["end"]])
        result[k] = {
            "definition": v["definition"],
            "cohort": config["tasks"][k]["cohort"],
            "path": node["path"],
            "qual": node["qual"],
            "source": src,
            "source_sha256": dependence.digest(src),
            "question": v["question"],
            "claims": [c["statement"] for c in v["rubric"]],
        }
    return result


def conform(v, s):
    if not isinstance(v, dict) or any(
        not isinstance(v.get(k), str) or not v[k].strip()
        for k in ("stem", "true_fill", "false_fill", "quote")
    ):
        return False
    a, b = v["true_fill"].strip(), v["false_fill"].strip()
    return (
        v["stem"].count("_____") == 1
        and len(v["stem"]) < 900
        and a.casefold() != b.casefold()
        and max(len(a.split()), len(b.split())) <= 8
        and abs(len(a.split()) - len(b.split())) <= 4
        and 4 <= len(v["quote"]) <= 500
        and v["quote"] in s["source"]
    )


async def author(n, sampler):
    root = OUT / n
    src = sources(n)
    freeze(
        root / "config.json",
        {
            "model": MODEL,
            "author": AUTHOR,
            "review": REVIEW,
            "native_instruction": COMPARE,
            "sources": {
                k: {
                    "definition": v["definition"],
                    "cohort": v["cohort"],
                    "source_sha256": v["source_sha256"],
                }
                for k, v in src.items()
            },
        },
    )
    keys = {(k,) for k in src}
    path = root / "drafts.jsonl"
    old = ledger(path, ["id"], keys)

    async def one(k):
        s = src[k]
        evidence = f"Repository: {n}\nOperation: {s['qual']}\nOriginal question: {s['question']}\nDraft claims: {s['claims']}\nProduction definition:\n{s['source']}"
        calls = []
        for j in range(2):
            text = AUTHOR + "\n\n" + evidence
            if j:
                text += "\nUse exactly five underscores for the gap. Check quote and fill lengths."
            ans, u = await pool.completion(
                sampler,
                text,
                agreement.seed("recall-author-v1", n, k, j),
                temperature=0.35,
            )
            calls.append({"answer": ans, "usage": u})
            v = pool.parse_json(ans)
            if not u["cut"] and conform(v, s):
                break
        else:
            agreement.append(path, {"id": k, "stage": "invalid", "calls": calls})
            return
        ans, u = await pool.completion(
            sampler,
            REVIEW + "\n\n" + evidence + "\nPair: " + json.dumps(v),
            agreement.seed("recall-review-v1", n, k),
        )
        calls.append({"answer": ans, "usage": u})
        rev = pool.parse_json(ans)
        ok = (
            not u["cut"]
            and isinstance(rev, dict)
            and all(
                rev.get(f) is True
                for f in (
                    "specific",
                    "supported",
                    "contradicted",
                    "parallel",
                    "neutral",
                )
            )
        )
        agreement.append(
            path,
            {
                "id": k,
                "stage": "accepted" if ok else "rejected",
                "pair": v,
                "calls": calls,
            },
        )

    await pb.run_all([one(k) for k in sorted(src) if (k,) not in old])
    rows = ledger(path, ["id"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete author grid")
    pairs = {
        k: {**r["pair"], "definition": src[k]["definition"], "cohort": src[k]["cohort"]}
        for (k,), r in sorted(rows.items())
        if r["stage"] == "accepted"
    }
    freeze(root / "items.json", pairs)
    print(n, "accepted", len(pairs), "of", len(src), flush=True)
    return pairs


def prompt(n, v, s, mode, flip):
    a, b = v["true_fill"], v["false_fill"]
    if flip:
        a, b = b, a
    stem = v["stem"] if mode != "options" else "[Statement withheld.]"
    parts = [COMPARE + "\nRepository: " + n]
    if mode == "source":
        parts.append("Production definition:\n" + s["source"])
    parts.append(f"{stem}\nA. {a}\nB. {b}")
    ids, _ = render.prompt_tokens("\n\n".join(parts), 0)
    return ids + worked.HEADER


async def measure(n, service, base):
    root = OUT / n
    pairs = await author(n, base)
    src = sources(n)
    other = next(r for r in agreement.REPOS if r != n)
    paths = {
        key: ck.design(repo, "closed")[2]["sampler_checkpoint"]
        for key, repo in (("own", n), ("swap", other))
    }
    own, swap = await asyncio.gather(
        *(service.create_sampling_client(model_path=paths[p]) for p in ("own", "swap"))
    )
    models = {"own": own, "swap": swap, "source": base, "options": base, "base": base}
    freeze(
        root / "models.json",
        {**dict.fromkeys(("base", "source", "options"), MODEL), **paths},
    )
    keys = {(k, p, f) for k in pairs for p in POLICIES for f in (False, True)}
    dest = root / "odds.jsonl"
    done = ledger(dest, ["id", "policy", "flipped"], keys)
    labels = [render.TOKENIZER.encode_ordinary(ch) for ch in ("A", "B")]
    if any(len(l) != 1 for l in labels):
        raise ValueError("A/B labels must be single tokens")

    async def one(k, p, f):
        ids = prompt(n, pairs[k], src[k], p, f)

        async def logp(l):
            value = await models[p].compute_logprobs(
                types.ModelInput.from_ints(ids + l)
            )
            if len(value) != len(ids) + 1 or not math.isfinite(value[-1]):
                raise ValueError("Invalid label log probability")
            return float(value[-1])

        lp = await asyncio.gather(*(logp(label) for label in labels))
        odds = lp[0] - lp[1]
        agreement.append(
            dest,
            {
                "id": k,
                "policy": p,
                "flipped": f,
                "logp_A": lp[0],
                "logp_B": lp[1],
                "true_log_odds": -odds if f else odds,
                "prompt_tokens": len(ids),
                "prompt_sha256": dependence.digest(str(ids)),
            },
        )

    await pb.run_all([one(*key) for key in sorted(keys - done.keys())])
    if ledger(dest, ["id", "policy", "flipped"], keys).keys() != keys:
        raise ValueError("Incomplete factual recall scores")


def report():
    pooled = {}
    result = {}
    for n in agreement.REPOS:
        root = OUT / n
        items = pool.read(root / "items.json")
        keys = {(k, p, f) for k in items for p in POLICIES for f in (False, True)}
        rows = ledger(root / "odds.jsonl", ["id", "policy", "flipped"], keys)
        if keys != rows.keys():
            raise ValueError("Missing odds")
        subject = {}
        for cohort in ("independent", "discovery"):
            ix = sorted(k for k, v in items.items() if v["cohort"] == cohort)
            ds = sorted({items[k]["definition"] for k in ix})
            weights = np.random.default_rng(
                agreement.seed("recall-interval", n, cohort)
            ).multinomial(len(ds), [1 / len(ds)] * len(ds), size=5000) / len(ds)
            pt = {}
            bs = {}
            for p in POLICIES:
                groups = []
                for d in ds:
                    vals = [
                        sum(rows[k, p, f]["true_log_odds"] for f in (False, True)) / 2
                        for k in ix
                        if items[k]["definition"] == d
                    ]
                    v = np.array(vals)
                    groups.append(
                        [
                            np.mean(np.clip(v, -10, 10)),
                            np.mean((v > 0) + 0.5 * (v == 0)),
                        ]
                    )
                ar = np.array(groups)
                pt[p] = ar.mean(axis=0)
                bs[p] = weights @ ar
            pooled[n, cohort] = (pt, bs)
            subject[cohort] = {
                **contrasts(pt, bs),
                "items": len(ix),
                "definitions": len(ds),
            }
        result[n] = subject
        write_json(root / "result.json", subject)
    out = {}
    for g in ("independent", "discovery"):
        pt = {
            p: np.mean([pooled[n, g][0][p] for n in agreement.REPOS], axis=0)
            for p in POLICIES
        }
        bs = {
            p: np.mean([pooled[n, g][1][p] for n in agreement.REPOS], axis=0)
            for p in POLICIES
        }
        out[g] = contrasts(pt, bs)
    measures = out["independent"]
    ok = (
        all(
            r["independent"]["items"] >= 8
            and r["independent"]["definitions"] >= 4
            and r["independent"]["conditions"]["source"]["accuracy"] >= 0.85
            for r in result.values()
        )
        and measures["effects"]["source minus options"]["accuracy"]["delta"] >= 0.15
    )
    specific = all(
        measures["effects"]["own minus " + p]["clipped_log_odds"]["definition_95"][0]
        > 0
        for p in ("base", "swap")
    )
    out.update(calibrated=bool(ok), positive_weight_recall=bool(ok and specific))
    write_json(OUT / "analysis" / "decision.json", out)
    print(
        "calibrated",
        ok,
        "specific recall",
        out["positive_weight_recall"],
        measures["conditions"],
        flush=True,
    )


def contrasts(pt, bs):
    names = ("clipped_log_odds", "accuracy")
    out = {
        "conditions": {
            p: dict(zip(names, x.tolist(), strict=True)) for p, x in pt.items()
        },
        "effects": {},
    }
    for a, b in (
        ("own", "base"),
        ("own", "swap"),
        ("swap", "base"),
        ("source", "options"),
        ("base", "options"),
        ("source", "base"),
    ):
        bounds = np.quantile(bs[a] - bs[b], [0.025, 0.975], axis=0).T
        out["effects"][a + " minus " + b] = {
            m: {"delta": float((pt[a] - pt[b])[j]), "definition_95": bounds[j].tolist()}
            for j, m in enumerate(names)
        }
    return out


async def main(only):
    if not only:
        load_dotenv(ROOT / ".env")
        service = tinker.ServiceClient()
        base = await service.create_sampling_client(base_model=MODEL)
        await pb.run_all([measure(n, service, base) for n in agreement.REPOS])
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true")
    asyncio.run(main(p.parse_args().report_only))
