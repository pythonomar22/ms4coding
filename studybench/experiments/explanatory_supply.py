"""Check whether privileged repository source reliably supplies missing factual study targets."""

import argparse
import asyncio
import gzip
import json
from collections import defaultdict
from statistics import fmean

import tinker
from dotenv import load_dotenv

from .. import grade
from ..config import CODEBASES, MODEL, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from ..run import write_json
from . import agreement, effort_pool
from ..train import data, dependence, episode
from . import explanation_pool as pool
from . import paired_behavior as pb
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/explanatory-study-supply-v1"
OPENBOT = {
    "server/src/agents/plan-model.ts": {"planMessages"},
    "server/src/channels/text.ts": {"oneLine"},
    "server/src/components/store.ts": {"iso"},
    "server/src/config.ts": {"durationMs"},
    "server/src/learning/runtime.ts": {"createLearningRuntime.status"},
    "server/src/plugins/mcp.ts": {
        "resultText",
        "resourceLinkText",
        "resourceLinkText.bounded",
    },
    "server/src/routines/schedule.ts": {"weekdays"},
    "server/src/routines/sweep.ts": {"dispatchClaimedRoutines"},
    "server/src/voice/sessions.ts": {"createVoiceSessionStore.summarize"},
    "server/src/work/loop.ts": {"repeatAfterEach.next"},
    "shared/attachments.ts": {"shouldClaimPaste"},
    "shared/routine-firing.ts": {"readFiring"},
}
AUTHOR = (
    pool.AUTHOR
    + """ Focus on an ordinary, non-obvious distinction between two situations or branches. Provide concrete conditions, and ask what happens in each. Both facts must be checkable in the supplied definition. Avoid reproducing an answer in the question, trick questions, test-harness details, and cases requiring missing context. Naming the public operation is fine; a colleague should know which behavior is being discussed."""
)
PARA = """Write a brief, self-contained open question a colleague could independently ask about this pair of facts in the given application. Ask about both conditions but do not supply their outcomes or a choice of answers. Include enough context to identify the public operation. Do not request implementation or mention a study, rubric or test. Return JSON with one field question."""
REVIEW = (
    pool.REVIEW
    + """ There are two separately worded questions. Return one additional boolean both_wordings, true only if BOTH distinctly identify the same operation, conditions and two requested facts without giving them away. No unstated call-site defaults, invented inputs or unsupported helper behavior may be required. The two facts must be substantively distinct. Reject a question that can be answered by copying its input value."""
)
MODES = ("plain", "source", "rotated")


def frame(n):
    tasks = data.tasks(n)
    train = {d["id"] for t in data.grouped_split(tasks)[0] for d in t.defs}
    executable = set(pool.read(effort_pool.OUT / n / "evaluation-tasks.json"))
    prohibited = {d["id"] for t in tasks if t.id in executable for d in t.defs}
    prohibited.update(s["definition"] for s in pool.sites(n).values())
    prohibited.update(
        s["definition"] for s in pool.read(pb.OUT / n / "config.json")["sites"].values()
    )
    nodes = graph.load(n)["nodes"]
    candidates = defaultdict(list)
    for line in CORPORA[n].out("catalog", "verified.jsonl").read_text().splitlines():
        observation = json.loads(line)
        k = observation["def"]
        if (
            k not in train
            or k in prohibited
            or not observation["decisive"]
            or observation["problems"]
        ):
            continue
        v = nodes[k]
        allowed = v["qual"] in (
            pb.ALLOW[n] if n == "commerce" else OPENBOT.get(v["path"], set())
        )
        if allowed:
            candidates[k].append(observation)
    selected = sorted(
        candidates, key=lambda k: (agreement.seed("factual-study-def-v1", n, k), k)
    )[:24]
    sites = {}
    for k in selected:
        obs = min(
            candidates[k],
            key=lambda r: (
                agreement.seed("factual-study-site-v1", n, k, r["line"], r["kind"]),
                r["line"],
                r["kind"],
            ),
        )
        v = nodes[k]
        src = (CORPORA[n].repo / v["path"]).read_text().splitlines()
        excerpt = "\n".join(src[v["start"] - 1 : v["end"]])
        item = dependence.digest(k)[:20]
        sites[item] = {
            "definition": k,
            "qual": v["qual"],
            "path": v["path"],
            "line": obs["line"],
            "start": v["start"],
            "end": v["end"],
            "fact": obs["fact"],
            "excerpt": excerpt,
            "sha256": dependence.digest(excerpt),
        }
    return {
        "model": MODEL,
        "commit": CODEBASES[n].commit,
        "author": AUTHOR,
        "paraphrase": PARA,
        "review": REVIEW,
        "frame": sorted(candidates),
        "excluded_validation_definition_ids": sorted(prohibited),
        "sites": sites,
    }


async def author(n, sampler, *, root=None, cfg=None):
    root = root or OUT / n
    cfg = cfg if cfg is not None else frame(n)
    freeze(root / "config.json", cfg)
    sites = cfg["sites"]
    dest = root / "drafts.jsonl"
    keys = {(k,) for k in sites}
    old = ledger(dest, ["id"], keys)

    async def one(k):
        site = sites[k]
        evidence = f"Repository: {n}\nOperation: {site['qual']}\nVerified observation: {site['fact']}\nSource:\n{site['excerpt']}"
        if site.get("context"):
            evidence += "\nLocal fixtures:\n" + site["context"]
        calls = []

        async def ask(prompt, seed, temp=0):
            a, u = await pool.completion(sampler, prompt, seed, temperature=temp)
            calls.append({"answer": a, "usage": u})
            return None if u["cut"] else pool.parse_json(a)

        for j in range(2):
            obj = await ask(
                cfg["author"]
                + "\n\n"
                + evidence
                + ("\nCheck both quotes are copied verbatim." if j else ""),
                agreement.seed("study-fact-draft", n, k, j),
                0.5,
            )
            if pool.validate_draft(obj, site):
                break
        else:
            agreement.append(dest, {"id": k, "stage": "invalid_draft", "calls": calls})
            return
        alt = await ask(
            cfg["paraphrase"]
            + "\n\n"
            + evidence
            + "\nBehavior to ask about: "
            + json.dumps(obj["claims"]),
            agreement.seed("study-fact-paraphrase", n, k),
            0.8,
        )
        if (
            not isinstance(alt, dict)
            or not isinstance(alt.get("question"), str)
            or not 20 <= len(alt["question"]) <= 1100
            or alt["question"].strip().casefold() == obj["question"].strip().casefold()
        ):
            agreement.append(
                dest, {"id": k, "stage": "invalid_paraphrase", "calls": calls}
            )
            return
        review = await ask(
            cfg["review"]
            + "\n\n"
            + evidence
            + "\nOriginal draft: "
            + json.dumps(obj)
            + "\nSecond wording: "
            + alt["question"],
            agreement.seed("study-fact-review", n, k),
        )
        ok = isinstance(review, dict) and all(
            review.get(f) is True
            for f in ("neutral", "supported", "relevant", "wrong_foil", "both_wordings")
        )
        qs = {
            w: pool.question(k + "-" + w, site, {**obj, "question": text})
            for w, text in (("first", obj["question"]), ("second", alt["question"]))
        }
        agreement.append(
            dest,
            {
                "id": k,
                "stage": "accepted" if ok else "rejected",
                "questions": qs,
                "calls": calls,
            },
        )

    await pb.run_all([one(k) for k in sorted(sites) if (k,) not in old])
    rows = ledger(dest, ["id"], keys)
    if rows.keys() != keys:
        raise ValueError("Missing factual-study draft")
    questions = {
        k: r["questions"]
        for (k,), r in sorted(rows.items())
        if r["stage"] == "accepted"
    }
    freeze(root / "questions.json", questions)
    expected = {
        (k, w, t)
        for k in questions
        for w in ("first", "second")
        for t in ("gold", "foil")
    }
    path = root / "calibration.jsonl"
    done = ledger(path, ["id", "wording", "kind"], expected)

    async def score(k, w, t):
        q = questions[k][w]
        res = await grade.grade(
            pool.Judge(sampler),
            CODEBASES[n],
            q,
            q["gold_answer" if t == "gold" else "wrong"],
        )
        agreement.append(path, {"id": k, "wording": w, "kind": t, **res})

    await pb.run_all([score(*key) for key in sorted(expected - done.keys())])
    scores = ledger(path, ["id", "wording", "kind"], expected)
    if scores.keys() != expected:
        raise ValueError("Incomplete calibration")
    by = (
        {
            w: {
                t: fmean(
                    r["score"] / 100
                    for (k, kind, typ), r in scores.items()
                    if kind == w and typ == t
                )
                for t in ("gold", "foil")
            }
            for w in ("first", "second")
        }
        if questions
        else {}
    )
    result = {
        "source_definitions": len(sites),
        "reviewed": len(questions),
        "calibration": by,
        "advance": len(questions) >= 6
        and all(v["gold"] >= 0.9 and v["foil"] <= 0.15 for v in by.values()),
    }
    freeze(root / "calibration.json", result)
    print(n, result, flush=True)
    return result["advance"]


def rotation(q, n):
    order = sorted(q, key=lambda k: (agreement.seed("study-facts-swap", n, k), k))
    return {k: order[(j + 1) % len(order)] for j, k in enumerate(order)}


async def samples(n, sampler, *, root=None, min_cases=6, min_files=0, min_gain=0.0):
    root = root or OUT / n
    q = pool.read(root / "questions.json")
    sites = pool.read(root / "config.json")["sites"]
    rot = rotation(q, n)
    keys = {
        (k, w, m, i)
        for k in q
        for w in ("first", "second")
        for m in MODES
        for i in range(1 if w == "first" else 2)
    }
    dest = root / "scores.jsonl"
    fields = ["id", "wording", "mode", "sample"]
    done = ledger(dest, fields, keys)
    (root / "turns").mkdir(exist_ok=True)

    async def one(k, w, m, i):
        item = q[k][w]
        source_id = {"plain": None, "source": k, "rotated": rot[k]}[m]
        extra = ""
        if source_id:
            s = sites[source_id]
            extra = f"\n\nRepository excerpt available during study.\n{s['path']} — {s['qual']}\n{s['excerpt']}"
            if s.get("context"):
                extra += "\nLocal fixtures:\n" + s["context"]
        fname = root / "turns" / f"{k}-{w}-{m}-{i}.json.gz"
        seed = agreement.seed("study-facts-answer-v1", n, k, w, i)
        if fname.exists():
            with gzip.open(fname, "rt") as f:
                rec = json.load(f)
        else:
            ep = await episode.play(
                sampler,
                n,
                item["question"],
                0,
                65536,
                65536,
                temperature=1,
                system_extra=extra,
                seed=seed,
                final_effort=500,
            )
            if len(ep.calls) != 1:
                raise ValueError("Expected one tool-free call")
            call = ep.calls[0]
            rec = {
                "id": k,
                "wording": w,
                "mode": m,
                "sample": i,
                "seed": seed,
                "source_id": source_id,
                "prompt": call.prompt,
                "tokens": call.tokens,
                "answer": ep.answer,
                "failed": ep.failed,
                "truncated": ep.truncated,
            }
            tmp = fname.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as f:
                json.dump(rec, f)
            tmp.replace(fname)
        if rec["seed"] != seed or rec["source_id"] != source_id:
            raise ValueError("Changed stored intervention")
        res = await grade.grade(pool.Judge(sampler), CODEBASES[n], item, rec["answer"])
        agreement.append(
            dest,
            {
                "id": k,
                "wording": w,
                "mode": m,
                "sample": i,
                "source_id": source_id,
                "answer_sha256": dependence.digest(rec["answer"]),
                "input": len(rec["prompt"]),
                "output": len(rec["tokens"]),
                "failed": rec["failed"],
                "capped": rec["truncated"],
                **res,
            },
        )

    await pb.run_all([one(*key) for key in sorted(keys - done.keys())])
    rows = ledger(dest, fields, keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete factual-study trial grid")
    for (k, w, m, i), r in rows.items():
        with gzip.open(root / "turns" / f"{k}-{w}-{m}-{i}.json.gz", "rt") as f:
            t = json.load(f)
        if (
            r["answer_sha256"] != dependence.digest(t["answer"])
            or len(t["prompt"]) != r["input"]
            or len(t["tokens"]) != r["output"]
            or r["source_id"] != ({"plain": None, "source": k, "rotated": rot[k]}[m])
        ):
            raise ValueError("Factual-study target provenance mismatch")
    first = []
    confirmed = []

    def value(k, w, m, i):
        return rows[k, w, m, i]["score"] / 100

    for k in sorted(q):
        if (
            value(k, "first", "source", 0) != 1
            or value(k, "first", "plain", 0) > 0.5
            or value(k, "first", "rotated", 0) >= 1
        ):
            continue
        first.append(k)
        if all(value(k, "second", "source", i) == 1 for i in (0, 1)) and all(
            fmean(value(k, "second", m, i) for i in (0, 1)) <= 0.75
            for m in ("plain", "rotated")
        ):
            confirmed.append(k)
    metrics = {}
    for m in MODES:
        subset = [r for (_, _, mode, _), r in rows.items() if mode == m]
        metrics[m] = {
            "mean_credit": fmean(r["score"] / 100 for r in subset),
            "cost": fmean(r["input"] / 6 + r["output"] for r in subset),
            "empty": sum(r["answer_sha256"] == dependence.digest("") for r in subset),
            "capped": sum(r["capped"] for r in subset),
        }
    result = {
        "definitions": len(q),
        "episodes": len(rows),
        "eligible": first,
        "confirmed": confirmed,
        "metrics": metrics,
        "advance": len(confirmed) >= min_cases
        and len({sites[k]["path"] for k in confirmed}) >= min_files
        and (
            min_gain == 0.0
            or metrics["source"]["mean_credit"] - metrics["plain"]["mean_credit"]
            >= min_gain
        ),
    }
    write_json(root / "result.json", result)
    print(n, len(first), "eligible", len(confirmed), "confirmed", metrics, flush=True)
    return result


async def main(manifest):
    for n in agreement.REPOS:
        cfg = frame(n)
        freeze(OUT / n / "config.json", cfg)
        print(n, len(cfg["sites"]), "training definitions", flush=True)
    if manifest:
        return
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    gates = await pb.run_all([author(n, s) for n in agreement.REPOS])
    if not all(gates):
        write_json(
            OUT / "analysis" / "decision.json",
            {
                "advance": False,
                "stage": "question_calibration",
                "repositories": dict(zip(agreement.REPOS, gates, strict=True)),
            },
        )
        return
    results = await pb.run_all([samples(n, s) for n in agreement.REPOS])
    write_json(
        OUT / "analysis" / "decision.json",
        {
            "advance": all(r["advance"] for r in results),
            "stage": "target_supply",
            "confirmed_by_repo": {
                n: len(r["confirmed"])
                for n, r in zip(agreement.REPOS, results, strict=True)
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(p.parse_args().manifest_only))
