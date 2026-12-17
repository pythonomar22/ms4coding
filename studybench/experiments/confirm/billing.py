"""Conservative per-attempt reservations for paid inference, including requests being retried."""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing

from ...config import PAID_MODEL, ROOT, RUNS_DIR
from .freeze import DOC, TRAIN, WORK, rows, sha

USD_LIMIT = 145  # First, two-repository replication only. Reserve the rest of the $700 for later steps.
DB = WORK / "inference.sqlite3"
MAX_CALL = .15 + 65536 * .50 / 1e6  # At most 1M input and 65,536 output tokens.


def ledger(path=None):
    db = sqlite3.connect(path or DB, isolation_level="IMMEDIATE", timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS usage (arm TEXT, usd REAL, prefill INTEGER, sample INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS cache (arm TEXT PRIMARY KEY, tokens INTEGER)")
    return db


def usage(db):
    usd, n, open_ = db.execute("SELECT coalesce(sum(usd),0), count(*), count(*)-count(prefill) FROM usage").fetchone()
    cached, = db.execute("SELECT coalesce(sum(tokens),0) FROM cache").fetchone()
    return usd - .135 * cached / 1e6, n, open_


def charge(prompt, output):
    return (.15 * prompt + .50 * output) / 1e6


def reconcile(db):
    """Apply published cache prices only on completed, fully matched requests. Keep all retry reserves."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        for arm, in db.execute("SELECT DISTINCT arm FROM usage"):
            requests = Counter(db.execute("SELECT prefill,sample FROM usage WHERE arm=? AND prefill IS NOT NULL",
                                          (arm,)))
            reported, cached = Counter(), 0
            # Initial pilots used the arm's folder name in the ledger.
            run = WORK / "evaluation/pilot" / arm if arm.startswith("pilot-") else RUNS_DIR / arm
            for path in (run / "trials").glob("*/*/k20/*.json"):
                t = json.loads(path.read_bytes())
                if t["model"].split(";")[0] != PAID_MODEL:
                    raise ValueError("Free request in paid billing scope")
                for call in t["calls"]:
                    prompt, hit = call["prompt_tokens"], call["cached_tokens"]
                    if not 0 <= hit <= prompt:
                        raise ValueError("Invalid cache usage")
                    reported[prompt, call["completion_tokens"]] += 1
                    cached += hit
            if reported - requests:
                raise ValueError("No matching reservation for a logged request")
            if reported == requests:
                db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (arm, cached))
            else:
                print("Incomplete, kept uncached", arm, sum((requests - reported).values()))


def meter(llm, arm, db, ceiling=USD_LIMIT, pilot=False):
    """Wrap the transport only. Each network attempt makes its own reservation before dispatch."""
    if llm.model.split(";")[0] != PAID_MODEL:
        return
    if llm.context > 1000000 or not llm.max_output or llm.max_output > 65536:
        raise ValueError("Call outside the cost envelope")
    request = llm._request

    async def counted(send):
        async def one():
            with db:
                db.execute("BEGIN IMMEDIATE")
                if usage(db)[0] + MAX_CALL > ceiling:
                    raise RuntimeError("Paid inference cap reached")
                if pilot:
                    used, = db.execute("SELECT coalesce(sum(usd),0) FROM usage "
                                       "WHERE arm LIKE '%/pilot/%' OR arm LIKE 'pilot-%'").fetchone()
                    if used + MAX_CALL > 3:
                        raise RuntimeError("Pilot cap reached")
                idx = db.execute("INSERT INTO usage VALUES (?, ?, NULL, NULL)", (arm, MAX_CALL)).lastrowid
            response = await send()
            u = response.usage
            with db:
                db.execute("UPDATE usage SET usd=?, prefill=?, sample=? WHERE rowid=?",
                           (charge(u.prompt_tokens, u.completion_tokens), u.prompt_tokens, u.completion_tokens, idx))
            return response
        return await request(one)
    llm._request = counted


def historical_study(name):
    """Traceable components of the old study runs. Missing activities are excluded, never assigned zero."""
    source = RUNS_DIR / "study" / name
    totals, files = {}, {}
    def records(path):
        files[str(path.relative_to(ROOT))] = sha(path)
        return rows(path)

    def sampled(pairs):
        prompt, output = map(sum, zip(*pairs))
        return dict(input=prompt, output=output, uncached_usd=charge(prompt, output))

    calls = list(records(source / "calls.jsonl"))
    for stage in ("study.notes", "study.exam.write"):
        totals[stage] = sampled((r["prompt_tokens"], r["completion_tokens"]) for r in calls if r["stage"] == stage)
    for label in ("base", "long"):
        counts, kept = [], 0
        for r in records(source / f"taught-{label}.jsonl"):
            kept += r["kept"]
            for who in ("student", "teacher"):
                if who in r:
                    t = r[who]
                    counts.append((round(6 * (t["cost"] - t["output_tokens"])), t["output_tokens"]))
        totals["taught-" + label] = {**sampled(counts), "episodes": len(counts), "kept": kept}
    for stage in ("study-recite2" if name == "commerce" else "study-recite", TRAIN[name]):
        log = list(records(RUNS_DIR / "train" / stage / name / "metrics.jsonl"))
        if [r["step"] for r in log] != list(range(1, len(log) + 1)):
            raise ValueError(f"Incomplete training history for {stage}")
        n = sum(r["tokens"] for r in log)
        totals[stage] = dict(steps=len(log), tokens=n, uncached_usd=n * .75 / 1e6)
    return {"components": totals, "sha256": files,
            "logged_list_usd": sum(t["uncached_usd"] for t in totals.values())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", action="store_true", help="Export historical study usage, excluding evaluation")
    p.add_argument("--reconcile", action="store_true", help="Match paid requests and apply reported cache hits")
    args = p.parse_args()
    if args.study:
        report = {n: historical_study(n) for n in TRAIN}
        (DOC / "study-usage.json").write_text(json.dumps(report, indent=1) + "\n")
        print("Historical list price for logged components", {n: round(r["logged_list_usd"], 2)
                                                              for n, r in report.items()})
        raise SystemExit
    with closing(ledger()) as db:
        if args.reconcile:
            reconcile(db)
        print("Estimated USD including reservations, attempts, unresolved", usage(db))
        print("Across arms before cache discounts")
        for row in db.execute("SELECT arm, sum(usd), sum(prefill), sum(sample) FROM usage GROUP BY arm"):
            print(*row)
