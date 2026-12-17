"""Audit matched-effort study data, freeze exact supervised sequences, and report target availability."""

import fcntl
import gzip
import json
from collections import Counter
from statistics import fmean

from . import effort_pool as pool
from . import worked
from ..train import render
from .agreement import REPOS
from .agreement_stats import strict_credit
from .opening_query import freeze


def accepted(row, tokens):
    return (
        row["calibrated"]
        and row["passed"] == 1
        and row["audit"]["status"] == "tracked"
        and not row["audit"]["flags"]
        and row["ran"]
        and not row["tool_reply"]
        and not row["truncated"]
        and not row["empty"]
        and tokens[-len(worked.END) :] == worked.END
    )


def study_gate(records):
    counts = Counter(x["budget"] for x in records)
    moderate = sum(x["lengths"]["500"] for x in records)
    standard = sum(x["lengths"]["900"] for x in records)
    questions = len({x["task"] for x in records})
    return {
        "queries": questions,
        "matched_direct": counts[0],
        "matched_k5": counts[5],
        "length_ratio": moderate / standard if standard else None,
        "advance": questions >= 12 and counts[0] >= 4 and counts[5] >= 4 and moderate <= 0.8 * standard,
    }


def study(name):
    root = pool.OUT / name
    cfg, tasks, prompts, views, _ = pool.setup(name)
    if json.loads((root / "config.json").read_text()) != cfg:
        raise ValueError("Manifest changed")
    rows = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
    keyed = {(r["task"], r["budget"], r["effort"], r["draw"]): r for r in rows}
    expected = {(k, b, e, i) for k in tasks for b in (0, 5) for e in pool.EFFORTS for i in range(pool.DRAWS)}
    if len(rows) != len(expected) or keyed.keys() != expected:
        raise ValueError("Incomplete or duplicate effort grid")
    records = []
    bundle = {}
    eligible = Counter()
    for k in sorted(tasks):
        for b in (0, 5):
            chosen = {}
            for e in pool.EFFORTS:
                ids, parser = prompts[k, b, e]
                valid = []
                for i in range(pool.DRAWS):
                    row = keyed[k, b, e, i]
                    with gzip.open(pool.artifact(root, k, b, e, i), "rt") as f:
                        obj = json.load(f)
                    tokens = obj["tokens"]
                    answer = render.reply(parser, tokens)
                    pi, po = views[k, b]
                    if (
                        row["input_tokens"] != len(ids)
                        or row["output_tokens"] != len(tokens)
                        or pool.token_digest(tokens) != row["tokens_sha256"]
                        or obj["truncated"] != row["truncated"]
                        or row["cost"] != (len(ids) + pi) / 6 + po + len(tokens)
                        or row["answer_sha256"] != pool.dependence.digest(answer["content"])
                        or row["tool_reply"] != bool(answer.get("tool_calls"))
                        or row["seed"] != cfg["tasks"][k]["views"][str(b)]["seeds"][i]
                    ):
                        raise ValueError("Stored completion, cost, or seed differs from grade")
                    if accepted(row, tokens):
                        valid.append((len(tokens), i, tokens))
                if valid:
                    eligible[b, e] += 1
                    chosen[e] = min(valid)
            if set(chosen) != set(pool.EFFORTS):
                continue
            context = prompts[k, b, 900][0]
            rec = {
                "task": k,
                "budget": b,
                "multi": cfg["tasks"][k]["multi"],
                "context_hash": pool.token_digest(context),
                "draws": {str(e): chosen[e][1] for e in pool.EFFORTS},
                "lengths": {str(e): chosen[e][0] for e in pool.EFFORTS},
            }
            if len(context) + max(rec["lengths"].values()) > pool.WINDOW:
                raise ValueError("Matched input exceeds window")
            key = f"{b}|{k}"
            records.append(rec)
            bundle[key] = {
                "context": context,
                "targets": {str(e): chosen[e][2] for e in pool.EFFORTS},
                "record": rec,
            }
    raw = {}
    for b in (0, 5):
        raw[str(b)] = {}
        for e in pool.EFFORTS:
            group = [r for r in rows if r["effort"] == e and r["budget"] == b]
            verified = [strict_credit(r) for r in group if r["calibrated"]]
            raw[str(b)][str(e)] = {
                "episodes": len(group),
                "eligible_views": eligible[b, e],
                "passed": fmean(r["passed"] for r in group),
                "strict": fmean(verified) if verified else None,
                "cost": fmean(r["cost"] for r in group),
                "final_output": fmean(r["output_tokens"] for r in group),
                "empty": sum(r["empty"] for r in group),
                "truncated": sum(r["truncated"] for r in group),
            }
    original_inputs = sum(pi for pi, po in views.values())
    original_outputs = sum(po for pi, po in views.values())
    result = {
        "gate": study_gate(records),
        "unfiltered": raw,
        "selected": records,
        "prefix_input_once": original_inputs,
        "prefix_output_once": original_outputs,
        "fresh_input": sum(r["input_tokens"] for r in rows),
        "fresh_output": sum(r["output_tokens"] for r in rows),
    }
    payload = json.dumps(bundle, separators=(",", ":"), sort_keys=True).encode()
    import hashlib

    result["bundle_sha256"] = hashlib.sha256(payload).hexdigest()
    tmp = root / "targets.tmp"
    tmp.write_bytes(gzip.compress(payload, compresslevel=3, mtime=0))
    tmp.replace(root / "targets.json.gz")
    freeze(root / "summary.json", result)
    return result


def main():
    results = {}
    for n in REPOS:
        with (pool.OUT / n / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            results[n] = study(n)["gate"]
    decision = {"repositories": results, "advance": all(r["advance"] for r in results.values())}
    freeze(pool.OUT / "analysis" / "summary.json", decision)
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
