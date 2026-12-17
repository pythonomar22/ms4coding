"""Replay bounded file reads on ordinary archived study histories."""

import asyncio
import bisect
import copy
import json
from collections import Counter, defaultdict
from pathlib import PurePosixPath
from statistics import median_low

from ..agent import _estimated_tokens, _view
from ..config import MAX_READ_LINES, ROOT
from ..tools import SCHEMAS
from . import address_study, effort_pool, worked_pool
from ..train import episode, evidence, render
from . import agreement as ag
from . import search_depth as cohort
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all
from .study_trace_coverage import line_map

OUT = ROOT / "runs/train/study-guided-reads-v1"
ARMS = ("original", "generic", "studied")


def anchors(messages, path, start, end):
    for m in reversed(messages):
        if (
            m["role"] != "tool"
            or "matching lines" not in m["content"].partition("\n")[0]
        ):
            continue
        matches = sorted(
            {a for p, a, _ in evidence.spans([m]) if p == path and start <= a <= end}
        )
        if matches:
            return median_low(matches) if matches[-1] - matches[0] <= 24 else None
    return None


def proposed(arm, fn, previous, decls):
    if arm == "original" or fn["name"] != "read_file":
        return fn, "ordinary"
    try:
        args = json.loads(fn["arguments"] or "{}")
        if not isinstance(args, dict) or not isinstance(args.get("path"), str):
            return fn, "ordinary"
        path = PurePosixPath(args["path"]).as_posix()
        a = max(1, int(args.get("start_line", 1)))
        b = (
            min(int(args["end_line"]), a + MAX_READ_LINES - 1)
            if args.get("end_line") is not None
            else a + MAX_READ_LINES - 1
        )
    except (ValueError, TypeError):
        return fn, "ordinary"
    if b - a + 1 <= 48:
        return fn, "ordinary"
    hit = anchors(previous, path, a, b)
    if hit is None:
        return fn, "ordinary"
    span = (max(a, hit - 12), min(b, hit + 35))
    reason = "generic"
    if arm == "studied":
        starts = decls.get(path, ())
        idx = bisect.bisect_right(starts, hit)
        if (
            0 < idx < len(starts)
            and hit - starts[idx - 1] <= 40
            and starts[idx] - starts[idx - 1] <= 72
        ):
            candidate = (max(a, starts[idx - 1] - 2), min(b, starts[idx] - 1))
            if candidate != span:
                reason = "map"
                span = candidate
    if span == (a, b):
        return fn, "ordinary"
    return {
        **fn,
        "arguments": json.dumps({**args, "start_line": span[0], "end_line": span[1]}),
    }, reason


def encoded(messages, elided, c):
    outputs = sum(m["role"] == "tool" for m in messages)
    while (
        elided < outputs and _estimated_tokens(_view(messages, elided)) > ag.WINDOW // 2
    ):
        elided += 1
    while True:
        ids = render.conversation(
            _view(messages, elided), SCHEMAS if c.tools else None, effort=900
        )[0]
        if len(ids) < ag.WINDOW or elided >= outputs:
            return ids, elided
        elided += 1


async def replay(n, t, ep, arm, starts):
    messages = []
    actions = {}
    cnt = Counter()
    pc = 0
    elided = 0
    tokens = 0
    changed_files = []
    for m in ep.messages:
        if m["role"] == "assistant":
            c = ep.calls[pc]
            ids, elided = encoded(messages, elided, c)
            if arm == "original" and (ids != c.prompt or elided != c.elided):
                raise ValueError(
                    f"Original rendering differs for {n} / {t.id} / call {pc}"
                )
            tokens += len(ids)
            pc += 1
            message = copy.deepcopy(m)
            for tc in message.get("tool_calls", ()):
                fn = tc["function"]
                new, why = proposed(arm, fn, _view(messages, elided), starts)
                actions[tc["id"]] = (new, new != fn)
                tc["function"] = new
                if fn["name"] == "read_file":
                    cnt[why] += 1
                if why == "map":
                    changed_files.append(
                        json.loads(fn["arguments"])["path"].removeprefix("./")
                    )
            messages.append(message)
        elif m["role"] == "tool":
            new, changed = actions[m["tool_call_id"]]
            if not m["content"].startswith("Not executed:") and (
                arm == "original" or changed
            ):
                actual = await episode.repo(n).call(new["name"], new["arguments"])
                if arm == "original" and actual != m["content"]:
                    raise ValueError(
                        f"Original repository observation changed for {n} / {t.id}: {new['name']}"
                    )
                messages.append({**m, "content": actual})
            else:
                messages.append(m)
        else:
            messages.append(m)
    if pc != len(ep.calls):
        raise ValueError("Incomplete archived transcript")
    shown = line_map(messages)
    target = defaultdict(set)
    for d in t.defs:
        target[d["path"]].update(range(d["start"], d["end"] + 1))
    lines = {(p, line) for p, span in target.items() for line in span & shown[p]}
    defs = {
        d["id"]
        for d in t.defs
        if any(d["start"] <= i <= d["end"] for i in shown[d["path"]])
    }
    return {
        "input": tokens,
        "lines": lines,
        "definitions": defs,
        "reads": dict(cnt),
        "maps": changed_files,
    }


def summarize(rows, ids):
    result = {}
    for arm in ARMS:
        report = Counter()
        affected = set()
        for k in ids:
            old = rows[k]["original"]
            new = rows[k][arm]
            report.update(
                {
                    "tokens": new["input"],
                    "original_tokens": old["input"],
                    "retained_lines": len(old["lines"] & new["lines"]),
                    "original_lines": len(old["lines"]),
                    "retained_defs": len(old["definitions"] & new["definitions"]),
                    "original_defs": len(old["definitions"]),
                }
            )
            report.update(new["reads"])
            affected.update(new["maps"])
        result[arm] = {
            **dict(report),
            "saved_input_pct": 100 * (1 - report["tokens"] / report["original_tokens"]),
            "line_retention_pct": 100
            * report["retained_lines"]
            / report["original_lines"]
            if report["original_lines"]
            else None,
            "definition_retention_pct": 100
            * report["retained_defs"]
            / report["original_defs"]
            if report["original_defs"]
            else None,
            "map_files": sorted(affected),
        }
    return result


async def repository(n):
    selected = read(cohort.OUT / n / "config.json")["cohort"]
    _, prior, alltasks = effort_pool.sources(n)
    addresses = read(address_study.OUT / n / "addresses.json")
    starts = defaultdict(set)
    for path, line, _ in addresses:
        starts[path].add(line)
    starts = {p: sorted(v) for p, v in starts.items()}

    async def one(k):
        t = alltasks[k]
        ep = ag.load_trace(
            ag.trace_path(worked_pool.source_dir(n, prior["tasks"][k]), t, 0)
        )
        original = await replay(n, t, ep, "original", starts)
        variants = await run_all([replay(n, t, ep, a, starts) for a in ARMS[1:]])
        return k, dict(zip(ARMS, [original, *variants], strict=True))

    rows = dict(await run_all([one(k) for k in sorted(selected)]))
    totals = summarize(rows, list(rows))
    first = totals["generic"]
    second = totals["studied"]
    comparable = (
        second["saved_input_pct"] >= first["saved_input_pct"]
        and second["line_retention_pct"] > first["line_retention_pct"]
    )
    greater = (
        second["saved_input_pct"] >= first["saved_input_pct"] + 2
        and second["line_retention_pct"] >= first["line_retention_pct"] - 2
    )
    passing = (
        second.get("map", 0) >= 4
        and len(second["map_files"]) >= 3
        and second["saved_input_pct"] >= 8
        and second["line_retention_pct"] >= 85
        and second["definition_retention_pct"] >= 90
        and (comparable or greater)
    )
    byfile = {
        f: summarize(rows, [k for k in rows if selected[k]["file"] == f])
        for f in sorted({x["file"] for x in selected.values()})
    }
    freeze(
        OUT / n / "result.json",
        {
            "histories": len(rows),
            "totals": totals,
            "source_files": byfile,
            "passes": bool(passing),
        },
    )
    print(n, totals["studied"], "pass", passing, flush=True)
    return passing


async def main():
    checks = await run_all([repository(n) for n in ag.REPOS])
    freeze(
        OUT / "analysis/decision.json",
        {
            "by_repository": dict(zip(ag.REPOS, checks, strict=True)),
            "advance": all(checks),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
