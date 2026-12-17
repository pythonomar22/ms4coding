"""Compare stopping at an actual source read with the remaining on-policy search history."""

import argparse
import asyncio
import json
import re

import tinker
from dotenv import load_dotenv

from ..agent import _estimated_tokens, _view
from ..config import MODEL, ROOT
from ..practice import mutation
from . import agreement as ag
from . import effort_pool as pool
from . import worked_pool
from ..train import evidence, render
from .opening_query import freeze
from .paired_behavior import run_all
from .study_trace_coverage import line_map

OUT = ROOT / "runs/train/search-after-first-read-v1"
END = "Please finish now with your answer to the original question using the information already available, without calling more tools."
ALLOWED = {
    "commerce": {
        "load_occupancy",
        "MockRetail",
        "apply_campaign_item",
        "MockTicketing.get_orders",
        "enrich_metrics",
        "enrich_products",
        "_enrich",
        "MockRetailMerchant.home_insights",
        "MockRetail.review_aspects",
        "MockTravel.recent_orders",
        "MockTelecomMerchant.all_listings",
        "_enrich_partial",
        "partial_comparison",
        "search_result_header",
        "partial_digest",
        "enrich_change_preview",
        "partial_change_preview",
        "comparison_price_delta",
        "filter_listings",
        "orders_for",
    },
    "openbot": {
        "summariseClaimedChannels",
        "offerDueRoutines",
        "textOf",
        "decodeCursor",
        "describeCron",
        "iso",
        "ordinal",
        "createVoiceSessionStore.summarize",
        "RoutineNotFoundError.constructor",
        "parseVoiceSessionInput",
    },
}
STOP = {
    "from",
    "with",
    "this",
    "that",
    "than",
    "were",
    "would",
    "should",
    "could",
    "when",
    "what",
    "which",
    "only",
    "return",
    "returns",
    "result",
    "list",
    "string",
    "given",
    "case",
    "cases",
    "function",
    "code",
    "repository",
    "write",
    "program",
    "input",
    "inputs",
    "output",
    "outputs",
    "each",
    "first",
    "last",
    "must",
    "class",
    "import",
    "export",
    "const",
    "async",
    "interface",
    "takes",
    "value",
    "values",
    "none",
    "true",
    "false",
}
DECL = re.compile(
    r"\b(?:def|class|function|interface|type|enum|const)\s+([a-zA-Z_$][\w$]*)"
)
IDENT = re.compile(r"[A-Za-z_$][\w$]*")


def words(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]+", s)
        if len(w) >= 4 and w.lower() not in STOP
    }


def first_read(ep):
    messages = ep.messages
    count = 0
    call = 0
    i = 2
    while i < len(messages) and messages[i]["role"] == "assistant":
        call += 1
        i += 1
        start = i
        while i < len(messages) and messages[i]["role"] == "tool":
            if not messages[i]["content"].startswith("Not executed:"):
                count += 1
            i += 1
        reads = [
            m
            for m in messages[start:i]
            if evidence.READ.fullmatch(m["content"].partition("\n")[0])
            and line_map([m])
        ]
        if reads and count < 5:
            return messages[:i], ep.calls[:call], count, reads
    return None


def flags(task, part):
    messages, _, _, reads = part
    names = set()
    for m in reads:
        for line in m["content"].splitlines()[1:]:
            if evidence.NUMBERED.match(line):
                names.update(DECL.findall(line))
    ids = {x.casefold() for x in IDENT.findall(task.question)}
    qterms = words(task.question)
    files = line_map(messages)

    def touched(d):
        return any(d["start"] <= x <= d["end"] for x in files.get(d["path"], ()))

    return {
        "named": any(
            len(x) >= 4 and x.casefold() not in STOP and x.casefold() in ids
            for x in names
        ),
        "words": len(words(" ".join(names)) & qterms) >= 2,
        "all_seen": all(touched(d) for d in task.defs),
        "any_seen": any(touched(d) for d in task.defs),
    }


def final_prompt(messages, calls):
    joined = messages + [{"role": "user", "content": END}]
    outputs = sum(m["role"] == "tool" for m in joined)
    elided = calls[-1].elided
    while (
        elided < outputs and _estimated_tokens(_view(joined, elided)) > ag.WINDOW // 2
    ):
        elided += 1
    while True:
        ids, parser = render.conversation(_view(joined, elided), None, effort=900)
        if len(ids) < ag.WINDOW or elided == outputs:
            break
        elided += 1
    if len(ids) >= ag.WINDOW:
        raise ValueError("No room to answer")
    return ids, parser


def setup(n):
    _, prior, pop = pool.sources(n)
    allowed = {k: t for k, t in pop.items() if t.defs[0]["qual"] in ALLOWED[n]}
    wit = pool.source_witnesses(n, {k: prior["tasks"][k] for k in allowed})
    ranked = sorted(allowed, key=lambda k: ag.seed("first-read-stop-eligible", n, k))
    selected = {}
    seen = set()
    for k in ranked:
        d = allowed[k].defs[0]
        if (
            wit[k]["status"] == "calibrated"
            and d["id"] not in seen
            and len(selected) < 16
        ):
            selected[k] = allowed[k]
            seen.add(d["id"])
    existing = json.loads((pool.OUT / n / "config.json").read_text())
    cases = {}
    records = {}
    prompts = {}
    views = {}
    cohort = {}
    for k, t in selected.items():
        ep = ag.load_trace(
            ag.trace_path(worked_pool.source_dir(n, prior["tasks"][k]), t, 0)
        )
        if (
            ep.failed
            or ep.tool_calls != 5
            or ep.calls[-1].tools
            or ep.messages[-2]["role"] != "user"
        ):
            raise ValueError("Missing archived terminal state")
        original = render.conversation(
            _view(ep.messages[:-1], ep.calls[-1].elided), None, effort=900
        )[0]
        if (
            original != ep.calls[-1].prompt
            or pool.token_digest(original)
            != existing["tasks"][k]["views"]["5"]["prompt_sha256"]["900"]
        ):
            raise ValueError("Native terminal prompt mismatch")
        prefix = first_read(ep)
        cohort[k] = {
            "primary": t.defs[0]["id"],
            "file": t.defs[0]["path"],
            "decision": prefix is not None,
        }
        if prefix is None:
            continue
        cases[k] = t
        cohort[k].update(flags(t, prefix), used=prefix[2])
        rec = {"multi": len({d["path"] for d in t.defs}) > 1, "views": {}}
        for b, (messages, calls) in {
            1: prefix[:2],
            5: (ep.messages[:-2], ep.calls[:-1]),
        }.items():
            ids, parser = final_prompt(messages, calls)
            prefix_input = sum(len(c.prompt) for c in calls)
            prefix_output = sum(len(c.tokens) for c in calls)
            views[k, b] = (prefix_input, prefix_output)
            prompts[k, b, 900] = (ids, parser)
            rec["views"][str(b)] = {
                "prefix_input": prefix_input,
                "prefix_output": prefix_output,
                "prompt_sha256": {"900": pool.token_digest(ids)},
                "seeds": existing["tasks"][k]["views"]["5"]["seeds"],
            }
        records[k] = rec
    cfg = {
        "model": MODEL,
        "cohort": cohort,
        "eligible": sorted(allowed),
        "allowlist": sorted(ALLOWED[n]),
        "pool_sha256": prior["pool_sha256"],
        "window": ag.WINDOW,
        "cap": ag.CAP,
        "efforts": [900],
        "draws": 3,
        "temperature": 1,
        "close": END,
        "tasks": records,
    }
    return cfg, cases, prompts, views, wit


async def main(manifest):
    configs = {n: setup(n) for n in ag.REPOS}
    for n, (cfg, *_) in configs.items():
        freeze(OUT / n / "config.json", cfg)
        print(
            n,
            len(cfg["cohort"]),
            "selected;",
            len(cfg["tasks"]),
            "decisions in",
            len({cfg["cohort"][k]["file"] for k in cfg["tasks"]}),
            "files",
            flush=True,
        )
    if manifest:
        return
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    try:
        await run_all(
            [
                pool.collect(
                    n, s, directory=OUT, build=configs.__getitem__, budgets=(1, 5)
                )
                for n in ag.REPOS
            ]
        )
    finally:
        mutation.Copies.remove_all()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(p.parse_args().manifest_only))
