"""Construct disjoint-definition open-ended questions with fixed named and unnamed twins."""

import argparse
import asyncio
import json
import re
from collections import defaultdict
from statistics import fmean

import tinker
from dotenv import load_dotenv

from .. import grade
from ..config import CODEBASES, MODEL, ROOT
from ..practice import graph
from ..practice.corpus import CORPORA
from . import agreement, source_notes
from ..train import dependence
from . import (
    explanation_pool as pool,
)
from . import (
    selective_notes as method,
)
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/paired-behavior-v1"
ALLOW = {
    "commerce": [
        "MemoryRuntime.tier_one",
        "render_memory_block",
        "select_tier_one_facts",
        "enrich_partial",
        "run_presentation",
        "AgentEvent.progress",
        "AgentEvent.tool_result",
        "latest_user_text",
        "latest_exchange",
        "transcript_text",
        "apply_campaign_item",
        "change_pct",
        "filter_listings",
        "metric_window",
        "promotion_targets",
        "stage_campaign",
        "find_product",
        "matches_attribute_filters",
        "newest_orders",
        "options_of",
        "orders_for",
        "rank_products",
        "redate_in_flight_orders",
        "search_help",
        "within_price_and_rating",
        "MockTicketing.recent_orders",
        "shift_event_dates",
        "TicketingEngine.remaining",
        "MockRetailMerchant.all_listings",
        "MockRetailMerchant.get_listing",
        "MockRetailMerchant.get_pricing_context",
        "MockRetailMerchant.home_insights",
        "MockRetailMerchant.kpi_trends",
        "MockRetail._stamp_delivery_promises",
        "MockRetail.get_fulfillment_options",
        "MockRetail.listing_of",
        "MockRetail.recent_orders",
        "MockRetail.review_aspects",
        "MockTelecomMerchant.get_listing",
        "MockTelecomMerchant.plan_mix_rows",
        "MockTelecom.get_fulfillment_options",
        "MockTravel.get_fulfillment_options",
        "MockTravel.recent_orders",
        "MockTravel.units_left_on",
        "load_occupancy",
        "shift_availability",
        "comparison_price_delta",
        "enrich_comparison",
        "enrich_order_status",
        "enrich_products",
        "partial_comparison",
        "partial_guide",
        "partial_plan",
        "partial_products",
        "cart_line_payload",
        "compact_product",
        "order_payload",
        "orders_payload",
        "policies_payload",
        "product_details_payload",
        "search_result_header",
        "variant_row",
    ],
    "openbot": [
        "textOf",
        "createChannelEventHub.connectionCount",
        "createChannelEventHub.deliver",
        "offerChannelsAwaitingSummary",
        "summariseClaimedChannels",
        "describeCron",
        "isKnownTimeZone",
        "ordinal",
        "weekdays",
        "createRoutineStore.advanceNextRun",
        "createRoutineStore.create",
        "createRoutineStore.finishRun",
        "createRoutineStore.insertRun",
        "createRoutineStore.lastSweptAt",
        "createRoutineStore.listFor",
        "createRoutineStore.markUnschedulable",
        "createRoutineStore.routineForFiring",
        "createRoutineStore.runContext",
        "createRoutineStore.update",
        "validInstruction",
        "offerDueRoutines",
    ],
}
AUTHOR = (
    pool.AUTHOR
    + """ The colleague only knows the product, not function names. Describe a concrete situation in the product. Use no code identifiers, raw file names or paths in the QUESTION. Do not refer to 'this function', 'the provided code' or an unspecified helper. In the gold and rubric, keep only behavior that the source actually establishes. Use no unprovided dates or example inputs. A result that is formatted as text is different from a whole record."""
)
REVIEW = (
    pool.REVIEW
    + """ Also return a boolean field identifiable. It is true only if the question identifies its product scenario clearly enough for a colleague who cannot see the source and does not know this function name. Reject vague 'this function' questions, assumptions about a date or data not supplied, and claims that require unseen helper implementations. Treat the supplied evidence as the authority."""
)


def design(name):
    allowed = set(ALLOW[name])
    old = {r["definition"] for r in pool.sites(name).values()}
    paths = set(pool.read(source_notes.OUT / name / "config.json")["paths"])
    bank = method.bank_for(name)
    nodes = graph.load(name)["nodes"]
    groups = defaultdict(list)
    for l in CORPORA[name].out("catalog", "verified.jsonl").read_text().splitlines():
        r = json.loads(l)
        k = r["def"]
        if (
            k in nodes
            and k not in old
            and nodes[k]["qual"] in allowed
            and r["path"] in paths
            and r["decisive"]
            and not r["problems"]
        ):
            groups[k].append(r)
    frame = {
        k: {"qual": nodes[k]["qual"], "record_in_bank": k in bank}
        for k in sorted(groups)
    }
    sites = {}
    for covered in (False, True):
        choices = [k for k in groups if (k in bank) == covered]
        for k in sorted(
            choices, key=lambda k: (agreement.seed("paired-site-v1", name, k), k)
        )[:12]:
            r = min(
                groups[k],
                key=lambda r: (
                    agreement.seed("paired-fact-v1", name, k, r["line"], r["kind"]),
                    r["line"],
                    r["kind"],
                ),
            )
            src = (CORPORA[name].repo / r["path"]).read_text()
            lo = max(r["start"], r["line"] - 32)
            hi = min(r["end"], r["line"] + 32)
            sites[dependence.digest(k)[:20]] = {
                "definition": k,
                "qual": nodes[k]["qual"],
                "path": r["path"],
                "line": r["line"],
                "start": lo,
                "end": hi,
                "source_sha256": dependence.digest(src),
                "excerpt": "\n".join(src.splitlines()[lo - 1 : hi]),
                "fact": r["fact"],
                "covered": covered,
            }
    return {
        "model": MODEL,
        "commit": CODEBASES[name].commit,
        "frame": frame,
        "sites": sites,
        "author": AUTHOR,
        "review": REVIEW,
    }


def is_unnamed(q, qual):
    if re.search(r"`|[/\\]|\w_\w|[a-z][A-Z]|\.(?:py|ts)\b", q):
        return False
    return not method.named_hits({"record": {"qual": qual}}, q) and not re.search(
        r"\b" + re.escape(qual.rsplit(".", 1)[-1]) + r"\b", q, re.IGNORECASE
    )


async def author(name, sampler):
    root = OUT / name
    cfg = design(name)
    freeze(root / "config.json", cfg)
    sites = cfg["sites"]
    keys = {(k,) for k in sites}
    dest = root / "items.jsonl"
    old = ledger(dest, ["id"], keys)

    async def one(k, site):
        evidence = f"Repository: {name}\nFunction: {site['qual']}\nVerified observation: {site['fact']}\nSource:\n{site['excerpt']}"
        calls = []
        for j in range(2):
            prompt = AUTHOR + "\n\n" + evidence
            if j:
                prompt += "\nThe earlier draft violated the unnamed-question or literal-quote requirement. Use natural product language, without spelling the function name."
            a, u = await pool.completion(
                sampler,
                prompt,
                agreement.seed("paired-author", name, k, j),
                temperature=0.35,
            )
            obj = pool.parse_json(a)
            calls.append({"usage": u, "answer": a})
            if (
                not u["cut"]
                and pool.validate_draft(obj, site)
                and is_unnamed(obj["question"], site["qual"])
            ):
                break
        else:
            agreement.append(dest, {"id": k, "stage": "invalid_draft", "calls": calls})
            return
        a, u = await pool.completion(
            sampler,
            REVIEW + "\n\n" + evidence + "\nDraft: " + json.dumps(obj),
            agreement.seed("paired-review", name, k),
        )
        review = pool.parse_json(a)
        calls.append({"usage": u, "answer": a})
        ok = (
            not u["cut"]
            and isinstance(review, dict)
            and all(
                review.get(s) is True
                for s in (
                    "neutral",
                    "supported",
                    "relevant",
                    "wrong_foil",
                    "identifiable",
                )
            )
        )
        variants = {}
        for label in ("named", "unnamed"):
            item = pool.question(k + "-" + label, site, obj)
            if label == "named":
                item["question"] = (
                    item["question"].strip() + f" I’m asking about `{site['qual']}`."
                )
            variants[label] = item
        agreement.append(
            dest,
            {
                "id": k,
                "stage": "accepted" if ok else "review_rejected",
                "calls": calls,
                "variants": variants,
            },
        )

    await run_all([one(k, site) for k, site in sites.items() if (k,) not in old])
    rows = ledger(dest, ["id"], keys)
    if rows.keys() != keys:
        raise ValueError("Incomplete question construction")
    questions = {
        q["id"]: q
        for _, r in sorted(rows.items())
        if r["stage"] == "accepted"
        for q in r["variants"].values()
    }
    freeze(root / "questions.json", questions)
    ck = {
        (k, t)
        for k in questions
        for t in ("gold", "foil", "partial")
        if t != "partial" or k.endswith("-unnamed")
    }
    path = root / "calibration.jsonl"
    prev = ledger(path, ["id", "kind"], ck)

    async def score(k, t):
        q = questions[k]
        answer = {
            "gold": q["gold_answer"],
            "foil": q["wrong"],
            "partial": q["rubric"][0]["statement"],
        }[t]
        res = await grade.grade(pool.Judge(sampler), CODEBASES[name], q, answer)
        agreement.append(path, {"id": k, "kind": t, **res})

    await run_all([score(k, t) for k, t in sorted(ck - prev.keys())])
    scores = ledger(path, ["id", "kind"], ck)
    if scores.keys() != ck:
        raise ValueError("Incomplete rubric calibration")
    av = (
        {
            kind: fmean(r["score"] / 100 for (k, t), r in scores.items() if t == kind)
            for kind in ("gold", "foil", "partial")
        }
        if scores
        else {}
    )
    separate = (
        {
            label: {
                kind: fmean(
                    r["score"] / 100
                    for (k, t), r in scores.items()
                    if k.endswith("-" + label) and t == kind
                )
                for kind in ("gold", "foil")
            }
            for label in ("named", "unnamed")
        }
        if scores
        else {}
    )
    result = {
        "frame": len(cfg["frame"]),
        "selected": len(keys),
        "accepted": len(questions) // 2,
        "calibration": av,
        "variants": separate,
        "advance": len(questions) >= 12
        and all(s["gold"] >= 0.9 and s["foil"] <= 0.15 for s in separate.values())
        and 0.25 <= av["partial"] <= 0.75,
    }
    freeze(root / "calibration.json", result)
    print(name, result, flush=True)
    return result


async def run_all(calls):
    result = await asyncio.gather(*calls, return_exceptions=True)
    for r in result:
        if isinstance(r, BaseException):
            raise r
    return result


async def main(manifest):
    for n in agreement.REPOS:
        cfg = design(n)
        freeze(OUT / n / "config.json", cfg)
        print(n, len(cfg["frame"]), len(cfg["sites"]), flush=True)
    if manifest:
        return
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    results = await run_all([author(n, sampler) for n in agreement.REPOS])
    freeze(
        OUT / "analysis" / "calibration.json",
        {
            "repositories": dict(zip(agreement.REPOS, results, strict=True)),
            "advance": all(r["advance"] for r in results),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(p.parse_args().manifest_only))
