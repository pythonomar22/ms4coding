"""Write complementary, compact study guides from pinned application functions."""

import ast
import asyncio
import subprocess

import tinker
from dotenv import load_dotenv

from ..config import CODEBASES, MODEL, ROOT
from ..practice.corpus import CORPORA
from . import agreement
from ..train import dependence, render
from . import explanation_pool as pool
from .opening_query import freeze, ledger
from .paired_behavior import run_all

OUT = ROOT / "runs/train/executable-rule-transfer-v1"
STUDY = """Study the following ordinary repository operation for an upcoming colleague who may ask about its behavior on new inputs. Write one compact, general entry covering the operative rule, important boundaries, typical results and any exceptions evident here. You may use at most 110 tokens of note text. Do not invent missing behavior. Return a JSON object with note (plain text) and quote (one short literal fragment of the code supporting the note)."""
COMMERCE = {
    "pickup": ("retail/api/mock_retail.py", "_STORE_OPENS _pickup_eta"),
    "dimension": ("telecom/api/plan_matrix.py", "_ALIASES _normalize_key"),
    "plan_value": ("telecom/api/plan_matrix.py", "_UNITS _format_value"),
    "nights": ("travel/api/itinerary.py", "_ISO_DATE _DAY_PAIR _parse_trip_nights"),
    "available": ("travel/api/mock_travel.py", "_available_on"),
    "cancellation": ("travel/api/mock_travel.py", "cancellation_deadline"),
    "renewal": ("telecom/api/mock_telecom.py", "_add_months"),
    "concert": ("entertainment/api/mock_ticketing.py", "redater"),
}
OPENBOT = {
    "key": ("hotkeys/hotkeys.ts", 64, 69, "keyOf"),
    "relative": ("relative-time.ts", 1, 27, "relativeTime"),
    "clip": ("voice/cut.ts", 1, 22, "openingOf / closingOf"),
    "voice_text": ("voice/agent-bridge.ts", 4, 19, "messageText"),
    "default_agent": ("agents/default-agent.ts", 3, 14, "defaultAgentProfile"),
    "activity_label": ("plugins/tool-name.ts", 12, 113, "readToolName"),
    "sidebar": ("sidebar.ts", 19, 21, "parseStoredSidebarOpen"),
    "theme": ("theme.ts", 3, 5, "parseStoredDarkTheme"),
}


def design(n):
    repo = CORPORA[n].repo
    sites = {}
    if n == "commerce":
        for family, (filename, names) in COMMERCE.items():
            path = "examples/" + filename
            src = (repo / path).read_text()
            parts = {}
            for v in ast.walk(ast.parse(src)):
                if isinstance(v, ast.FunctionDef) and v.name in names.split():
                    parts[v.name] = ast.get_source_segment(src, v)
                if isinstance(v, (ast.Assign, ast.AnnAssign)):
                    targets = v.targets if isinstance(v, ast.Assign) else [v.target]
                    for t in targets:
                        for x in ast.walk(t):
                            if isinstance(x, ast.Name) and x.id in names.split():
                                parts[x.id] = ast.get_source_segment(src, v)
            excerpt = "\n\n".join(parts[key] for key in names.split())
            sites[family] = {
                "path": path,
                "symbol": names.split()[-1],
                "excerpt": excerpt,
            }
    else:
        for family, (p, lo, hi, symbol) in OPENBOT.items():
            path = "app/src/lib/" + p
            src = (repo / path).read_text().splitlines()
            sites[family] = {
                "path": path,
                "symbol": symbol,
                "excerpt": "\n".join(src[lo - 1 : hi]),
            }
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    if not rev.startswith(CODEBASES[n].commit) or subprocess.check_output(
        ["git", "diff", "HEAD", "--", *[v["path"] for v in sites.values()]], cwd=repo
    ):
        raise ValueError(f"Source differs from pinned {n}")
    ranked = sorted(
        sites, key=lambda k: (agreement.seed("rule-guide-complement-v1", n, k), k)
    )
    return {
        "model": MODEL,
        "commit": rev,
        "instruction": STUDY,
        "sources": sites,
        "assignment": {"A": ranked[:4], "B": ranked[4:]},
    }


async def study(n, sampler, *, folder=None, config=None):
    root = folder or OUT / n
    cfg = config or await asyncio.to_thread(design, n)
    freeze(root / "study.json", cfg)
    sites = cfg["sources"]
    assigned = {k for fs in cfg["assignment"].values() for k in fs}
    path = root / "entries.jsonl"
    keys = {(k,) for k in assigned}
    old = ledger(path, ["family"], keys)

    async def one(k):
        v = sites[k]
        msg = STUDY + "\n\n" + v["path"] + " — " + v["symbol"] + "\n" + v["excerpt"]
        calls = []
        note = None
        for j in range(2):
            a, u = await pool.completion(
                sampler,
                msg,
                agreement.seed("rule-guide-author", n, k, j),
                temperature=0,
            )
            calls.append({"response": a, "usage": u})
            obj = pool.parse_json(a)
            if (
                not u["cut"]
                and isinstance(obj, dict)
                and isinstance(obj.get("note"), str)
                and 1
                <= len(render.TOKENIZER.encode_ordinary(obj["note"].strip()))
                <= 110
                and isinstance(obj.get("quote"), str)
                and 5 <= len(obj["quote"]) <= 480
                and obj["quote"] in v["excerpt"]
            ):
                note = obj["note"].strip()
                break
            msg += "\nReturn at most 110 tokens of note and a short literal quote copied from the excerpt."
        agreement.append(path, {"family": k, "note": note, "calls": calls})

    await run_all([one(k) for k in sorted(assigned) if (k,) not in old])
    entries = ledger(path, ["family"], keys)
    if entries.keys() != keys:
        raise ValueError("Study is incomplete")
    guides = {}
    for arm, fs in cfg["assignment"].items():
        notes = [
            f"{sites[k]['path']} — {sites[k]['symbol']}\n{entries[k,]['note']}"
            for k in fs
            if entries[k,]["note"]
        ]
        if not notes:
            raise ValueError("Study produced an empty guide")
        text = "\n\n".join(notes)
        guides[arm] = {
            "text": text,
            "sha256": dependence.digest(text),
            "families": [k for k in fs if entries[k,]["note"]],
            "tokens": len(render.TOKENIZER.encode_ordinary(text)),
        }
    freeze(root / "guides.json", guides)
    print(n, {k: v["tokens"] for k, v in guides.items()}, flush=True)


async def main():
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    await run_all([study(n, s) for n in agreement.REPOS])


if __name__ == "__main__":
    asyncio.run(main())
