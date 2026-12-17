"""Probe: how much of a studied note fact does a model reproduce when asked the fact's question closed book?
usage: recall_notes.py <codebase> <n> [tinker://adapter]   (no adapter: the base model, the floor)"""
import asyncio, json, random, re, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from tinker import types
from dotenv import load_dotenv
from studybench.config import MODEL, ROOT
from studybench.train import render, study_set

KEY = re.compile(r"`[^`]+`|'[^']+'|\"[^\"]+\"|\b\d+(?:\.\d+)?\b|\b[A-Za-z]+_[A-Za-z_]+\b|\b[a-z]+[A-Z][A-Za-z]+\b|\b[A-Z][a-z]+[A-Z][A-Za-z]+\b")
def keys(text): return {k.strip("`'\"").lower() for k in KEY.findall(text)}

async def main(name, n, adapter):
    load_dotenv(ROOT / ".env")
    ex = [e for e in await study_set.examples(name, ("notes",)) if e.kind in ("note-question", "note-situation")]
    pick = random.Random(11).sample(ex, n)
    service = tinker.ServiceClient()
    sampler = await (service.create_sampling_client(model_path=adapter) if adapter else service.create_sampling_client(base_model=MODEL))
    gate = asyncio.Semaphore(24)
    async def one(e):
        ids, parser = render.conversation(e.messages[:-1], None, effort=render.EFFORT)
        async with gate:
            res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
                max_tokens=1500, temperature=1.0, stop=render.STOP, seed=5))
        toks = list(res.sequences[0].tokens)
        reply = render.reply(parser, toks, turn=1)
        gold, said = e.messages[-1]["content"], reply.get("content") or ""
        k = keys(gold)
        place = e.path in (reply.get("reasoning_content") or "") + said
        return dict(kind=e.kind, id=e.id, q=e.messages[1]["content"], gold=gold, said=said, think=reply.get("reasoning_content") or "",
                    recall=(sum(x in said.lower() for x in k) / len(k)) if k else None, place=place, tokens=len(toks))
    rows = await asyncio.gather(*(one(e) for e in pick))
    for kind in ("note-question", "note-situation"):
        rs = [r for r in rows if r["kind"] == kind]
        rec = [r["recall"] for r in rs if r["recall"] is not None]
        print(f"{name} {'adapter' if adapter else 'base'} {kind}: n={len(rs)} key-term recall {st.fmean(rec):.2f} (all terms {sum(x == 1 for x in rec) / len(rec):.2f}, none {sum(x == 0 for x in rec) / len(rec):.2f}); names the right file {st.fmean(r['place'] for r in rs):.2f}; output tokens {st.fmean(r['tokens'] for r in rs):.0f}")
    json.dump(rows, open(f"{ROOT}/runs/validate/probes/recall-{name}-{'adapter' if adapter else 'base'}.json", "w"), indent=1)
asyncio.run(main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None))
