"""Probe: does the notebook still find a development question's code when the question is put in other words?
The unstudied model rewrites each question (a measurement on development questions; nothing is trained on it)."""
import asyncio, json, statistics as st, sys
from pathlib import Path
from dotenv import load_dotenv
from ...config import MODEL, ROOT
from ...llm import LLM, Throttle
from ...notebook import Notebook

OUT = Path(sys.argv[1])  # e.g. a file in the scratchpad: development questions reworded, never committed
STYLES = {
    "short": "Rewrite the question below the way a busy developer would type it into a chat box: two or three plain "
             "sentences, no back-story, keeping what is being asked for. Use your own words. Do not add any file, "
             "function or class name that the original does not contain. Reply with the rewritten question only. "
             "No tools are available.",
    "reworded": "Rewrite the question below in different words, as another person describing the same problem would "
                "put it: the same requirements, a different voice and vocabulary, about the same length. Do not add "
                "any file, function or class name that the original does not contain. Reply with the rewritten "
                "question only. No tools are available."}

def covered(nb, ev, hits):
    n = 0
    for path, lo, hi in ev:
        lines = set(range(lo, hi + 1)); seen = set()
        for i in hits:
            c = nb.chunks[i]
            if c["path"] == path: seen |= lines & set(range(c["start"], c["start"] + len(c["lines"])))
        n += 2 * len(seen) >= len(lines)
    return n / len(ev)

async def main():
    load_dotenv(ROOT / ".env")
    llm = LLM(MODEL, Throttle(24))
    done = {(r["codebase"], r["id"], r["style"]): r for r in map(json.loads, open(OUT))} if OUT.exists() else {}
    dev = [(cb, q) for cb in ("commerce", "openbot") for d in ("a", "b") for q in map(json.loads, open(ROOT / "devsets" / d / f"{cb}.jsonl"))]
    async def one(cb, q, style):
        if (cb, q["id"], style) in done: return
        async with llm.throttle:
            message, _ = await llm.chat([{"role": "system", "content": STYLES[style]}, {"role": "user", "content": q["question"]}], None)
        row = {"codebase": cb, "id": q["id"], "style": style, "text": (message.get("content") or "").strip()}
        done[cb, q["id"], style] = row
        with open(OUT, "a") as f: f.write(json.dumps(row) + "\n")
    await asyncio.gather(*(one(cb, q, s) for cb, q in dev for s in STYLES))
    for cb in ("commerce", "openbot"):
        nb = Notebook.of(cb); plain = Notebook.of(cb, ())
        for style in ("as written", *STYLES):
            rows = []; lens = []
            for c, q in dev:
                if c != cb: continue
                text = q["question"] if style == "as written" else done[cb, q["id"], style]["text"]
                if not text: continue
                ev = [(e["path"], e["start_line"], e["end_line"]) for e in q["evidence"]]
                pages = nb.pages(nb.rank(text), 2); pp = plain.pages(plain.rank(text), 1)
                rows.append((covered(nb, ev, pages[0]), covered(nb, ev, [i for p in pages[:2] for i in p]), covered(plain, ev, pp[0])))
                lens.append(len(text))
            print(f"{cb:9s} {style:11s} ({len(rows)} questions, {st.fmean(lens):,.0f} characters): one result {100*st.fmean(r[0] for r in rows):5.1f}% | two {100*st.fmean(r[1] for r in rows):5.1f}% | code-only keys, one result {100*st.fmean(r[2] for r in rows):5.1f}%")

asyncio.run(main())
