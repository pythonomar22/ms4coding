"""Diagnostic: does the judge's score need the answer's prose at its length? Each k5 answer of a development run is
copied with its explanation rewritten by the base model in at most WORDS words (the program untouched), into a new
run directory to be graded. usage: short_prose.py <codebase> <run> <new run> [words] [concurrency]"""
import asyncio, glob, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from dotenv import load_dotenv
from studybench.config import MODEL
from studybench.train import render, study_exam

ASK = """Below is the explanation part of an answer about a code repository. Rewrite it in at most {words} words. \
Keep every statement of what the code does: the rule, each case's outcome, and the exact names, values and messages \
it gives. Drop repetition, anything that restates the question, and talk about the program. Add nothing. Reply with \
the rewritten explanation only.

{prose}"""

async def main(name, run, new, words, conc):
    load_dotenv(ROOT / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    gate = asyncio.Semaphore(conc); out = ROOT / "runs" / new / "trials" / name / "nostudy" / "k5"; out.mkdir(parents=True, exist_ok=True)
    stats = []
    async def one(f):
        path = out / Path(f).name
        if path.exists(): return
        t = json.load(open(f)); ans = t["answer"]
        m = re.search(r"```", ans)
        prose, rest = (ans[:m.start()], ans[m.start():]) if m else (ans, "")
        if len(prose.split()) <= words: short = prose
        else:
            async with gate:
                reply = await study_exam.say(sampler, [{"role": "user", "content": ASK.format(words=words, prose=prose.strip())}], 5, 200, 2500)
            short = ((reply or {}).get("content") or prose).strip() + "\n\n"
            if len(short.split()) > 1.4 * words: short = prose
        saved = len(render.prompt_tokens(prose)[0]) - len(render.prompt_tokens(short)[0])
        stats.append((len(prose.split()), len(short.split()), saved))
        t["answer"] = short + rest; t["output_tokens"] = t["output_tokens"] - max(0, saved); t["messages"] = t["messages"][:2]
        path.write_text(json.dumps(t))
    await asyncio.gather(*(one(f) for f in sorted(glob.glob(str(ROOT / "runs" / run / "trials" / name / "nostudy" / "k5" / "*.json")))))
    if stats:
        n = len(stats); print(f"{n} answers: prose {sum(s[0] for s in stats) / n:.0f} -> {sum(s[1] for s in stats) / n:.0f} words, {sum(s[2] for s in stats) / n:.0f} tokens saved an answer")
asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 110, int(sys.argv[5]) if len(sys.argv) > 5 else 8))
