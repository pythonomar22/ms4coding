"""Diagnostic (privileged, dev sets only): the base model answering dev questions closed-book with the study notes
for the code the question rests on handed to it. The ceiling of "recall the right notes, then answer".

usage: oracle_notes.py <codebase> <devset dir> <run name> <effort thousandths> <facts|units> [rollouts]
  facts: the notes' facts whose lines overlap the evidence; units: summary and every fact of each unit holding evidence
"""
import asyncio, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from tinker import types
from dotenv import load_dotenv
from studybench.config import MODEL
from studybench.train import episode, render

LEAD = "\n\nFrom studying this repository you remember:\n"


def recalled(notes, q, mode):
    lines, n = [], 0
    for e in q["evidence"]:
        for u in notes:
            if u["path"] != e["path"] or u["lines"][1] < e["start_line"] or e["end_line"] < u["lines"][0]:
                continue
            facts = [f for f in u["facts"] if mode == "units" or (f["start"] <= e["end_line"] and e["start_line"] <= f["end"])]
            if mode == "units":
                lines.append(f"- `{u['path']}` (lines {u['lines'][0]}-{u['lines'][1]}): {u['summary']}")
            for f in facts:
                lines.append(f"- `{f['symbol']}` in {u['path']} (lines {f['start']}-{f['end']}): {f['fact']}")
    return list(dict.fromkeys(lines))


async def main(name, devdir, run, effort, mode, rollouts):
    load_dotenv(ROOT / ".env")
    qs = [json.loads(l) for l in open(Path(devdir) / f"{name}.jsonl")]
    notes = [json.loads(l) for l in open(ROOT / "runs" / "study" / name / "notes.jsonl")]
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    out = ROOT / "runs" / run / "trials" / name / "nostudy" / "direct"
    out.mkdir(parents=True, exist_ok=True)
    gate, sizes = asyncio.Semaphore(48), []

    async def one(q, r):
        path = out / f"{q['id']}__r{r}.json"
        if path.exists():
            return
        memory = recalled(notes, q, mode)
        sizes.append(len(memory))
        messages = episode.opening(name, q["question"], 0, system_extra=LEAD + "\n".join(memory) if memory else "")
        ids, parser = render.conversation(messages, None, effort=effort)
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|{r}".encode()).digest()[:4], "big") % 2**30
        t0 = time.time()
        async with gate:
            res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1,
                                       sampling_params=types.SamplingParams(max_tokens=min(40_000, 65_536 - len(ids)),
                                                                            temperature=1.0, stop=render.STOP, seed=seed))
        tokens = list(res.sequences[0].tokens)
        reply = render.reply(parser, tokens, turn=len(messages))
        path.write_text(json.dumps({"codebase": name, "condition": "nostudy", "budget": "direct", "question_id": q["id"],
            "topic": q["topic"], "rollout": r, "exam": "dev", "input_tokens": len(ids), "output_tokens": len(tokens),
            "cached_tokens": 0, "tool_calls": 0, "model_calls": 1, "nudges": 0, "seconds": round(time.time() - t0, 1),
            "answer": reply.get("content") or "", "notes": len(memory),
            "calls": [{"finish_reason": "stop"}], "messages": messages + [reply]}))
    await asyncio.gather(*(one(q, r) for q in qs for r in range(rollouts)))
    print("done", name, run, "notes lines per question:", sum(sizes) / max(1, len(sizes)))

asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 2))
