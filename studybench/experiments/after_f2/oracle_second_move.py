"""Diagnostic (privileged, dev sets only): the ceiling of a learned second search move. The adapter plays a dev
question at k5; after its own first move, an oracle second move reads the evidence its reads missed (as many windows
as the budget has left); the adapter then goes on by itself. Writes exam-style trial files (budget k5).

usage: oracle_second_move.py <codebase> <devset dir> <run name> <tinker://adapter> [rollouts]
"""
import asyncio, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from dotenv import load_dotenv
from studybench.tools import SCHEMAS
from studybench.train import episode, render, search_probe, study_exam

BUDGET = 5


async def main(name, devdir, run, adapter, rollouts):
    load_dotenv(ROOT / ".env")
    qs = [json.loads(l) for l in open(Path(devdir) / f"{name}.jsonl")]
    sampler = await tinker.ServiceClient().create_sampling_client(model_path=adapter)
    out = ROOT / "runs" / run / "trials" / name / "nostudy" / "k5"
    out.mkdir(parents=True, exist_ok=True)
    gate, stats = asyncio.Semaphore(32), {"second": 0, "none missed": 0, "no budget": 0, "no first move": 0}

    async def one(q, r):
        path = out / f"{q['id']}__r{r}.json"
        if path.exists():
            return
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|{r}".encode()).digest()[:4], "big") % 2**30
        t0 = time.time()
        async with gate:
            ep = await episode.play(sampler, name, q["question"], BUDGET, 40_000, 65_536, seed=seed, record_api_errors=True)
            first = ep.messages[2] if len(ep.messages) > 2 else {}
            n = len(first.get("tool_calls") or [])
            spans = [{"path": e["path"], "start": e["start_line"], "end": e["end_line"]} for e in q["evidence"]]
            reads = search_probe.requested(first)
            missed = [s for s in spans if search_probe.shown([(s["path"], s["start"], s["end"])], reads)[1] == 0]
            if not n:
                stats["no first move"] += 1
            elif not missed:
                stats["none missed"] += 1
            elif n >= BUDGET:
                stats["no budget"] += 1
            else:
                windows = study_exam.reads(name, missed)[:BUDGET - n]
                move = study_exam.turn("Still needed: ", [text for _, text in study_exam.located(name, missed)], windows, first_id=10)
                messages = ep.messages[:3 + n] + [move]
                for tc in move["tool_calls"]:
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content":
                                     await episode.repo(name).call(tc["function"]["name"], tc["function"]["arguments"])})
                # what the second move would have cost: its prompt (the conversation after the first reads) and its tokens
                ids, _ = render.conversation(ep.messages[:3 + n], SCHEMAS)
                made = render.conversation(ep.messages[:3 + n] + [move], SCHEMAS)[0]
                scripted = episode.Call(ids, made[len(ids):], [], False, True)
                prefix = episode.Episode(messages, [ep.calls[0], scripted], tool_calls=n + len(windows))
                ep = await episode.play(sampler, name, q["question"], BUDGET, 40_000, 65_536, seed=seed + 7,
                                        prefix=prefix, record_api_errors=True)
                stats["second"] += 1
        path.write_text(json.dumps({"codebase": name, "condition": "nostudy", "budget": "k5", "question_id": q["id"],
            "topic": q["topic"], "rollout": r, "exam": "dev", "input_tokens": ep.input_tokens, "output_tokens": ep.output_tokens,
            "cached_tokens": 0, "tool_calls": ep.tool_calls, "model_calls": len(ep.calls), "nudges": 0,
            "seconds": round(time.time() - t0, 1), "answer": ep.answer, "missed": len(missed), "first_reads": n,
            "calls": [{"finish_reason": "length" if ep.truncated else "stop"}], "messages": ep.messages}))
    await asyncio.gather(*(one(q, r) for q in qs for r in range(rollouts)))
    print("done", name, run, stats)

asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 3))
