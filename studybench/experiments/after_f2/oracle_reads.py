"""Diagnostic (privileged, dev set only): the base model answering dev questions after reading exactly the evidence
spans, at a given effort. The ceiling of "recall where the code is, read it, answer". Writes exam-style trial files.

usage: oracle_reads.py <codebase> <devset dir> <run name> <effort thousandths> [rollouts] [tinker://adapter]
"""
import asyncio, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from dotenv import load_dotenv
from studybench.config import MODEL
from studybench.train import episode, study_exam

async def main(name, devdir, run, effort, rollouts, adapter=None):
    load_dotenv(ROOT / ".env")
    qs = [json.loads(l) for l in open(Path(devdir) / f"{name}.jsonl")]
    service = tinker.ServiceClient()
    sampler = await (service.create_sampling_client(model_path=adapter) if adapter else service.create_sampling_client(base_model=MODEL))
    out = ROOT / "runs" / run / "trials" / name / "nostudy" / "k5"
    out.mkdir(parents=True, exist_ok=True)
    async def one(q, r):
        path = out / f"{q['id']}__r{r}.json"
        if path.exists(): return
        spans = [{"path": e["path"], "start": e["start_line"], "end": e["end_line"]} for e in q["evidence"]]
        opening = study_exam.first_turn(name, spans)
        opening["tool_calls"] = opening["tool_calls"][:5]
        t0 = time.time()
        ep = await episode.play(sampler, name, q["question"], len(opening["tool_calls"]), 40_000, 65_536,
                                first_turn=opening, final_effort=effort, record_api_errors=True)
        path.write_text(json.dumps({"codebase": name, "condition": "nostudy", "budget": "k5", "question_id": q["id"],
            "topic": q["topic"], "rollout": r, "exam": "dev", "input_tokens": ep.input_tokens, "output_tokens": ep.output_tokens,
            "cached_tokens": 0, "tool_calls": ep.tool_calls, "model_calls": len(ep.calls), "nudges": 0,
            "seconds": round(time.time() - t0, 1), "answer": ep.answer,
            "calls": [{"finish_reason": "length" if ep.truncated else "stop"}], "messages": ep.messages}))
    await asyncio.gather(*(one(q, r) for q in qs for r in range(rollouts)))
    print("done", name, run)
asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 2, sys.argv[6] if len(sys.argv) > 6 else None))
