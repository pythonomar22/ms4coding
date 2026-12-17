"""Diagnostic (dev sets only, no evidence used): what if the adapter's first move read its own most frequent guesses?
For each dev question the adapter's first move is sampled K times; the windows are ranked by how many samples
asked for them (overlapping windows of a file count as one); the top N become one scripted first move, and the
adapter answers from it. The ceiling of teaching the adapter to read its top-N in one move.

usage: consensus_move.py <codebase> <devset dir> <run name> <tinker://adapter> [N=5] [K=5] [rollouts=3]
"""
import asyncio, collections, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from tinker import types
from dotenv import load_dotenv
from studybench import agent
from studybench.config import CODEBASES
from studybench.tools import SCHEMAS
from studybench.train import episode, render, search_probe, study_exam


def ranked(samples, n):
    """Windows of the sampled moves, most-requested first: [(path, lo, hi)], overlapping windows of a file merged."""
    groups = []  # [path, lo, hi, {sample indexes}]
    for i, reads in enumerate(samples):
        for path, lo, hi in reads:
            for g in groups:
                if g[0] == path and lo <= g[2] and g[1] <= hi and (min(hi, g[2]) - max(lo, g[1])) * 2 >= min(hi - lo, g[2] - g[1]):
                    g[3].add(i); break
            else:
                groups.append([path, lo, hi, {i}])
    groups.sort(key=lambda g: -len(g[3]))
    return [(g[0], g[1], g[2]) for g in groups[:n]]


async def main(name, devdir, run, adapter, n, k, rollouts):
    load_dotenv(ROOT / ".env")
    qs = [json.loads(l) for l in open(Path(devdir) / f"{name}.jsonl")]
    sampler = await tinker.ServiceClient().create_sampling_client(model_path=adapter)
    out = ROOT / "runs" / run / "trials" / name / "nostudy" / "k5"
    out.mkdir(parents=True, exist_ok=True)
    gate, stats = asyncio.Semaphore(24), collections.Counter()

    async def first_move(q, seed):
        messages = episode.opening(name, q["question"], 5)
        ids, parser = render.conversation(messages, SCHEMAS)
        res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
            max_tokens=2000, temperature=1.0, stop=render.STOP, seed=seed))
        toks = list(res.sequences[0].tokens)
        return search_probe.requested(render.reply(parser, toks, turn=1)), len(ids), len(toks)

    async def one(q, r):
        path = out / f"{q['id']}__r{r}.json"
        if path.exists():
            return
        seed = int.from_bytes(hashlib.sha256(f"{q['id']}|{r}|consensus".encode()).digest()[:4], "big") % 2**30
        t0 = time.time()
        async with gate:
            samples = await asyncio.gather(*(first_move(q, seed + j) for j in range(k)))
            windows = ranked([s[0] for s in samples], n)
            if not windows:
                stats["no reads"] += 1
                return
            spans = [{"path": p, "start": lo, "end": hi} for p, lo, hi in windows]
            move = study_exam.turn(study_exam.LEAD, [f"{p} (lines {lo}-{hi})" for p, lo, hi in windows],
                                   [{"path": p, "start_line": lo, "end_line": hi} for p, lo, hi in windows])
            ep = await episode.play(sampler, name, q["question"], 5, 40_000, 65_536, first_turn=move, seed=seed + 50,
                                    record_api_errors=True)
        ev = [search_probe.span(e) for e in q["evidence"]]
        stats["spans"] += len(ev); stats["shown"] += search_probe.shown(ev, windows)[1]; stats["reads"] += len(windows); stats["n"] += 1
        # cost as if the move had been the adapter's own single call: one sampled move's prompt and tokens
        path.write_text(json.dumps({"codebase": name, "condition": "nostudy", "budget": "k5", "question_id": q["id"],
            "topic": q["topic"], "rollout": r, "exam": "dev", "input_tokens": ep.input_tokens + samples[0][1],
            "output_tokens": ep.output_tokens + samples[0][2], "cached_tokens": 0, "tool_calls": ep.tool_calls,
            "model_calls": len(ep.calls) + 1, "nudges": 0, "seconds": round(time.time() - t0, 1), "answer": ep.answer,
            "calls": [{"finish_reason": "length" if ep.truncated else "stop"}], "messages": ep.messages}))
    await asyncio.gather(*(one(q, r) for q in qs for r in range(rollouts)))
    print("done", name, run, f"reads {stats['reads'] / max(1, stats['n']):.1f}, evidence spans shown {stats['shown'] / max(1, stats['spans']):.0%}", dict(stats))

a = sys.argv
asyncio.run(main(a[1], a[2], a[3], a[4], int(a[5]) if len(a) > 5 else 5, int(a[6]) if len(a) > 6 else 5, int(a[7]) if len(a) > 7 else 3))
