"""Ramp request concurrency to find the endpoint's rate limit.

usage: python -m studybench.bench [levels, default 256,1024,2048,4096] [seconds per level, default 45]
Each level keeps exactly N requests in flight; the prompt is ~1.5k input tokens with a short
reply, roughly one ReAct turn. Rate-limit responses are retried with backoff and counted.
"""
import asyncio
import sys
import time

from .config import MODEL
from .llm import LLM, Throttle

PROMPT = "Here is some code:\n" + "def f(x):\n    return x * 2 + 1\n" * 120 + "\nWhat does f compute?"


async def level(llm: LLM, n: int, seconds: float):
    before, latencies = llm.stats.copy(), []
    deadline = time.monotonic() + seconds

    async def worker():
        while time.monotonic() < deadline:
            try:
                _, record = await llm.chat([{"role": "user", "content": PROMPT}], max_tokens=1024)
                latencies.append(record["latency_s"])
            except Exception as e:
                llm.stats[f"failed:{type(e).__name__}"] += 1

    start = time.monotonic()
    await asyncio.gather(*(worker() for _ in range(n)))
    dt = time.monotonic() - start
    delta = llm.stats - before
    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else float("nan")
    errors = {k: v for k, v in delta.items() if k not in {"requests", "ok", "prompt_tokens",
                                                          "completion_tokens"}}
    print(f"concurrency={n:5d} ok/s={delta['ok'] / dt:7.2f} out_tok/s={delta['completion_tokens'] / dt:8.0f} "
          f"in_tok/s={delta['prompt_tokens'] / dt:9.0f} p50_latency={p50:5.1f}s errors={errors}", flush=True)


async def main():
    levels = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "256,1024,2048,4096").split(",")]
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 45
    llm = LLM(MODEL, Throttle(10**9))
    for n in levels:
        await level(llm, n, seconds)


if __name__ == "__main__":
    asyncio.run(main())
