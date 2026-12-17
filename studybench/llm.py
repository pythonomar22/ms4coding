"""Async chat client: adaptive concurrency, retries, and a usage record for every call."""
import asyncio
import os
import random
import time
from collections import Counter

import httpx
import openai
from dotenv import load_dotenv

from .config import BASE_URL, ROOT, context_tokens


class PromptTooLong(Exception):
    """HTTP 400. The server returns it, with an empty body, when the prompt exceeds the window;
    any other 400 also lands here and fails the trial once nothing is left to elide."""


class Throttle:
    """Cap on concurrent trials, lowered on rate limits (AIMD below a ceiling).

    Starts at `cap`, which is also its ceiling; every rate-limit response cuts it by 30% (at most once per 10 s),
    and every success adds 1/cap, i.e. +1 per cap-many successes, back up to the ceiling. (It used to grow without
    limit: Tinker never rate-limits, it stalls, so a run started at 48 was at 91 two hours later and a training run
    beside it at a third of its speed.)
    """

    def __init__(self, cap: int, floor: int = 4):
        self.cap, self.ceiling, self.floor, self.active = float(cap), float(cap), floor, 0
        self._cond = asyncio.Condition()
        self._last_cut = 0.0

    async def __aenter__(self):
        async with self._cond:
            await self._cond.wait_for(lambda: self.active < int(self.cap))
            self.active += 1

    async def __aexit__(self, *exc):
        async with self._cond:
            self.active -= 1
            self._cond.notify(max(1, int(self.cap) - self.active))

    def success(self):
        self.cap = min(self.ceiling, self.cap + 1 / self.cap)

    def rate_limited(self):
        if time.monotonic() - self._last_cut > 10:
            self.cap = max(self.floor, self.cap * 0.7)
            self._last_cut = time.monotonic()


def http_client() -> httpx.AsyncClient:
    """The SDK's default pool caps connections at 1000; lift it so concurrency is set by Throttle."""
    return openai.DefaultAsyncHttpxClient(limits=httpx.Limits(max_connections=None,
                                                              max_keepalive_connections=None))


class LLM:
    def __init__(self, model: str, throttle: Throttle, **sampling):
        """`sampling` is sent with every chat request (e.g. reasoning_effort=0.5); empty means the server defaults."""
        load_dotenv(ROOT / ".env")
        self.model, self.throttle, self.sampling = model, throttle, sampling
        self.context = context_tokens(model)
        self.max_output = None  # a cap on one call's completion (None: up to the window, as the free id's runs)
        self.client = openai.AsyncOpenAI(base_url=BASE_URL, api_key=os.environ["TINKER_API_KEY"],
                                         max_retries=0, timeout=3 * 3600, http_client=http_client())
        self.stats = Counter()

    async def chat(self, messages: list[dict], tools: list[dict] | None = None,
                   max_tokens: int | None = None, **sampling) -> tuple[dict, dict]:
        """One chat completion (by default up to the rest of the window). `sampling` goes into the request body as is
        (e.g. reasoning_effort, stop token ids). Returns (message, usage)."""
        sampling = {**self.sampling, **sampling}
        r, record = await self._request(lambda: self.client.chat.completions.create(
            model=self.model, messages=messages, max_completion_tokens=max_tokens or self.max_output or self.context,
            **({"tools": tools} if tools else {}), **({"extra_body": sampling} if sampling else {})))
        m = r.choices[0].message
        message = {"role": "assistant", "content": m.content or "",
                   "reasoning_content": getattr(m, "reasoning_content", None) or ""}
        if m.tool_calls:
            message["tool_calls"] = [tc.model_dump(include={"id", "type", "function"})
                                     for tc in m.tool_calls]
        return message, record

    async def complete(self, prompt: list[int]) -> tuple[list[int], dict]:
        """Raw continuation of token IDs up to the end of the window. Returns (new token IDs, usage)."""
        r, record = await self._request(lambda: self.client.completions.create(
            model=self.model, prompt=prompt, max_tokens=self.context - len(prompt),
            extra_body={"return_token_ids": True}))
        return r.choices[0].token_ids, record

    async def _request(self, send) -> tuple:
        """Send with retries and backoff; returns (response, usage record)."""
        for attempt in range(1, 100):
            start = time.monotonic()
            try:
                self.stats["requests"] += 1
                r = await send()
                break
            except openai.BadRequestError as e:
                self.stats["bad_request"] += 1
                raise PromptTooLong(str(e)) from e
            except openai.RateLimitError:
                self.stats["rate_limited"] += 1
                self.throttle.rate_limited()
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError,
                    openai.ConflictError, openai.UnprocessableEntityError) as e:
                self.stats[f"retry:{type(e).__name__}"] += 1
                if attempt >= 8:
                    raise
            await asyncio.sleep(min(60, 2 ** min(attempt, 6)) * (0.5 + random.random()))
        else:
            raise RuntimeError(f"no completion after {attempt} attempts")
        self.throttle.success()
        choice, usage = r.choices[0], r.usage
        details = usage.prompt_tokens_details
        record = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cached_tokens": (details.cached_tokens or 0) if details else 0,
            "finish_reason": choice.finish_reason,
            "latency_s": round(time.monotonic() - start, 2),
            "attempts": attempt,
        }
        self.stats["ok"] += 1
        self.stats["prompt_tokens"] += record["prompt_tokens"]
        self.stats["completion_tokens"] += record["completion_tokens"]
        return r, record
