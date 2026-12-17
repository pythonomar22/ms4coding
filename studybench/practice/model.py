"""The writer: the studied model itself (Inkling 2 Mini, free tier) returning one JSON object per call, with repair
rounds. A reply is parsed, checked (`check(obj) -> problems`, which may run programs), and any problems go back as the
next user turn, up to REPAIRS times. Tinker has no structured output, so the reply is parsed leniently (whole reply,
raw control characters allowed, a fenced block, or the first embedded object holding the required keys) and the
schema subset our prompts use is enforced here. Every call is logged with its usage.
"""
import json
import re
import time

from ..config import MODEL, PAID_MODEL
from ..llm import LLM, PromptTooLong, Throttle
from .corpus import OUT

EFFORT = 0.99            # maximum reasoning effort
MAX_COMPLETION = None    # each reply may use the rest of the 64K window (long reasoning at max effort)
STOP = [200049, 200057]  # Inkling's tool-invocation tokens: no tools are offered, so a reply ends there
REPAIRS = 3
# A call the free tier's 64K window cuts off (reply hit the window, or the prompt alone exceeds it) is rerun once on
# the paid model: the same weights, with a 1M window (NOTES.md, "Free vs paid endpoint"). Only those calls: the user's
# choice is to spend only where the window makes a difference. Every paid call is recorded in PAID_LEDGER, shared by
# all processes and runs; past PAID_TOKENS (prompt + completion, ≈$25 at the exam rerun's cost: 84M tokens for $27)
# a cut-off call is kept as it is.
PAID_COMPLETION = 131_072
PAID_TOKENS = 35_000_000
PAID_LEDGER = OUT / "paid.jsonl"
_paid: dict = {}
# Appended to every first prompt. Without it, about 10% of replies at maximum effort were cut at a tool-invocation stop
# token with no JSON (the model wanted to run an exploratory program first); measured on 24 such prompts: 18/24 replies
# held JSON with the stop tokens alone, 22/24 without them (the 2 others wrote a tool call as text), 24/24 with this.
REPLY_NOW = ("\n\nYou cannot run anything or call any tool before you reply: reply now with the JSON object only. The "
             "program is run after your reply, and you will see the result.")
FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)\n?```", re.S)


def writer(concurrency: int = 64) -> LLM:
    return LLM(MODEL, Throttle(concurrency))


def call_log(path, stage: str):
    """A function appending one JSON line per model call to `path`, tagged with the stage."""
    def log(record: dict):
        with open(path, "a") as f:
            f.write(json.dumps({"stage": stage, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}) + "\n")
    return log


def unescape(text: str) -> str:
    """A multi-line text the model escaped twice (no line break at all, only `\\n` sequences: seen at maximum effort
    on markdown with code fences inside a JSON string) -> the text it meant."""
    if "\n" in text or "\\n" not in text:
        return text
    return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")


def conform(obj: dict, schema: dict) -> tuple[dict, list[str]]:
    """The object reduced to the schema's properties, with array items of a string array turned into JSON text;
    problems for a missing key or a wrong type."""
    props, problems = schema["properties"], []
    out = {k: v for k, v in obj.items() if k in props}
    for key in schema.get("required", []):
        if key not in out:
            problems.append(f"the reply is not valid JSON for this task: the key \"{key}\" is missing")
            continue
        want = props[key]["type"]
        if want == "array" and isinstance(out[key], list):
            if props[key].get("items", {}).get("type") == "string":
                out[key] = [x if isinstance(x, str) else json.dumps(x) for x in out[key]]
        elif want == "string" and not isinstance(out[key], str):
            problems.append(f"the reply is not valid JSON for this task: \"{key}\" must be a string")
        elif want == "string":
            out[key] = unescape(out[key])
        elif want == "array" and not isinstance(out[key], list):
            problems.append(f"the reply is not valid JSON for this task: \"{key}\" must be a list")
    return out, problems


def parse(content: str, schema: dict) -> tuple[dict | None, str, list[str]]:
    """(object or None, how it was found, problems)."""
    text = content.strip()
    strict, lenient = json.JSONDecoder(), json.JSONDecoder(strict=False)
    tries = [("strict", lambda: strict.decode(text)), ("lenient", lambda: lenient.decode(text))]
    tries += [("fenced", lambda b=m.group(1).strip(): lenient.decode(b)) for m in FENCE.finditer(content)]
    for how, fn in tries:
        try:
            obj = fn()
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out, problems = conform(obj, schema)
            return out, how, problems
    required = set(schema.get("required", []))
    for i in [m.start() for m in re.finditer(r"\{", content)][:400]:
        try:
            obj, _ = lenient.raw_decode(content, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and required <= set(obj):
            out, problems = conform(obj, schema)
            return out, "embedded", problems
    return None, "none", ["no response" if not text else "the reply is not valid JSON: no JSON object found in the reply"]


def paid_spent() -> int:
    if not PAID_LEDGER.exists():
        return 0
    return sum(r["prompt_tokens"] + r["completion_tokens"] for r in map(json.loads, PAID_LEDGER.read_text().splitlines()))


async def call(llm: LLM, messages: list[dict], log, item: str, rnd: int,
               effort: float = EFFORT) -> tuple[dict | None, dict | None]:
    """One writer call on the free tier, rerun on the paid model when the window cut it off (within the budget).
    -> (message, usage), or (None, None) when the prompt is too long and nothing may rerun it."""
    sampling = {"reasoning_effort": effort, "stop": STOP}
    try:
        msg, usage = await llm.chat(messages, max_tokens=MAX_COMPLETION, **sampling)
        if usage["finish_reason"] != "length":
            return msg, usage
        why = f"cut off at {usage['prompt_tokens'] + usage['completion_tokens']} tokens"
    except PromptTooLong as e:
        msg, usage, why = None, None, f"HTTP 400: {e}"[:300]
    if paid_spent() >= PAID_TOKENS:
        log({"item": item, "round": rnd, "paid": "budget spent", "free": why})
        return msg, usage
    paid = _paid.setdefault("llm", LLM(PAID_MODEL, Throttle(64)))
    t0 = time.time()
    msg, usage = await paid.chat(messages, max_tokens=PAID_COMPLETION, **sampling)
    with open(PAID_LEDGER, "a") as f:
        f.write(json.dumps({"item": item, "round": rnd, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "free": why,
                            "seconds": round(time.time() - t0, 1),
                            **{k: usage[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "finish_reason")}})
                + "\n")
    return msg, usage | {"paid": True}


async def ask(llm: LLM, prompt: str, schema: dict, check, log, item: str, rounds: int = REPAIRS, *,
              effort: float = EFFORT, reply_now: str = REPLY_NOW):
    """-> (last parsed object or None, problems of the last round). `check` is an async function of the object.
    `log(record)` receives one record per call. `reply_now` closes the first prompt (no tools, JSON only)."""
    messages, obj, problems = [{"role": "user", "content": prompt + reply_now}], None, ["no response"]
    for rnd in range(rounds + 1):
        t0 = time.time()
        msg, usage = await call(llm, messages, log, item, rnd, effort)
        if msg is None:
            log({"item": item, "round": rnd, "error": "HTTP 400: the prompt is too long for the window"})
            return obj, ["no response: HTTP 400 (the prompt is too long for the window)"]
        content = msg["content"]
        parsed, how, problems = parse(content, schema)
        if parsed is not None:
            obj = parsed
            if not problems:
                problems = await check(obj)
        log({"item": item, "round": rnd, "parse": how, "problems": problems[:3], "seconds": round(time.time() - t0, 1),
             **{k: usage[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "finish_reason")},
             **({"paid": True} if usage.get("paid") else {}), **({"head": content[:300]} if parsed is None else {})})
        if not problems:
            return obj, []
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": "Problems:\n" + "\n".join(f"- {p}" for p in problems)
                                                 + "\nFix them and reply again, with the JSON object only."}]
    return obj, problems
