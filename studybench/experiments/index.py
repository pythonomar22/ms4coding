"""Compress Inkling's own archived study notes into a fixed per-repository index.

python -m studybench.experiments.index openbot commerce
"""
import argparse
import asyncio
import hashlib
import json
import time

from ..config import CODEBASES, MODEL, ROOT
from ..llm import LLM, Throttle
from ..run import write_json
from ..train.render import TOKENIZER, text_of

LIMIT = 768
PROMPT = (
    "Use only your own study notes below. Write a compact index for yourself to use on future "
    "unseen questions about this repository. Each line should connect a topic or behavior to an "
    "exact entry point from the notes (path, symbol or search term) and, if space permits, the "
    "behavioral detail most helpful for using it correctly. Put broadly useful entries first. "
    "Preserve exact identifiers and omit uncertain ones. Write short self-contained lines, "
    "at most 768 tokens total. Return the index only."
)


def compact(text: str) -> str:
    lines = []
    for line in text.strip().splitlines():
        candidate = "\n".join([*lines, line]).strip()
        if len(TOKENIZER.encode_ordinary(candidate)) > LIMIT:
            break
        lines.append(line)
    note = "\n".join(lines).strip()
    if not note:
        raise ValueError("Compression produced no complete index entries")
    return note


async def make(name: str, llm: LLM) -> None:
    original = ROOT / "runs/direct-k5/cheatsheets" / (name + ".md")
    prior = json.loads(original.with_suffix(".json").read_text())
    source = original.read_text()
    if prior["answer"].strip() != source.strip() or prior["commit"] != CODEBASES[name].commit:
        raise ValueError("Original sheet differs from its recorded study")
    out = ROOT / "runs/study-index" / name
    out.mkdir(parents=True, exist_ok=True)
    note, record = out / "index.md", out / "study.json"
    source_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    if record.exists():
        saved = json.loads(record.read_text())
        if (saved["source_sha256"], saved["prompt"], saved["limit"]) != (source_hash, PROMPT, LIMIT):
            raise ValueError(f"Study recipe changed for {name}")
        content = saved["index"]
    else:
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": source}]
        log = out / "attempts.jsonl"
        attempts = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        for i, effort in enumerate(("high", "low")):
            if i == len(attempts):
                message, usage = await llm.chat(messages, temperature=0, seed=2921, reasoning_effort=effort)
                attempt = {"effort": effort, "time": time.time(), "source_sha256": source_hash, "usage": usage,
                           "tool_call": bool(message.get("tool_calls")), "text": text_of(message["content"])}
                with log.open("a") as f:
                    f.write(json.dumps(attempt) + "\n")
                attempts.append(attempt)
            attempt = attempts[i]
            if attempt["effort"] != effort or attempt["source_sha256"] != source_hash:
                raise ValueError("Archived compression attempt uses another protocol")
            usage, raw = attempt["usage"], attempt["text"]
            if usage["finish_reason"] == "stop" and not attempt["tool_call"] and raw.strip():
                content = compact(raw)
                break
        else:
            raise ValueError(f"Both compression attempts failed for {name}")
        write_json(record, {"model":llm.model, "temperature":0, "seed":2921, "limit":LIMIT, "prompt":PROMPT,
                            "codebase":name, "commit":prior["commit"], "source_sha256":source_hash,
                            "original_model":prior["model"], "original_tool_calls":prior["tool_calls"],
                            "original_input_tokens":prior["input_tokens"], "original_output_tokens":prior["output_tokens"],
                            "original_note_tokens":len(TOKENIZER.encode_ordinary(source)), "compression":usage,
                            "compression_attempts":[a["usage"] for a in attempts],
                            "raw_index":raw, "index":content, "index_tokens":len(TOKENIZER.encode_ordinary(content))})
    if note.exists() and note.read_text() != content:
        raise ValueError(f"Existing index disagrees with the study record for {name}")
    note.write_text(content)
    print(name, len(TOKENIZER.encode_ordinary(content)), note, flush=True)


async def main(names):
    llm = LLM(MODEL, Throttle(len(names)))
    try:
        await asyncio.gather(*(make(name, llm) for name in names))
    finally:
        await llm.client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("codebases", choices=sorted(CODEBASES), nargs="+")
    asyncio.run(main(p.parse_args().codebases))
