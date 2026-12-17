"""Finish answers the 64K free tier cut off, by continuing them token for token on the paid
endpoint (same weights, up to 1M tokens per call).

usage: uv run --group resume python -m studybench.resume runs/NAME [--conditions nostudy]
           [--budgets direct,k5]

A trial qualifies when the free model answered it and its final call ended with
finish_reason "length". The final call's prompt is re-rendered with Inkling's renderer and must
reproduce the recorded prompt token count exactly (calls that carried tool specs, which are not
rendered here, therefore never qualify). The cut-off output is re-encoded from its text; it must
decode back to exactly that text and come within MAX_RETOKENIZATION tokens of the recorded
count. The count can differ because the model sometimes emits a non-canonical tokenization of
a string, which re-encoding normalises; the text it continues from is identical. Each trial
records the difference. The model then continues from the cut point, so the finished answer is
what an unlimited window would have produced.

Accounting: the continuation's prefill is not added to the trial's input tokens (in an uncut
run those tokens are generated, not re-read); its new tokens are added to the output tokens.
The continuation's own usage is kept under calls[-1]["continuation"]. Grades of a continued
trial graded the cut-off answer, so they are deleted; rerun grade.py afterwards.
"""
import argparse
import asyncio
import json
from pathlib import Path

from tml_renderers import chat

from .agent import _view
from .config import MODEL, PAID_MODEL
from .llm import LLM, Throttle
from .run import write_json
from .train.render import TOKENIZER, conversation

SPECIAL = {name: TOKENIZER.encode_special(name)
           for name in ("message_model", "content_thinking", "content_text", "end_message")}
MAX_RETOKENIZATION = 16  # tokens, out of ~65K


def render_prompt(messages: list[dict]) -> tuple[list[int], object]:
    """Token IDs of a tool-free chat prompt as the server renders it, plus the output parser.
    The server inserts the effort message after the leading system messages."""
    return conversation(messages, render_order="server")


def encode_output(message: dict) -> list[int]:
    """Token IDs of a (cut-off) assistant output: thinking, then the answer if one was started."""
    ids = [SPECIAL["message_model"], SPECIAL["content_thinking"]]
    ids += TOKENIZER.encode_ordinary(message["reasoning_content"])
    if message["content"]:
        ids += [SPECIAL["end_message"], SPECIAL["message_model"], SPECIAL["content_text"]]
        ids += TOKENIZER.encode_ordinary(message["content"])
    return ids


def round_trips(message: dict) -> bool:
    return all(TOKENIZER.decode(TOKENIZER.encode_ordinary(message[k])) == message[k]
               for k in ("reasoning_content", "content"))


async def finish(paid: LLM, path: Path) -> str:
    trial = json.loads(path.read_text())
    call, final = trial["calls"][-1], trial["messages"][-1]
    prompt, parser = render_prompt(_view(trial["messages"][:-1], call["elided_tool_outputs"]))
    cut = encode_output(final)
    delta = len(cut) - call["completion_tokens"]
    if len(prompt) != call["prompt_tokens"]:
        return f"skipped {path}: rendered {len(prompt)} prompt tokens, recorded {call['prompt_tokens']}"
    if abs(delta) > MAX_RETOKENIZATION or not round_trips(final):
        return f"skipped {path}: output re-encodes to {delta:+d} tokens or does not round-trip"
    new, record = await paid.complete(prompt + cut)
    parsed = parser.parse_tokens(cut + new).messages
    thinking = "".join(m.content.text for m in parsed if isinstance(m.content, chat.Thinking))
    answer = "".join(m.content.text for m in parsed if isinstance(m.content, chat.Text))
    if not thinking.startswith(final["reasoning_content"][:2000]):
        return f"skipped {path}: parsed thinking does not extend the recorded thinking"
    final.update(content=answer, reasoning_content=thinking)
    trial["calls"][-1] = {**call, "completion_tokens": call["completion_tokens"] + record["completion_tokens"],
                          "finish_reason": record["finish_reason"],
                          "continuation": {"model": paid.model, "cut_at_completion_tokens": call["completion_tokens"],
                                           "retokenization_delta": delta, **record}}
    trial["output_tokens"] += record["completion_tokens"]
    trial["answer"] = answer
    write_json(path, trial)
    run_dir = path.parents[4]  # runs/NAME/trials/<codebase>/<condition>/<budget>/<file>
    for stale in run_dir.glob(f"grades/*/{path.relative_to(run_dir / 'trials')}"):
        stale.unlink()
    return (f"continued {path}: retokenization {delta:+d}, +{record['completion_tokens']} tokens "
            f"({record['finish_reason']}), answer {len(answer)} chars")


def continuation_model(model: str) -> str | None:
    """Route a free base or sampling adapter to the larger window with the same weights."""
    if model == MODEL:
        return PAID_MODEL
    base, sep, checkpoint = model.partition(";")
    if not sep:
        checkpoint = model
    elif base != MODEL:
        return None
    if checkpoint.startswith("tinker://") and "/sampler_weights/" in checkpoint:
        return f"{PAID_MODEL};{checkpoint}"
    return None


def qualifies(path: Path, conditions: list[str], budgets: list[str]) -> bool:
    trial = json.loads(path.read_text())
    call = trial["calls"][-1]
    return (trial["condition"] in conditions and trial["budget"] in budgets and continuation_model(trial["model"]) is not None
            and call["finish_reason"] == "length" and "continuation" not in call)


async def main(run_dir: Path, conditions: list[str], budgets: list[str]):
    paths = [p for p in sorted((run_dir / "trials").rglob("*.json")) if qualifies(p, conditions, budgets)]
    print(f"{len(paths)} cut-off trials to continue with their original weights")
    throttle, clients = Throttle(4096), {}
    jobs = []
    for path in paths:
        target = continuation_model(json.loads(path.read_text())["model"])
        if target not in clients:
            clients[target] = LLM(target, throttle)
        jobs.append(finish(clients[target], path))
    for line in await asyncio.gather(*jobs):
        print(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--conditions", type=lambda s: s.split(","), default=["nostudy", "cheatsheet"])
    p.add_argument("--budgets", type=lambda s: s.split(","), default=["direct", "k5"])
    a = p.parse_args()
    asyncio.run(main(a.run_dir, a.conditions, a.budgets))
