"""ReAct agent over one codebase with a tool-call budget. Answers questions and writes cheatsheets."""
import json

from .config import Codebase
from .llm import LLM, PromptTooLong
from .tools import SCHEMAS, Repo

ELIDED = "[older tool output removed to fit the context window]"
NOTEBOOK = " and search the notebook you wrote while studying it with the search_notebook tool"  # (notebook.py)


def answer_prompt(cb: Codebase, budget: int, cheatsheet: str | None, notebook: bool = False) -> str:
    access = (f"You can explore the repository with the grep, glob and read_file tools{NOTEBOOK if notebook else ''}, "
              f"using at most "
              f"{budget} tool calls in total. When you are ready, reply with your final answer and "
              f"no tool call." if budget else
              "You cannot access the repository for this question; answer from what you know.")
    notes = (f"\n\nYou studied this repository earlier and wrote these notes for yourself:\n\n"
             f"<notes>\n{cheatsheet}\n</notes>" if cheatsheet else "")
    return (f"You are an expert software engineer answering a question about {cb.title}, whose "
            f"codebase is checked out at the repository root. {access}{notes}\n\n"
            f"Answer the question completely and precisely. When it asks for code, give complete, "
            f"runnable code that uses this codebase's real APIs.")


def study_prompt(cb: Codebase, calls: int) -> str:
    return (f"You are about to become an expert on {cb.title}, whose codebase is checked out at the "
            f"repository root. Later you will answer hard, unseen questions from developers using "
            f"it: how it behaves, how to use and extend it, and its edge cases, usually by writing "
            f"code against its real APIs. You will have the repository and these same tools then, "
            f"but little time.\n\nStudy the repository now with the grep, glob and read_file tools. "
            f"You will make exactly {calls} tool calls; then you will write a cheatsheet that will "
            f"be given to you at the start of every future question.\n\nOlder tool outputs are "
            f"removed from your context as you go, so after each result write brief notes in your "
            f"reply about anything worth keeping.")


ANSWER_NOW = "You have used all {budget} tool calls. Write your final answer now, without calling tools."
ANSWER_FROM_HERE = "Write your final answer now, without calling tools."  # to an answerer, with budget left
KEEP_STUDYING = "Keep studying: you have {left} tool calls left before you write the cheatsheet."
WRITE_CHEATSHEET = ("Your study time is over. Write your cheatsheet now: the knowledge, file locations "
                    "and non-obvious behaviors that will make you fast and accurate on future questions "
                    "about {title}. Keep it under 2,000 words and reply with the cheatsheet only.")


def _estimated_tokens(messages: list[dict]) -> int:
    chars = sum(len(m.get("content") or "") + len(m.get("reasoning_content") or "") +
                sum(len(tc["function"]["arguments"]) for tc in m.get("tool_calls", []))
                for m in messages)
    return chars // 3


def _view(messages: list[dict], elided: int) -> list[dict]:
    """The prompt actually sent: the first `elided` tool outputs replaced by a stub."""
    view, seen = [], 0
    for m in messages:
        if m["role"] == "tool":
            seen += 1
            if seen <= elided:
                m = {**m, "content": ELIDED}
        view.append(m)
    return view


async def _call(llm: LLM, messages: list[dict], tools: list | None, calls: list[dict],
                elided: int) -> tuple[dict, int]:
    """One model turn. Elides the oldest tool outputs (never fewer than before) while the
    prompt exceeds half the window or is rejected as too long. The transcript stays complete."""
    outputs, budget = sum(m["role"] == "tool" for m in messages), llm.context // 2
    while elided < outputs and _estimated_tokens(_view(messages, elided)) > budget:
        elided += 1
    while True:
        try:
            message, record = await llm.chat(_view(messages, elided), tools)
            break
        except PromptTooLong:
            if elided >= outputs:
                raise
            elided += 1
    record["elided_tool_outputs"] = elided
    messages.append(message)
    calls.append(record)
    return message, elided


def scripted(name: str, pages: int = 1, practice: bool = False) -> dict:
    """An opening turn that no model writes: the tool called with no query, for its first `pages` results, and no
    thinking (run.py --notebook-first). `practice`: one more call, for the practice exam's points."""
    asked = ["{}"] + [json.dumps({"page": n + 1}) for n in range(1, pages)] + (['{"practice": true}'] if practice else [])
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"scripted_{n}", "type": "function", "function": {"name": name, "arguments": a}} for n, a in enumerate(asked)]}


async def react(llm: LLM, repo: Repo, messages: list[dict], budget: int, final_prompt: str,
                nudge: str | None = None, answerer: LLM | None = None, opener: LLM | None = None,
                quiet: bool = False, first: dict | None = None) -> dict:
    """Run up to `budget` tool calls, then return the tool-free final reply.

    Without `nudge`, a reply with no tool call ends the episode early and is the answer.
    With it, early stops are answered with the nudge (forced, no early exit). Once the
    budget is spent, `final_prompt` is sent and the next reply is the result.

    With an `answerer`, `llm` only searches: when it stops calling tools (its own answer is
    dropped) or the budget is spent, the answerer writes the final answer from the same
    conversation. Every call of both models is counted.

    With an `opener`, that model makes the first turn (its tool calls are run and count against the budget) and
    `llm` goes on from there: the rest of the search and the answer. An opening turn that calls no tool is
    dropped, and `llm` starts from the question. Every call of both models is counted. `quiet`: the opener's
    thinking is taken out of the conversation, so `llm` goes on from the calls and their results alone.

    `first`: a scripted opening turn (an assistant message of tool calls no model wrote); its calls are run and
    count against the budget, and `llm` goes on from their results.
    """
    calls, used, nudges, elided = [], 0, 0, 0
    if first is not None and budget:
        first = {**first, "tool_calls": first["tool_calls"][:budget]}  # (no call is left without its result)
        messages.append(first)
        for tc in first["tool_calls"]:
            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": await repo.call(tc["function"]["name"], tc["function"]["arguments"])})
            used += 1
    while used < budget:
        opening = opener is not None and not calls
        message, elided = await _call(opener if opening else llm, messages, repo.schemas, calls, elided)
        if opening and not message.get("tool_calls"):
            messages.pop()
            continue
        if opening and quiet:
            message["reasoning_content"] = ""
        if not message.get("tool_calls"):
            if answerer is not None:
                messages.pop()
                final_prompt = ANSWER_FROM_HERE
                break
            if nudge is None:
                return _result(message, messages, calls, used, nudges)
            nudges += 1
            if nudges > budget:
                break
            messages.append({"role": "user", "content": nudge.format(left=budget - used)})
            continue
        for tc in message["tool_calls"]:
            if used < budget:
                output = await repo.call(tc["function"]["name"], tc["function"]["arguments"])
                used += 1
            else:
                output = "Not executed: the tool-call budget is exhausted."
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
    if budget:
        messages.append({"role": "user", "content": final_prompt})
    message, elided = await _call(answerer if answerer is not None and budget else llm, messages, None, calls, elided)
    return _result(message, messages, calls, used, nudges)


def _result(message: dict, messages: list[dict], calls: list[dict], used: int, nudges: int) -> dict:
    return {
        "answer": message["content"],
        "tool_calls": used,
        "nudges": nudges,
        "model_calls": len(calls),
        "input_tokens": sum(c["prompt_tokens"] for c in calls),
        "output_tokens": sum(c["completion_tokens"] for c in calls),
        "cached_tokens": sum(c["cached_tokens"] for c in calls),
        "calls": calls,
        "messages": messages,
    }


async def answer(llm: LLM, repo: Repo, cb: Codebase, question: str, budget: int,
                 cheatsheet: str | None, answerer: LLM | None = None, opener: LLM | None = None,
                 quiet: bool = False, first: dict | None = None) -> dict:
    messages = [{"role": "system", "content": answer_prompt(cb, budget, cheatsheet, repo.notebook is not None
                                                            and getattr(repo, "offered", True))},
                {"role": "user", "content": question}]
    return await react(llm, repo.asking(question), messages, budget, ANSWER_NOW.format(budget=budget),
                       answerer=answerer, opener=opener, quiet=quiet, first=first)


async def study(llm: LLM, repo: Repo, cb: Codebase, calls: int) -> dict:
    messages = [{"role": "system", "content": study_prompt(cb, calls)},
                {"role": "user", "content": "Begin studying."}]
    return await react(llm, repo, messages, calls, WRITE_CHEATSHEET.format(title=cb.title),
                       nudge=KEEP_STUDYING)
