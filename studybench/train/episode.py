"""A practice task played as an exam question with tools (the exam's k-budget condition), sampled through Tinker.

Everything the exam does, the episode does: the exam's system prompt (agent.answer_prompt), its grep, glob and
read_file tools over the same checkout and hidden paths, its tool-call budget, its final-answer prompt once the budget
is spent (sent without the tools, as agent.react does), and its elision of the oldest tool outputs past half the
window. Each model call is rendered from the conversation as the server renders it (render.conversation), so what is
sampled and trained is what is examined. Cost is the exam's: input/6 + output tokens over all calls.
"""
import copy
import json
import time
from dataclasses import dataclass, field

from tinker import APIError, types

from ..agent import ANSWER_NOW, _estimated_tokens, _view, answer_prompt
from ..config import CODEBASE_DIR, CODEBASES
from ..tools import SCHEMAS, Repo
from . import render


@dataclass
class Call:
    """One model call: its prompt as rendered, the sampled completion and its log-probabilities."""
    prompt: list[int]
    tokens: list[int]
    logprobs: list[float]
    truncated: bool
    tools: bool                      # the tool declarations were in the prompt
    elided: int = 0                  # oldest tool outputs replaced by a stub in this prompt


@dataclass
class Episode:
    messages: list[dict]
    calls: list[Call] = field(default_factory=list)
    tool_calls: int = 0
    answer: str = ""
    seconds: float = 0.0
    failed: str = ""                 # why the episode could not finish (prompt beyond the window)

    @property
    def input_tokens(self) -> int:
        return sum(len(c.prompt) for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(len(c.tokens) for c in self.calls)

    @property
    def cost(self) -> float:
        return self.input_tokens / 6 + self.output_tokens

    @property
    def truncated(self) -> bool:
        return any(c.truncated for c in self.calls)


_repos: dict[str, Repo] = {}


def repo(name: str) -> Repo:
    if name not in _repos:
        _repos[name] = Repo(CODEBASE_DIR / name, CODEBASES[name].hidden)
    return _repos[name]


def opening(name: str, question: str, budget: int, system_extra: str = "", cheatsheet: str | None = None,
            notebook: bool = False) -> list[dict]:
    """The exam's first two messages for a question (no cheatsheet); `system_extra` is appended to the system prompt
    (the teacher's privileged context). `notebook`: the exam's prompt when search_notebook is offered."""
    return [{"role": "system", "content": answer_prompt(CODEBASES[name], budget, cheatsheet, notebook) + system_extra},
            {"role": "user", "content": question}]


def asked(name: str, question: str, notebook=None, without: tuple[str, ...] = ()) -> Repo:
    """The repository as one question sees it: with a notebook, search_notebook is offered and its default query
    is the question (`without`: the notebook's keys left out: a practice question must not find itself)."""
    if notebook is None:
        return repo(name)
    view = copy.copy(repo(name))
    view.notebook = notebook
    return view.asking(question, without)


async def play(sampler, name: str, question: str, budget: int, max_tokens: int, window: int,
               temperature: float = 1.0, system_extra: str = "", *, cheatsheet: str | None = None,
               first_read: dict | None = None, seed: int | None = None, render_order: str = "server",
               prefix: Episode | None = None, first_query: dict | None = None,
               final_effort: int = render.EFFORT, record_api_errors: bool = False,
               first_turn: dict | None = None, effort: int = render.EFFORT, notebook=None,
               without: tuple[str, ...] = ()) -> Episode:
    """One episode: agent.react with `budget` tool calls, through Tinker sampling (`system_extra`: see opening).
    `first_turn`: an assistant message (thinking and tool calls), or several in order, played as the opening
    turns before the model takes over; their calls are executed and count against the budget. `effort`: the reasoning effort of tool-enabled turns
    (`final_effort`: of tool-free ones). `notebook`, `without`: see `asked`."""
    t0, ep = time.time(), Episode(opening(name, question, budget, system_extra, cheatsheet, notebook is not None))
    tools = asked(name, question, notebook, without)
    used, elided = 0, 0
    if prefix is not None:
        if (prefix.messages[:2] != ep.messages or prefix.messages[-1]["role"] != "tool"
                or not prefix.calls or prefix.tool_calls != sum(m["role"] == "tool" for m in prefix.messages)
                or prefix.tool_calls > budget):
            raise ValueError("A fork must follow executed tools from the same opening and budget")
        ep.messages = list(prefix.messages)
        ep.calls = list(prefix.calls)
        used, elided = prefix.tool_calls, prefix.calls[-1].elided
    if first_query is not None:
        if prefix is not None or first_read is not None or budget < 1 or first_query["name"] not in ("grep", "glob"):
            raise ValueError("A supplied opening query needs an unused search budget")
        function = {"name": first_query["name"], "arguments": json.dumps(first_query["arguments"], sort_keys=True)}
        tc = {"id": "opening_query", "type": "function", "function": function}
        observation = await tools.call(function["name"], function["arguments"])
        ep.messages.extend([{"role": "assistant", "content": "", "tool_calls": [tc]},
                            {"role": "tool", "tool_call_id": tc["id"], "content": observation}])
        used = 1
    if first_turn is not None:
        turns = first_turn if isinstance(first_turn, list) else [first_turn]  # (several: each sees the last one's results)
        if prefix is not None or first_query is not None or first_read is not None \
                or sum(len(m["tool_calls"]) for m in turns) > budget:
            raise ValueError("A scripted first turn needs the whole budget and no other opening")
        for scripted in turns:
            ep.messages.append(scripted)
            for tc in scripted["tool_calls"]:
                ep.messages.append({"role": "tool", "tool_call_id": tc["id"],
                                    "content": await tools.call(tc["function"]["name"], tc["function"]["arguments"])})
            used += len(scripted["tool_calls"])
    if first_read is not None:
        if used >= budget:
            raise ValueError("A supplied read requires a remaining tool call")
        args = json.dumps(first_read)
        tc = {"id": "supplied_read", "type": "function", "function": {"name": "read_file", "arguments": args}}
        obs = await tools.call("read_file", args)
        if obs.startswith("Error:"):
            raise ValueError(obs)
        ep.messages.extend([{"role": "assistant", "content": "", "tool_calls": [tc]},
                            {"role": "tool", "tool_call_id": tc["id"], "content": obs}])
        used += 1

    async def call(offered: list | None) -> dict | None:
        nonlocal elided
        outputs = sum(m["role"] == "tool" for m in ep.messages)
        while elided < outputs and _estimated_tokens(_view(ep.messages, elided)) > window // 2:
            elided += 1
        while True:
            ids, parser = render.conversation(_view(ep.messages, elided), offered, render_order=render_order,
                                              effort=final_effort if offered is None else effort)
            min_room = 1000 if render_order == "legacy" else 1
            enough = len(ids) < window - 1000 if render_order == "legacy" else len(ids) < window
            if enough or elided >= outputs:
                break
            elided += 1
        room = min(max_tokens, window - len(ids))
        if room < min_room:
            ep.failed = f"prompt of {len(ids)} tokens leaves no room in the {window}-token window"
            return None
        try:
            res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1,
                                       sampling_params=types.SamplingParams(max_tokens=room, temperature=temperature,
                                                                            stop=render.STOP,
                                                                            seed=None if seed is None else seed + len(ep.calls)))
        except APIError as exc:
            if not record_api_errors:
                raise
            # Completed turns have known usage even when the next sampling request fails.
            ep.failed = type(exc).__name__
            return None
        seq = res.sequences[0]
        c = Call(ids, list(seq.tokens), [float(x) for x in seq.logprobs], getattr(seq, "stop_reason", "stop") != "stop",
                 offered is not None, elided)
        ep.calls.append(c)
        message = render.reply(parser, c.tokens, turn=len(ep.calls))
        ep.messages.append(message)
        return message

    while used < budget:
        message = await call(tools.schemas)
        if message is None:
            break
        if not message.get("tool_calls"):
            ep.answer = message["content"]
            break
        for tc in message["tool_calls"]:
            if used < budget:
                output = await tools.call(tc["function"]["name"], tc["function"]["arguments"])
                used += 1
            else:
                output = "Not executed: the tool-call budget is exhausted."
            ep.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
    else:
        if budget:
            ep.messages.append({"role": "user", "content": ANSWER_NOW.format(budget=budget)})
        message = await call(None)
        if message is not None:
            ep.answer = message["content"]
    ep.tool_calls, ep.seconds = used, time.time() - t0
    return ep


def teacher_prompts(ep: Episode, name: str, question: str, budget: int, system_extra: str,
                    window: int | None = None, kept_chars: list[int] | None = None,
                    *, render_order: str = "server") -> list[list[int]]:
    """For each of the episode's calls, the teacher's prompt: the same conversation up to that call, as the student
    saw it (same elision), with the privileged context added to the system prompt."""
    out = []
    for i, c in enumerate(ep.calls):
        # the conversation before call i: every message before the i-th assistant reply
        k = [j for j, m in enumerate(ep.messages) if m["role"] == "assistant"][i]
        def with_extra(extra):
            before = opening(name, question, budget, extra) + ep.messages[2:k]
            return render.conversation(_view(before, c.elided), SCHEMAS if c.tools else None,
                                       render_order=render_order)[0]

        ids, kept = with_extra(system_extra), len(system_extra)
        if window is not None and len(ids) + len(c.tokens) > window:
            # Preserve all student-visible evidence and the entire completion. Only privileged
            # material can shrink. The actual sampled prompt is always a fitting fallback.
            ids, kept = c.prompt, 0
            lo, hi = 1, len(system_extra) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = with_extra(system_extra[:mid])
                if len(candidate) + len(c.tokens) <= window:
                    ids, kept, lo = candidate, mid, mid + 1
                else:
                    hi = mid - 1
        out.append(ids)
        if kept_chars is not None:
            kept_chars.append(kept)
    return out
