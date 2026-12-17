"""agent.react with an opener: its turn is the first, the main model goes on and answers; every call is counted."""
import asyncio

from studybench import agent


class Fake:
    def __init__(self, replies):
        self.replies, self.context, self.seen = list(replies), 1_000_000, []

    async def chat(self, messages, tools=None, max_tokens=None, **_):
        self.seen.append((len(messages), tools is not None))
        return dict(self.replies.pop(0)), {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0}


class Repo:
    schemas = agent.SCHEMAS

    async def call(self, name, arguments):
        return f"{name} ran"


def call(i):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                                                               "function": {"name": "read_file", "arguments": "{}"}}]}


def run(opener, llm, budget=3):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    return asyncio.run(agent.react(llm, Repo(), messages, budget, "answer now", opener=opener))


def test_the_opener_makes_the_first_turn_and_the_main_model_the_rest():
    opener, llm = Fake([call(1)]), Fake([call(2), {"role": "assistant", "content": "the answer"}])
    out = run(opener, llm)
    assert out["answer"] == "the answer" and out["tool_calls"] == 2 and out["model_calls"] == 3
    assert len(opener.seen) == 1 and len(llm.seen) == 2
    assert [m["role"] for m in out["messages"]] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]


def test_an_opening_turn_without_a_call_is_dropped():
    opener, llm = Fake([{"role": "assistant", "content": "my own answer"}]), Fake([{"role": "assistant", "content": "the answer"}])
    out = run(opener, llm)
    assert out["answer"] == "the answer" and out["model_calls"] == 2
    assert all(m.get("content") != "my own answer" for m in out["messages"])


def test_a_quiet_opener_leaves_its_calls_and_not_its_thinking():
    opening = {**call(1), "reasoning_content": "The code that decides this: a.py"}
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    out = asyncio.run(agent.react(Fake([{"role": "assistant", "content": "the answer"}]), Repo(), messages, 3, "answer now",
                                  opener=Fake([opening]), quiet=True))
    first = out["messages"][2]
    assert first["tool_calls"] and first["reasoning_content"] == "" and out["answer"] == "the answer"
