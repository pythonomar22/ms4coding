import unittest

from studybench import agent

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0, "finish_reason": "stop"}


def call(i: int) -> dict:
    return {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}


class Scripted:
    """A model that replies with a fixed list of messages and records what it was sent."""

    def __init__(self, replies: list[dict]):
        self.replies, self.context, self.sent = list(replies), 65_536, []

    async def chat(self, messages, tools=None):
        self.sent.append({"tools": tools is not None, "last": messages[-1]})
        return dict(self.replies.pop(0)), dict(USAGE)


class Repo:
    schemas = agent.SCHEMAS

    def __init__(self):
        self.calls = 0

    async def call(self, name, arguments):
        self.calls += 1
        return "output"


def opening() -> list[dict]:
    return [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]


class AgentLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_calls_beyond_the_budget_are_not_executed_and_the_final_call_has_no_tools(self):
        model = Scripted([{"role": "assistant", "content": "", "tool_calls": [call(i) for i in range(7)]},
                          {"role": "assistant", "content": "answer"}])
        repo = Repo()
        result = await agent.react(model, repo, opening(), 5, agent.ANSWER_NOW.format(budget=5))
        self.assertEqual((repo.calls, result["tool_calls"], result["answer"]), (5, 5, "answer"))
        self.assertEqual(sum(m["content"].startswith("Not executed") for m in result["messages"] if m["role"] == "tool"), 2)
        self.assertEqual(model.sent[-1], {"tools": False, "last": {"role": "user", "content": agent.ANSWER_NOW.format(budget=5)}})

    async def test_a_reply_without_a_tool_call_is_the_answer(self):
        model = Scripted([{"role": "assistant", "content": "", "tool_calls": [call(1)]},
                          {"role": "assistant", "content": "early answer"}])
        result = await agent.react(model, Repo(), opening(), 5, "final")
        self.assertEqual((result["answer"], result["tool_calls"], result["model_calls"]), ("early answer", 1, 2))

    async def test_an_answerer_writes_the_final_answer_from_what_the_searcher_read(self):
        searcher = Scripted([{"role": "assistant", "content": "", "tool_calls": [call(1), call(2)]},
                             {"role": "assistant", "content": "the searcher's own answer"}])
        answerer = Scripted([{"role": "assistant", "content": "the answerer's answer"}])
        result = await agent.react(searcher, Repo(), opening(), 5, "unused", answerer=answerer)
        self.assertEqual(result["answer"], "the answerer's answer")
        self.assertEqual([m["role"] for m in result["messages"]],
                         ["system", "user", "assistant", "tool", "tool", "user", "assistant"])
        self.assertEqual(answerer.sent, [{"tools": False, "last": {"role": "user", "content": agent.ANSWER_FROM_HERE}}])
        self.assertEqual((result["model_calls"], result["input_tokens"], result["output_tokens"]), (3, 30, 15))

    async def test_without_tools_the_main_model_answers_even_when_an_answerer_is_given(self):
        model, answerer = Scripted([{"role": "assistant", "content": "direct"}]), Scripted([])
        result = await agent.react(model, Repo(), opening(), 0, "unused", answerer=answerer)
        self.assertEqual((result["answer"], answerer.sent), ("direct", []))


    async def test_a_scripted_first_turn_is_run_and_counts_against_the_budget(self):
        model = Scripted([{"role": "assistant", "content": "", "tool_calls": [call(i) for i in range(3)]},
                          {"role": "assistant", "content": "answer"}])
        repo = Repo()
        result = await agent.react(model, repo, opening(), 2, "final", first=agent.scripted("search_notebook"))
        self.assertEqual((repo.calls, result["tool_calls"], result["answer"]), (2, 2, "answer"))
        self.assertEqual(result["messages"][2]["tool_calls"][0]["function"]["name"], "search_notebook")
        self.assertEqual(result["model_calls"], 2)

    async def test_scripted_calls_past_the_budget_are_not_made(self):
        model = Scripted([{"role": "assistant", "content": "answer"}])
        repo = Repo()
        result = await agent.react(model, repo, opening(), 1, "final", first=agent.scripted("search_notebook", 3))
        self.assertEqual((repo.calls, result["tool_calls"]), (1, 1))
        self.assertEqual(len(result["messages"][2]["tool_calls"]), 1)  # no call is left without its result


class ThrottleTest(unittest.TestCase):
    def test_the_cap_recovers_after_a_rate_limit_but_never_passes_where_it_started(self):
        from studybench.llm import Throttle
        t = Throttle(10)
        for _ in range(500):
            t.success()
        self.assertEqual(t.cap, 10)
        t.rate_limited()
        self.assertEqual(t.cap, 7)
        for _ in range(500):
            t.success()
        self.assertEqual(t.cap, 10)


class ReportTest(unittest.TestCase):
    def test_the_standard_error_counts_a_questions_rollouts_as_one_observation(self):
        from studybench.report import clustered_sem
        rows = [{"question_id": q, "score": s} for q, scores in (("a", [100, 100, 100]), ("b", [0, 0, 0])) for s in scores]
        self.assertAlmostEqual(clustered_sem(rows), 50.0)  # two questions, means 100 and 0; six trials would give 22
        self.assertEqual(clustered_sem(rows[:3]), 0.0)
