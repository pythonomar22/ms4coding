import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from studybench.train import episode
from studybench.experiments import agreement, agreement_stats, read_fork


class AgreementTests(unittest.TestCase):
    def test_parallel_teacher_and_reference_replays_preserve_turn_alignment(self):
        async def run():
            arrived = []
            ready = asyncio.Event()

            async def score(prompt, *, prompt_logprobs_last_n):
                ident = prompt.to_ints()[0]
                arrived.append(ident)
                if len(arrived) == 4:
                    ready.set()
                await asyncio.wait_for(ready.wait(), 2)
                return [-float(ident)] * prompt_logprobs_last_n

            ep = episode.Episode(
                [],
                [
                    episode.Call([1], [10], [-1.0], False, True),
                    episode.Call([2], [episode.render.ANSWER, 11], [-2.0, -2.0], False, False),
                ],
            )
            task = SimpleNamespace(context="", codebase="commerce", question="example")
            with patch.object(episode, "teacher_prompts", return_value=[[3], [4]]):
                return await agreement.score_teacher(
                    SimpleNamespace(compute_logprobs=score), task, ep, True, asyncio.Semaphore(4)
                )

        r = asyncio.run(run())
        self.assertEqual(r["scores"]["search"], {"n": 1, "d": -2.0})
        self.assertEqual(r["scores"]["answer"], {"n": 2, "d": -4.0})
        self.assertEqual(r["replay_abs_max"], 0.0)

    def test_teacher_minus_reference_and_length_control(self):
        self.assertEqual(agreement.segment([-1.0, -2.0], [-0.5, -1.0]), {"d": 1.5, "n": 2})
        rows = [
            {"passed": p, "scores": {"answer": {"d": d, "n": n}}}
            for p, d, n in [(0, -4, 40), (0, -2, 20), (1, -1, 10)]
        ]
        self.assertEqual(agreement_stats.concordance(rows, "answer", "sum", "raw"), (1.0, 0.0, 2))
        self.assertEqual(agreement_stats.concordance(rows, "answer", "mean", "raw"), (0.5, 0.0, 2))
        self.assertIsNone(agreement_stats.concordance(rows, "answer", "sum", "raw", matched=True))
        self.assertEqual(agreement_stats.describe([(("repo", True), (1.0, 0.0, 2))])["advantage"], 0)
        self.assertIsNone(agreement_stats.correlation(rows[:2], "answer", "raw"))

    def test_two_reads_only_from_visible_separated_hits(self):
        hits = "5 matching lines\nother.py:60:x\na.py:63:x\na.py:70:y\na.py:120:z\nb.py:3:x"
        self.assertEqual(
            read_fork.candidates(hits, {"a.py", "b.py"}),
            [
                {"path": "a.py", "start_line": 44, "end_line": 83},
                {"path": "a.py", "start_line": 101, "end_line": 140},
                {"path": "b.py", "start_line": 1, "end_line": 40},
            ],
        )

    def test_fork_inherits_budget_and_cost_and_preserves_original_prefix(self):
        name, question, budget = "commerce", "find the catalog", 2
        tc = {
            "type": "function",
            "id": "c1",
            "function": {"name": "glob", "arguments": '{"pattern":"**/catalog/*.py"}'},
        }
        messages = episode.opening(name, question, budget) + [
            {"role": "assistant", "content": "", "tool_calls": [tc]},
            {"role": "tool", "content": "2 files\na.py\nb.py", "tool_call_id": "c1"},
        ]
        original = episode.Episode(messages, [episode.Call([1] * 6, [9], [-1.0], False, True)], 1)
        prefix, reads = read_fork.branch_point(original, {"a.py", "b.py"})
        svc = AsyncMock()
        svc.sample.return_value = SimpleNamespace(sequences=[SimpleNamespace(tokens=[7], logprobs=[-1.0])])
        with (
            patch.object(episode, "repo", return_value=SimpleNamespace(call=AsyncMock(return_value="catalog"))),
            patch.object(episode.render, "conversation", return_value=([1] * 12, None)) as render,
            patch.object(episode.render, "reply", return_value={"role": "assistant", "content": "done"}),
        ):
            result = asyncio.run(
                episode.play(svc, name, question, budget, 40000, 65536, prefix=prefix, first_read=reads[0], seed=31)
            )
        self.assertEqual(len(prefix.messages), 4)
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.cost, 5)
        self.assertEqual(result.messages[-2]["role"], "user")
        self.assertIsNone(render.call_args.args[1])
        self.assertEqual(svc.sample.call_args.kwargs["sampling_params"].seed, 32)

    def test_winning_on_first_seed_can_lose_on_the_second(self):
        rows = [
            {"task": "a", "multi": False, "calibrated": False, "passed": p, "seed_index": s, "arm": arm, "cost": 3}
            for s, arm, p in [(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 1, 1)]
        ]
        self.assertEqual(read_fork.summarize(rows)["raw"]["delta"], -1)
        self.assertEqual(read_fork.summarize(rows)["strict"]["tasks"], 0)
