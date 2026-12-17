import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from studybench.train import episode
from studybench.experiments import opening_query


def message(name, **args):
    return {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}


class OpeningQueryTests(unittest.TestCase):
    def test_pairs_follow_draw_order_and_drop_equivalent_defaults(self):
        plain = opening_query.query(message("grep", pattern="price"))
        default = opening_query.query(message("grep", path=".", ignore_case=False, pattern="price"))
        listing = opening_query.query(message("glob", pattern="./*.py"))
        self.assertEqual(plain, default)
        rows = [{"draw": i, "query": q} for i, q in enumerate([default, plain, None, listing])]
        self.assertEqual([r["draw"] for r in opening_query.pair(rows[::-1])], [0, 3])
        self.assertEqual(opening_query.pair(rows[:3]), [])
        self.assertIsNone(opening_query.query(message("grep", pattern="price", ignore_case="false")))
        self.assertIsNone(opening_query.query(message("read_file", path="price.py")))

    def test_opening_consumes_a_call_and_preserves_failed_lookup_as_observation(self):
        sampling = AsyncMock()
        sampling.sample.return_value = SimpleNamespace(
            sequences=[SimpleNamespace(tokens=[12], logprobs=[-0.1])]
        )
        tools = SimpleNamespace(call=AsyncMock(return_value="Error: missing directory"))
        with (
            patch.object(episode, "repo", return_value=tools),
            patch.object(episode.render, "conversation", return_value=([1, 2, 3], None)) as render,
            patch.object(episode.render, "reply", return_value={"role": "assistant", "content": "answer"}),
        ):
            ep = asyncio.run(
                episode.play(
                    sampling,
                    "commerce",
                    "Find prices",
                    1,
                    32,
                    4096,
                    seed=75,
                    first_query={"name": "grep", "arguments": {"pattern": "price", "path": "old"}},
                )
            )
        self.assertEqual(ep.tool_calls, 1)
        self.assertEqual(ep.messages[3]["content"], "Error: missing directory")
        self.assertEqual(ep.messages[4]["role"], "user")
        self.assertIsNone(render.call_args.args[1])
        self.assertEqual(sampling.sample.call_args.kwargs["sampling_params"].seed, 75)
        self.assertEqual(ep.cost, 1.5)

    def test_batch_pair_requires_distinct_queries_from_different_draws(self):
        a, b = (opening_query.query(message("grep", pattern=x)) for x in ["price", "inventory"])
        pair = opening_query.batch_pair
        self.assertEqual(
            pair([{"draw": 0, "actions": [a, b]}, {"draw": 1, "actions": [None]}], "repo", "task"), []
        )
        proposals = [{"draw": 0, "actions": [a, b]}, {"draw": 1, "actions": [a]}]
        selected = pair(proposals, "repo", "task")
        self.assertEqual({x["draw"] for x in selected}, {0, 1})
        self.assertEqual(selected, pair(proposals[::-1], "repo", "task"))
        self.assertNotEqual(selected[0]["query"], selected[1]["query"])

    def test_discovery_and_confirmation_are_independent_and_ties_are_neutral(self):
        from studybench.experiments.opening_stats import choice_record

        values = [(1, 0), (0, 1), (0, 1), (0, 1)]
        grid = {
            (s, a): {
                "calibrated": True,
                "audit": {"status": "tracked", "flags": []},
                "multi": False,
                "passed": v,
                "cost": 20 if a else 2,
            }
            for s, pair in enumerate(values)
            for a, v in enumerate(pair)
        }
        tie = choice_record("a", grid, "strict")
        self.assertEqual((tie["delta"], tie["selected_cost"], tie["alternative_cost"]), (0, 11, 11))
        grid[1, 0]["passed"] = 1
        row = choice_record("a", grid, "strict")
        self.assertEqual((row["choice"], row["delta"], row["cost_delta"]), (1, -1, -18))

    def test_equal_totals_across_fractional_case_scores_count_as_ties(self):
        from studybench.experiments.opening_stats import choice_record

        values = [(0.2, 0.1), (0.4, 0.5), (0.2, 0.1), (0.4, 0.5)]
        grid = {
            (s, a): {"multi": False, "passed": v, "cost": 1}
            for s, pair in enumerate(values)
            for a, v in enumerate(pair)
        }
        self.assertEqual(choice_record("a", grid, "raw")["choice"], 0)
        grid[0, 0]["passed"] = 0.8
        self.assertEqual(choice_record("a", grid, "raw")["delta"], 0)

    def test_replication_disjointness_covers_secondary_nested_and_boundary_lines(self):
        from studybench.experiments.opening_cohort import overlaps

        def definition(key, path, start, end):
            return {"id": key, "path": path, "start": start, "end": end}

        prior = [definition("prior", "catalog.py", 15, 20)]
        clean = definition("first", "catalog.py", 1, 14)
        self.assertFalse(overlaps([clean, definition("other", "cart.py", 15, 20)], prior))
        self.assertTrue(overlaps([clean, definition("inside", "catalog.py", 16, 17)], prior))
        self.assertTrue(overlaps([definition("large", "catalog.py", 20, 45)], prior))
        self.assertTrue(overlaps([definition("prior", "cart.py", 100, 110)], prior))
