import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from studybench.experiments import agreement, rule_transfer


class SharedBehaviorDrawTest(unittest.IsolatedAsyncioTestCase):
    async def test_completed_copies_survive_failure_in_an_unrelated_question(self):
        questions = {k: {"question": k, "expected": [1, 2]} for k in ("done", "failed")}
        sheets = {"base": None, "same": None}
        cfg = {"seed": 2, "samples": 1, "budgets": [0], "final_effort": 900}

        async def play(sampler, repo, question, *args, **kwargs):
            if question == "failed":
                raise RuntimeError("interrupted")
            return rule_transfer.episode.Episode([], answer="[1,2]")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rule_transfer.episode, "play", play),
        ):
            folder = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                await rule_transfer.run(
                    "commerce",
                    None,
                    folder=folder,
                    experiment=(questions, sheets, cfg),
                    shared_draws={},
                )
            rows = list(
                map(json.loads, (folder / "episodes.jsonl").read_text().splitlines())
            )
            self.assertEqual(
                [(r["task"], r["arm"]) for r in rows],
                [("done", "base"), ("done", "same")],
            )

    async def test_reuse_requires_same_context_and_draw_and_survives_resume(self):
        questions = {"q": {"question": "Which two values?", "expected": [1, 2]}}
        sheets = {
            "a": {"q": "old text"},
            "b": {"q": "new text"},
            "c": {"q": "new text"},
        }
        cfg = {"seed": 4, "samples": 2, "budgets": [0], "final_effort": 900}
        remote = SimpleNamespace(
            answer="[1,2]",
            failed=None,
            truncated=False,
            tool_calls=0,
            calls=[],
            input_tokens=0,
            output_tokens=0,
            cost=0,
        )
        prior = {
            "arm": "original",
            "task": "q",
            "budget": 0,
            "sample": 0,
            "seed": agreement.seed("rule-transfer-answer", 4, "commerce", "q", 0, 0),
            "answer": "[1,2]",
            "failed": None,
            "capped": False,
            "tool_calls": 0,
            "calls": [],
            "input": 0,
            "output": 0,
            "cost": 0,
            **rule_transfer.score("[1,2]", [1, 2]),
        }
        archived = {("q", 0, 0, "old text"): prior}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                rule_transfer.episode, "play", AsyncMock(return_value=remote)
            ) as sample,
        ):
            folder = Path(tmp)

            async def run():
                await rule_transfer.run(
                    "commerce",
                    None,
                    folder=folder,
                    experiment=(questions, sheets, cfg),
                    shared_draws=archived,
                )

            await run()
            rows = [
                json.loads(x)
                for x in (folder / "episodes.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 6)
            self.assertEqual(sample.await_count, 3)
            self.assertEqual(
                {(r["arm"], r["sample"], r["reused"]) for r in rows if "reused" in r},
                {
                    ("a", 0, "archive:original"),
                    ("c", 0, "within:b"),
                    ("c", 1, "within:b"),
                },
            )
            await run()
            self.assertEqual(sample.await_count, 3)
            archived[("q", 0, 0, "old text")] = {**prior, "seed": 100}
            with self.assertRaisesRegex(ValueError, "different assignment"):
                await run()
