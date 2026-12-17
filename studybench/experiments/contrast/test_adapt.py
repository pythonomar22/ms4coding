"""Small offline tests of the paired third stage."""
import unittest
from unittest.mock import patch

from ...train import render, sft, study_set
from . import assignment, retention, selection
from .adapt import price
from .lessons import Lesson
from .material import group, views


class MaterialChecks(unittest.TestCase):
    def setUp(self):
        row = dict(id="file.py:3#1", path="a.py", line=2, program="def solve(d): return f(d['value'])",
                   values=[-1, 1, 6548, 6549], outputs=[False, True, True, True], practice=[[0, 1]])
        self.task = Lesson("commerce", row, 0, [])
        self.draft = dict(start=2, end=2, setup="Call f on this input and inspect the returned flag.",
                          rule="The sign sets the flag.", first="The input is negative.", second="It is positive.")

    @patch("studybench.experiments.contrast.lessons.source", return_value="def f(t):\n    return t>0")
    def test_recall(self, _):
        self.task.validate(self.draft)
        examples = list(views(self.task, self.draft))
        self.assertEqual(len(examples), 4)
        self.assertEqual([e.messages[-1]["reasoning_content"].count('"result"') for e in examples], [2, 1, 1, 2])
        for e in examples:
            self.assertNotIn("6548", str(e.messages))
            self.assertNotIn("return t>0", e.messages[1]["content"])
            self.assertIn("return t>0", e.messages[2]["reasoning_content"])
            ids, weights = render.sft(e.messages, e.tools, thinking_only=e.thinking_only)
            self.assertNotIn(render.ANSWER, ids[weights.index(1):])
            self.assertNotIn(render.END_MESSAGE, ids[weights.index(1):])
            self.assertGreater(sum(weights), 10)
        with self.assertRaises(ValueError):
            self.task.validate(dict(self.draft, start=1, end=1))
        with self.assertRaises(ValueError):
            self.task.validate(dict(self.draft, end=5))
        ds = [sft.datum(e, 900) for e in examples]
        cfg = sft.Config("commerce", "dummy", epochs=3, batch_tokens=60000)
        result = price(cfg, ds)
        self.assertEqual(result["steps"], 3)
        self.assertAlmostEqual(result["estimated_usd"], sum(d.model_input.length for d in ds) * 7 * .75e-6)

    def test_replay_group(self):
        example = study_set.Example("file.py:30#1:taught:20:1", "exam-taught", [], "", "")
        self.assertEqual(group(example), "act20")
        example.thinking_only = True
        self.assertEqual(group(example), "reason20")

    def test_assignment(self):
        row = dict(self.task.row, reserved=[[0, 1]])
        d = {(i, j): (prefix, target) for i, j, prefix, target in assignment.permutations("commerce", row, 0)}
        self.assertEqual(set(d), set(assignment.GRID))
        self.assertEqual(d[0, 0][0], d[0, 1][0])
        self.assertNotEqual(d[0, 0][0], d[1, 0][0])
        self.assertEqual(d[0, 0][1], d[1, 1][1])
        self.assertNotEqual(d[0, 0][1], d[0, 1][1])
        self.assertEqual(d[0, 1][1], d[1, 0][1])
        # A fixed bias toward the same output string cancels across the two orders.
        self.assertEqual(assignment.margin({(0, 0): -3, (0, 1): -7, (1, 0): -7, (1, 1): -3}), 0)
        self.assertEqual(assignment.margin({(0, 0): -2, (0, 1): -7, (1, 0): -4, (1, 1): -3}), 2)
        with self.assertRaises(ValueError):
            list(assignment.permutations("commerce", dict(row, reserved=[[1, 2]]), 0))

    def test_selection(self):
        d = {"direct": [3], "k5": [-3], "k20": [-3], "E3": [0]}
        self.assertTrue(selection.passes({"selected vs parent": d}))
        for k in d:
            bad = {**d, k: [d[k][0] - .01]}
            self.assertFalse(selection.passes({"selected vs parent": bad}))
        self.assertTrue(selection.passes({"selected vs parent": {**d, "direct": [1]}}, older=True))
        self.assertNotIn(("ordinary", "k20"), selection.design("old", True))

    def test_paired_retention(self):
        # More decisions for Commerce must not give it more weight.
        rows = [dict(repo=n, split="study", file=str(k), id=str(k), arm=a, pair=i, repeat=j,
                     both=int(a == "selected" and n == "commerce"), relation=1, format_error=0,
                     empty=0, capped=int(i == 1 and a == "ordinary"))
                for n, count in (("commerce", 3), ("openbot", 1)) for k in range(count)
                for a in retention.MODELS for i in range(2) for j in range(3)]
        d = retention.summary(rows, "study")
        self.assertAlmostEqual(d["both"]["selected vs parent"][0], 50.)
        self.assertAlmostEqual(d["capped"]["ordinary"][0], 50.)
        self.assertEqual(retention.ending({"answer": "  ", "finish_reason": "length"}),
                         {"empty": 1, "capped": 1})
        with self.assertRaises(ValueError):
            retention.summary(rows[:-1], "study")
