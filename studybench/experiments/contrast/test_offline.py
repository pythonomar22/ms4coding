"""Test practice eligibility without generating or running model-written code."""
import unittest
from unittest.mock import patch

from . import exercise, verify
from .predict import ARMS, read_answer
from .selection import repetitive
from .source import partition
from .statistics import analyze


class ContrastTests(unittest.TestCase):
    def test_repetitive_answer(self):
        self.assertEqual(repetitive("x" * 3999), 0)
        self.assertEqual(repetitive("a repeated phrase " * 350), 1)
        self.assertEqual(repetitive(" ".join(str(i) for i in range(1500))), 0)

    def test_prediction_format(self):
        self.assertEqual(read_answer("Because ...\nJSON array: [true, false, 0, null]", True),
                         [[True, False], [0, None]])
        self.assertEqual(read_answer("[1,2]\n[3,4]", False), [3, 4])
        self.assertIsNone(read_answer("[1,2]\nNo result", False))
        self.assertIsNone(read_answer('[1, {"message":1}]', False))
        self.assertIsNone(read_answer("[true, false]", True))
        self.assertIsNone(read_answer("[1, 2, NaN, 4]", True))

    def test_practice_selection(self):
        predictions, trials = [], []
        for name in ("commerce", "openbot"):
            for i in range(50):
                test = dict(repo=name, file=f"src/{i % 10}", line=i, id=f"{name}{i}",
                            split="study" if i >= 20 else "diagnostic", mistake=1,
                            relation_error=0, format_error=0, selects_ordinary=0)
                predictions.append(test)
                if i < 20:
                    for arm in ARMS:
                        for j in range(2):
                            trials.append(dict(test, arm=arm, repeat=0, pair=j, changed=j,
                                               both=int(arm == "selected"), relation=1, prompt=150, output=25))
        result = analyze(predictions, trials, 1)
        self.assertTrue(result["train"])
        self.assertAlmostEqual(result["overall"]["selected"]["cost"], 50)
        for t in trials:
            if t["repo"] == "openbot":
                t["both"] = 0
        self.assertFalse(analyze(predictions, trials, 1)["train"])
        with self.assertRaises(ValueError):
            analyze(predictions, trials[:-1], 1)

    def test_disjoint_blocks(self):
        row = dict(values=list(range(12)), outputs=[False, True] * 6, affected=[1, 3], id="demo")
        design = exercise.split(row)
        self.assertEqual(exercise.split(row), design)
        seen = set()
        for side in ("practice", "reserved"):
            block = design[side]
            subset = set(block[0] + block[1])
            self.assertEqual(len(subset), 4)
            self.assertTrue(subset.intersection(row["affected"]))
            self.assertFalse(seen.intersection(subset))
            self.assertEqual({exercise.same(exercise.get(row, pair)) for pair in block}, {True, False})
            seen |= subset
        self.assertIsNone(exercise.split(dict(row, affected=[3])))
        self.assertIsNone(exercise.split(dict(row, outputs=row["values"])))

    def test_mistake_selection(self):
        row = dict(practice=((0, 1), (2, 3)), outputs=[True, True, True, False])
        self.assertIsNone(exercise.misconception(row, None))
        self.assertIsNone(exercise.misconception(row, [[True, True], [True, False]]))
        self.assertEqual(exercise.misconception(row, [[False, False], [False, False]]), 1)
        self.assertEqual(exercise.misconception(row, [[1, 1], [True, False]]), 0)

    def test_outcomes(self):
        self.assertTrue(all(verify.scalar(x) for x in (None, "value", -1, True, 0.5)))
        self.assertFalse(any(verify.scalar(x) for x in ([], {}, float("nan"), float("inf"), 2**60)))
        self.assertEqual(verify.distinct_effect([True, None, "OK"], [1, None, {"__raised__": "ValueError"}]), [0])

    def test_only_selected_condition_changes(self):
        src = "def test_value(x):\n    if x > 0:\n        return 1\n    return 0\n"
        with patch.object(verify, "source", return_value=src):
            options = list(verify.interventions("commerce", "example.py", 2))
            self.assertTrue(options)
            self.assertFalse(list(verify.interventions("commerce", "example.py", 3)))
            for _, _, text in options:
                self.assertEqual(text.splitlines()[2:], src.splitlines()[2:])

    def test_ts_condition(self):
        src = "export function testValue(x:number){\n  if (x > 0) return 1;\n  return 0;\n}\n"
        with patch.object(verify, "source", return_value=src):
            opts = list(verify.interventions("openbot", "example.ts", 2))
            self.assertTrue(opts)
            self.assertTrue(all("return 1;" in code and "return 0;" in code for _, _, code in opts))

    def test_split_by_file(self):
        self.assertEqual({partition(f"src/code_{i}.py") for i in range(40)}, {"diagnostic", "study"})
        self.assertEqual(partition("src/common.ts"), partition("src/common.ts"))
