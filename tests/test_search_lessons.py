import unittest
from types import SimpleNamespace
from unittest.mock import patch

from studybench.experiments import search_lessons


class SearchLessonTest(unittest.TestCase):
    def test_only_executed_actions_enter_study(self):
        calls = [
            {"id": str(i), "function": {"name": "glob", "arguments": "{}"}}
            for i in range(3)
        ]
        ep = SimpleNamespace(
            tool_calls=2,
            messages=[
                {"role": "assistant", "tool_calls": calls},
                {"role": "tool", "tool_call_id": "0", "content": "2 files\na.ts\nb.ts"},
                {"role": "tool", "tool_call_id": "1", "content": "No files match."},
                {
                    "role": "tool",
                    "tool_call_id": "2",
                    "content": "Not executed: the tool-call budget is exhausted.",
                },
            ],
        )
        got = search_lessons.steps(ep)
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0]["visible_paths"], ["a.ts", "b.ts"])

    def test_publication_limits_whole_reviewed_lessons(self):
        # Count characters as tokens here to make the test boundary explicit.
        tok = SimpleNamespace(encode_ordinary=lambda v: list(v))
        with patch.object(search_lessons.render, "TOKENIZER", tok):
            first, second = "a" * 100, "b" * 80
            self.assertEqual(search_lessons.publish([first, second]), first)
            self.assertEqual(
                search_lessons.publish([first, second[:-1]]), first + "\n" + second[:-1]
            )
            obj = {
                "lessons": [
                    {"text": t, "episodes": ["a", "b"]} for t in (first, second)
                ]
            }
            self.assertEqual(
                len(search_lessons.valid_lessons(obj, {"a": 1, "b": 1})), 2
            )
