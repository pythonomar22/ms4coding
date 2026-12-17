import unittest

from studybench.experiments.equal_exposure import observed_lines


class ObservedSourceTest(unittest.TestCase):
    def test_clipped_output_and_repeated_prefixes(self):
        def tool(content):
            return {"role": "tool", "content": content}

        transcript = [
            {"role": "assistant", "content": "other.py (lines 1-1 of 1)\n1  secret"},
            tool("2 matching lines\nx.py:2:    result =\nx.py:5:    return result"),
            tool(
                "x.py (lines 1-4 of 6)\n1  def f():\n2      result = 2\n3      unfin\n... [truncated 27 characters; narrow the request]"
            ),
        ]
        self.assertEqual(
            dict(observed_lines(transcript)),
            {"x.py": {1: "def f():", 2: "    result = 2", 5: "    return result"}},
        )

    def test_disagreement_between_observed_copies_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent observed source"):
            observed_lines(
                [
                    {
                        "role": "tool",
                        "content": "2 matching lines\na:1:return 0\na:1:return 1",
                    }
                ]
            )
