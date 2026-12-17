import json
import unittest

from studybench.experiments import study_read_ranges as reader


class ReadRangeTest(unittest.TestCase):
    def test_study_window_requires_an_anchor_in_the_same_file_and_valid_boundaries(
        self,
    ):
        fn = {
            "name": "read_file",
            "arguments": json.dumps(
                {"path": "./feature.py", "start_line": 20, "end_line": 150}
            ),
        }
        evidence = [
            {"role": "tool", "content": "1 matching lines\nfeature.py:58: total"}
        ]
        index = {"feature.py": [14, 47, 91]}
        narrowed, mode = reader.proposed("studied", fn, evidence, index)
        self.assertEqual(mode, "map")
        self.assertEqual(
            json.loads(narrowed["arguments"]),
            {"path": "./feature.py", "start_line": 45, "end_line": 90},
        )
        generic, mode = reader.proposed("studied", fn, evidence, {})
        self.assertEqual(mode, "generic")
        self.assertEqual(json.loads(generic["arguments"])["start_line"], 46)
        self.assertEqual(reader.proposed("studied", fn, [], index), (fn, "ordinary"))
        self.assertEqual(
            reader.anchors(
                [
                    {
                        "role": "tool",
                        "content": "2 matching lines\nfeature.py:30: one\nfeature.py:110: another",
                    }
                ],
                "feature.py",
                20,
                150,
            ),
            None,
        )
