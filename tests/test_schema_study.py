import unittest

from studybench.experiments import schema_study as study


class SchemaStudyTest(unittest.TestCase):
    def test_nested_edits_leave_original_and_other_fields_intact(self):
        base = [{"items": [5], "count": 2}]
        paths = [
            [0, "items", 0],
            [False, "count"],
            [0, "absent"],
            [0, "items", -1],
            [0, "items"],
        ]
        pairs = study.alternatives(
            {
                "base": base,
                "changes": [{"path": path, "a": 7, "b": 9} for path in paths],
            },
            {"required": 1, "params": ["record"]},
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(
            pairs[0]["args"],
            [[{"items": [7], "count": 2}], [{"items": [9], "count": 2}]],
        )
        self.assertEqual(base[0]["items"], [5])

    def test_only_changed_noncopy_output_leaves_qualify(self):
        pair = {"edits": [7, 9], "path": [0], "args": [[7], [9]]}
        values = [
            {"copied": 7, "same": 5, "nested": [14]},
            {"copied": 9, "same": 5, "nested": [18]},
        ]
        result = study.contrast("example", "double", pair, values)
        self.assertEqual(result["output_path"], ["nested", 0])
        self.assertEqual(result["outputs"], [14, 18])
        self.assertIsNone(study.contrast("example", "identity", pair, [7, 9]))
