import unittest

from studybench.experiments import paired_api_inputs as inp
from studybench.experiments import paired_api_source as src


class PairedApiTest(unittest.TestCase):
    def test_argument_proposals_consist_of_one_json_difference(self):
        rec = {"params": ["name", "count"], "required": 1}
        v = {
            "pairs": [
                {"a": ["pine", 1], "b": ["oak", 1]},
                {"a": ["pine", 1], "b": ["oak", 2]},
                {"a": [], "b": ["x"]},
                {"a": ["x"], "b": ["../config"]},
            ]
        }
        self.assertEqual(inp.valid(v, rec), [[["pine", 1], ["oak", 1]]])

    def test_nontrivial_pair_needs_different_returns_and_independent_inputs(self):
        pairs = [[[1], [2]], [[3], [4]], [[4], [5]]]
        values = {1: 1, 2: 2, 3: "three", 4: "four", 5: "five"}
        result = inp.enroll(
            pairs, {inp.canon([i]): {"ok": True, "value": v} for i, v in values.items()}
        )
        self.assertEqual(result, [{"a": [3], "b": [4], "outputs": ["three", "four"]}])

    def test_native_arguments_keep_field_order(self):
        left = [{"size": 2, "color": 5}]
        right = [{"color": 5, "size": 2}]
        self.assertEqual(inp.canon(left), inp.canon(right))
        self.assertNotEqual(inp.wire(left), inp.wire(right))

    def test_python_return_type_is_not_a_branch(self):
        self.assertFalse(
            list(
                src.py_functions(
                    "def format_text(x: str) -> str:\n    y = x\n    return y"
                )
            )
        )
        self.assertEqual(
            next(
                src.py_functions(
                    "def format_text(x: str) -> str:\n    if x:\n        return x"
                )
            )[0],
            "format_text",
        )
