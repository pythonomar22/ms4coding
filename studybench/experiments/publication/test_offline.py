"""Small offline checks. No local trials, checkouts, models or API credentials needed."""
import unittest

import numpy as np

from ...expertise import expertise
from .allocation import orders, take
from .claims import visible
from .fallback import append_paths, metric, render
from .identifiers import identifiers
from .records import read
from .retrieval import blend, fold, hit, holdout, without_fold
from .tables import area, weights


class ReviewTests(unittest.TestCase):
    def test_area_reference(self):
        rng = np.random.default_rng(238)
        for n in (1, 2, 3, 4):
            costs = rng.choice([500., 1500., 3000., 5000., 10000., 50000.], (125, n))
            scores = rng.integers(0, 101, size=costs.shape)
            for anchor in (3000, 5000, 30000):
                expected = [expertise(list(zip(x, y)), anchor) for x, y in zip(costs, scores)]
                np.testing.assert_allclose(area(costs, scores, anchor), expected, atol=1e-11)

    def test_weights_preserve_repo_counts_and_pair_topics(self):
        ids = (("a", "one", "shared", "q1"), ("b", "one", "shared", "q2"),
               ("a", "one", "other", "q3"), ("a", "two", "group", "q4"))
        for topic in (False, True):
            w = weights(ids, topic)
            np.testing.assert_allclose(w[0], [.25]*4)
            np.testing.assert_allclose(w[:, :3].sum(axis=1), .75)
            np.testing.assert_allclose(w[:, 3], .25)
            if topic:
                np.testing.assert_equal(w[:, 0], w[:, 1])

    def test_actual_lines_only(self):
        def call(i, name, body):
            return [{"role": "assistant", "tool_calls": [{"id": i, "function": {"name": name}}]},
                    {"role": "tool", "tool_call_id": i, "content": body}]

        text = ("a.py (lines 1-6 of 30)\n    1  a\n    2  b\n\nb.py (lines 9-11 of 90)\n    9  c"
                "\n\nNext for this query (page 2): c.py (lines 2-16)")
        messages = call(1, "search_notebook", text) + call(2, "grep", "./a.py:5:hello\n")
        shown = visible(messages)
        state, _ = next(shown)
        self.assertEqual(state, {"a.py": {1, 2}, "b.py": {9}})
        evidence = {"path": "a.py", "start_line": 1, "end_line": 5}
        self.assertFalse(hit(evidence, state))
        self.assertTrue(hit(evidence, next(shown)[0]))

    def test_identifiers(self):
        self.assertEqual(identifiers("Hello foo3 my_id my_id ChatLog ABC_DEF in txt"), {"my_id", "ChatLog", "ABC_DEF"})

    def test_mask_by_file(self):
        paths = [f"p{i}.py" for i in range(20)]
        keys = [{"id": "q", "text": "test", "spans": [(p, 1, 5) for p in paths]}]
        qs = [{"id": "dev", "evidence": [{"path": p} for p in paths]}]
        folds = []
        for part in range(4):
            kept = {p for p, a, b in without_fold(keys, part)[0]["spans"]}
            self.assertEqual(kept, {p for p in paths if fold(p) != part})
            folds.append({"dev": {k: [int(p in kept) for p in paths] for k in (1, 2, 5)}})
        self.assertEqual(holdout(qs, folds)["dev"][5], [0]*len(paths))
        self.assertEqual(len(keys[0]["spans"]), 20)

    def test_mixture_and_quota(self):
        a = list(range(13))
        b = [0, 1, 4, 6, 9]
        out = blend(a, b)
        self.assertEqual(out[:4], [0, 1, 2, 4])
        self.assertEqual(sorted(out), a)
        group = {"a": 1, "b": 1, "c": 2, "d": 3}
        order = orders(group, group, 0)
        for seq in order.values():
            self.assertEqual(sorted(seq), sorted(group))
        self.assertEqual({group[k] for k in order["round_robin"][:3]}, {1, 2, 3})
        self.assertEqual(take(["a", "b", "c"], {"a": 7, "b": 6, "c": 2}, 10), ["a", "c"])

    def test_path_is_not_code(self):
        shown = [("a.py", 1, 15)]
        further = [("b.py", 6, 20)]
        tail = append_paths(shown, further, ["a.py", "b.py", "c.py", "c.py", "d.py"], 120)
        self.assertEqual(tail, further + [("c.py", 1, 0), ("d.py", 1, 0)])
        self.assertEqual(append_paths(shown, further, ["c.py"], len(render(further)) + 1), further)
        e = {"path": "c.py", "start_line": 1, "end_line": 3}
        self.assertEqual(metric({"evidence": [e]}, lambda s: True, shown + tail), [1, 0, 1])

    def test_exam_guard(self):
        with self.assertRaises(ValueError):
            read(exam=True, inspect_dev=lambda t, g: {})


if __name__ == "__main__":
    unittest.main()
