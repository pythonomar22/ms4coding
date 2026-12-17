import json
import unittest

from studybench.train import search_probe


def read(path, start=None, end=None) -> dict:
    args = {"path": path} | ({"start_line": start} if start else {}) | ({"end_line": end} if end else {})
    return {"id": "c", "type": "function", "function": {"name": "read_file", "arguments": json.dumps(args)}}


class SearchProbeTest(unittest.TestCase):
    def test_the_windows_a_move_asks_for(self):
        move = {"tool_calls": [read("./a.py", 10, 60), read("b.py"), read("c.py", 5, 900),
                               {"id": "g", "type": "function", "function": {"name": "grep", "arguments": "{}"}},
                               {"id": "x", "type": "function", "function": {"name": "read_file", "arguments": "not json"}}]}
        limit = search_probe.MAX_READ_LINES
        self.assertEqual(search_probe.requested(move), [("a.py", 10, 60), ("b.py", 1, limit), ("c.py", 5, 4 + limit)])
        self.assertEqual(search_probe.requested({"content": "an answer"}), [])

    def test_a_span_is_shown_when_half_its_lines_are_read(self):
        evidence = [("a.py", 50, 59), ("a.py", 100, 109), ("b.py", 1, 10)]
        self.assertEqual(search_probe.shown(evidence, [("a.py", 1, 54), ("c.py", 1, 200)]), (1, 1))   # lines 50-54: half
        self.assertEqual(search_probe.shown(evidence, [("a.py", 1, 53)]), (1, 0))
        self.assertEqual(search_probe.shown(evidence, [("a.py", 40, 104), ("a.py", 105, 120), ("b.py", 1, 200)]), (2, 3))

    def test_evidence_is_read_in_either_spelling(self):
        self.assertEqual(search_probe.span({"path": "a.py", "start_line": 3, "end_line": 9}), ("a.py", 3, 9))
        self.assertEqual(search_probe.span({"path": "a.py", "start": 3, "end": 9}), ("a.py", 3, 9))


class SearchRewardTest(unittest.TestCase):
    def test_a_move_is_rewarded_for_the_evidence_it_showed_less_the_price_of_its_cost(self):
        from studybench.train import search_rl
        evidence = [("a.py", 10, 19), ("b.py", 1, 9)]
        r, shown = search_rl.reward(evidence, [("a.py", 1, 150), ("c.py", 1, 150)], 690, 1.0)
        self.assertEqual(shown, 0.5)
        self.assertAlmostEqual(r, 0.5 - 0.2)
        self.assertEqual(search_rl.reward(evidence, [], 100, 1.0), (-1.0, 0.0))            # showing no code is the worst move
        self.assertGreater(search_rl.reward(evidence, [("c.py", 1, 150)] * 5, 1800, 1.0)[0], -1.0)

    def test_the_evidence_to_show_is_merged_and_holds_code(self):
        from unittest import mock

        from studybench.train import search_rl
        source = ["from x import (", "    Name,", ")", "", "def f(a):", "    return a + 1", "", "def g(b):", "    return f(b)"]
        q = {"evidence": [{"path": "a.py", "start": 5, "end": 6}, {"path": "a.py", "start": 6, "end": 9},
                          {"path": "a.py", "start": 1, "end": 3}]}
        with mock.patch.object(search_rl.units, "lines_of", return_value=source):
            self.assertEqual(search_rl.targets("commerce", q), [("a.py", 5, 9)])           # overlap merged, imports left out
            only = {"evidence": [{"path": "a.py", "start": 1, "end": 3}]}
            self.assertEqual(search_rl.targets("commerce", only), [("a.py", 1, 3)])        # nothing else: kept

    def test_an_advantage_is_the_reward_less_the_mean_of_the_questions_other_samples(self):
        from studybench.train import search_rl
        self.assertEqual(search_rl.advantages([1.0, 0.0, 0.5]), [0.75, -0.75, 0.0])
        self.assertEqual(search_rl.advantages([0.4]), [0.0])


class ReadCreditTest(unittest.TestCase):
    def move(self):
        from studybench.tools import SCHEMAS
        from studybench.train import render, study_exam
        calls = [{"path": "pkg/a.py", "start_line": 1, "end_line": 150}, {"path": "pkg/b.py", "start_line": 40, "end_line": 189}]
        turn = study_exam.turn("The code that decides this: ", ["`f` in pkg/a.py (lines 10-19)", "`g` in pkg/b.py (lines 100-120)",
                                                                 "`h` in pkg/c.py (lines 5-9)"], calls)
        ids, weights = render.sft([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, turn], SCHEMAS, render.EFFORT)
        return [t for t, w in zip(ids, weights) if w]

    def test_a_thinking_line_is_cut_into_the_places_it_names(self):
        from studybench.train import render, search_rl
        tokens = self.move()
        cut = search_rl.parts(tokens)
        self.assertEqual(len(cut), 3)                                        # the thinking and two calls
        named = search_rl.places(tokens[cut[0][0]:cut[0][1]])
        self.assertEqual([p[:3] for p in named], [("pkg/a.py", 10, 19), ("pkg/b.py", 100, 120), ("pkg/c.py", 5, 9)])
        text = render.TOKENIZER.decode([t for t in tokens[named[1][3]:named[1][4]] if t < render.SPECIAL_FROM])
        self.assertIn("pkg/b.py (lines 100-120)", text)
        self.assertNotIn("pkg/a.py", text)

    def test_each_named_place_is_credited_with_what_its_own_read_showed(self):
        from studybench.train import search_rl
        tokens = self.move()
        evidence = [("pkg/a.py", 10, 19), ("pkg/z.py", 1, 9)]
        calls = [{"asked": ("pkg/a.py", 1, 150), "window": ("pkg/a.py", 1, 150), "chars": 7000},
                 {"asked": ("pkg/b.py", 40, 189), "window": ("pkg/b.py", 40, 189), "chars": 7000}]
        each = search_rl.credits(evidence, calls, tokens, 1.0)
        cut = search_rl.parts(tokens)
        a, b, c = search_rl.places(tokens[cut[0][0]:cut[0][1]])
        self.assertGreater(each[a[3]], 0)                                    # showed half the evidence for a tenth
        self.assertLess(each[b[3]], 0)                                       # a read that showed nothing
        self.assertLess(each[c[3]], 0)                                       # named and not read: its tokens
        self.assertGreater(each[c[3]] * (c[4] - c[3]), each[b[3]] * (b[4] - b[3]))   # which cost less than a wasted read
        self.assertEqual(set(each[cut[1][0]:]), {0.0})                       # the calls copy the line: no credit of their own
        self.assertIsNone(search_rl.credits(evidence, calls[:1], tokens, 1.0))   # not a line and its calls
