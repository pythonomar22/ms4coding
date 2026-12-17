import json
import unittest
from unittest import mock

import pytest

from studybench.train import render, study_exam, study_notes, study_set

UNIT = {"id": "pkg/ledger.py:1-80", "path": "pkg/ledger.py", "lines": [1, 80]}
CODE = "class Ledger:\n    def stage_change(self, item):\n        return item\n"


def fact(**changes) -> dict:
    return {"symbol": "Ledger.stage_change", "start_line": 2, "end_line": 3, "fact": "It returns the item.",
            "situation": "I stage a change and I see it come back. Is that expected?",
            "question": "What does Ledger.stage_change return?"} | changes


class NotesTest(unittest.TestCase):
    def test_a_fact_is_kept_when_its_symbol_and_lines_are_in_the_unit(self):
        self.assertEqual(study_notes.kept(UNIT, CODE, fact())["symbol"], "Ledger.stage_change")

    def test_a_fact_is_dropped_when_it_points_outside_the_unit_or_names_code_in_the_users_question(self):
        self.assertIsNone(study_notes.kept(UNIT, CODE, fact(end_line=81)))
        self.assertIsNone(study_notes.kept(UNIT, CODE, fact(symbol="Ledger.unstage")))
        self.assertIsNone(study_notes.kept(UNIT, CODE, fact(situation="I call stage_change and it returns. Why?")))
        self.assertIsNone(study_notes.kept(UNIT, CODE, fact(fact="")))


class PracticeExamTest(unittest.TestCase):
    def question(self, **changes) -> dict:
        text = "I run a queue of staged changes for my shop. " * 12 + "Please write a small offline program."
        return {"question": text, "points": ["a", "b", "c"],
                "evidence": [{"path": "pkg/ledger.py", "start_line": 10, "end_line": 30}]} | changes

    def test_a_question_is_kept_only_with_evidence_inside_the_code_shown(self):
        group = [UNIT]
        self.assertEqual(study_exam.kept("commerce", group, self.question())["evidence"],
                         [{"path": "pkg/ledger.py", "start": 10, "end": 30}])
        outside = self.question(evidence=[{"path": "pkg/other.py", "start_line": 1, "end_line": 5}])
        self.assertIsNone(study_exam.kept("commerce", group, outside))
        self.assertIsNone(study_exam.kept("commerce", group, self.question(points=["a"])))
        self.assertIsNone(study_exam.kept("commerce", group, self.question(question="too short")))

    def test_reads_are_wide_windows_merged_within_a_file(self):
        with mock.patch.object(study_exam.units, "lines_of", return_value=[""] * 1000):
            reads = study_exam.reads("commerce", [{"path": "a.py", "start": 300, "end": 310},
                                                  {"path": "a.py", "start": 340, "end": 350},
                                                  {"path": "a.py", "start": 900, "end": 905},
                                                  {"path": "b.py", "start": 5, "end": 9}])
        self.assertEqual([r["path"] for r in reads], ["a.py", "a.py", "b.py"])
        first, far, start = reads
        self.assertLessEqual(first["start_line"], 280)
        self.assertGreaterEqual(first["end_line"], 370)
        self.assertLess(first["end_line"] - first["start_line"], 200)
        self.assertTrue(far["start_line"] <= 880 and far["end_line"] >= 925)
        self.assertEqual((start["start_line"], start["end_line"]), (1, study_exam.WIDE))

    def test_a_move_with_too_many_windows_keeps_those_showing_the_most_evidence_and_names_only_what_it_reads(self):
        spans = [{"path": f"{c}.py", "start": 10, "end": 20} for c in "abcdef"] + [{"path": "f.py", "start": 30, "end": 40}]
        with mock.patch.object(study_exam.units, "lines_of", return_value=[""] * 400), \
                mock.patch.object(study_exam.graph, "load", return_value={"nodes": {}}):
            move = study_exam.first_turn("commerce", spans)
        read = [json.loads(c["function"]["arguments"])["path"] for c in move["tool_calls"]]
        self.assertEqual(len(read), study_exam.MOVE)
        self.assertIn("f.py", read)  # two spans in one window: kept ahead of a window with one
        dropped = ({f"{c}.py" for c in "abcdef"} - set(read)).pop()
        self.assertNotIn(dropped, move["reasoning_content"])

    def test_a_wide_question_needs_evidence_in_three_files(self):
        group = [{"id": f"pkg/{c}.py:1-80", "path": f"pkg/{c}.py", "lines": [1, 80]} for c in "abcd"]
        spans = [{"path": f"pkg/{c}.py", "start_line": 5, "end_line": 9} for c in "abc"]
        self.assertIsNone(study_exam.kept("commerce", group, self.question(evidence=spans[:2]), wide=True))
        self.assertEqual(len(study_exam.kept("commerce", group, self.question(evidence=spans), wide=True)["evidence"]), 3)
        self.assertEqual(study_exam.gid(group), "pkg/a.py:1-80")
        self.assertEqual(study_exam.gid(group, 5), "pkg/a.py:1-80~5")
        self.assertTrue(study_exam.wide({"group": study_exam.gid(group, 5)}))
        self.assertFalse(study_exam.wide({"group": study_exam.gid(group)}))

    def test_a_top_up_may_not_repeat_an_earlier_questions_evidence_and_is_pointed_at_uncited_lines(self):
        earlier = [{"evidence": [{"path": "pkg/ledger.py", "start": 10, "end": 29}]},
                   {"evidence": [{"path": "pkg/ledger.py", "start": 50, "end": 59}]}]
        again = {"evidence": [{"path": "pkg/ledger.py", "start": 14, "end": 31}]}      # 16 lines shared of 22 cited
        fresh = {"evidence": [{"path": "pkg/ledger.py", "start": 26, "end": 45}, {"path": "pkg/b.py", "start": 1, "end": 9}]}
        inside = {"evidence": [{"path": "pkg/ledger.py", "start": 10, "end": 14}]}     # all its lines, a quarter of the other's
        self.assertTrue(study_exam.repeats(again, earlier))
        self.assertFalse(study_exam.repeats(fresh, earlier))
        self.assertFalse(study_exam.repeats(inside, earlier))
        self.assertEqual(study_exam.uncited(UNIT, earlier), [(1, 9), (30, 49), (60, 80)])
        self.assertEqual(study_exam.uncited(UNIT, earlier, least=10, most=1), [(60, 80)])

    def test_the_names_a_top_up_may_not_say_are_the_compound_names_in_its_code(self):
        code = ["class ChangeLedger:", "    def _stage_change(self, item, limit=MAX_ITEMS):", "        return self.items"]
        with mock.patch.object(study_exam.units, "lines_of", return_value=code):
            names = study_exam.defined("commerce", [{"path": "pkg/ledger.py", "lines": [1, 3]}])
        self.assertEqual(names, {"ChangeLedger", "stage_change", "MAX_ITEMS"})
        group = [UNIT, {"id": "pkg/b.py:1-9", "path": "pkg/b.py", "lines": [1, 9]}]
        q = self.question(evidence=[{"path": "pkg/ledger.py", "start_line": 10, "end_line": 30}])
        self.assertIsNone(study_exam.kept("commerce", group, q, least=2))            # a top-up rests on two files
        q = self.question(question=self.question()["question"] + " It calls stage_change twice.")
        self.assertIsNone(study_exam.kept("commerce", [UNIT], q, names=frozenset(names)))

    def test_talk_of_a_correction_is_recognised_in_prose_but_not_in_code(self):
        for text in ("You were right - that attribute does not exist.", "**Corrected program** below.",
                     "The fix: import the app as a package.", "My earlier answer used the wrong import."):
            self.assertTrue(study_exam.CORRECTION.search(study_exam.prose(text)), text)
        answer = "A staged change keeps a fixed price.\n\n```python\n# the fix\nprint('corrected program')\n```\nIt prints 3."
        self.assertFalse(study_exam.CORRECTION.search(study_exam.prose(answer)))


class FairCopyTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_fair_copy_is_a_reply_whose_program_passes_and_that_does_not_mention_the_correction(self):
        replies = [{"role": "assistant", "reasoning_content": "t", "content": "Corrected program:\n```python\nx\n```"},
                   {"role": "assistant", "reasoning_content": "t", "content": "It returns 3.\n```python\nx\n```"}]
        seen = []

        async def say(sampler, messages, seed, effort, max_tokens, window=65_536):
            seen.append(messages[0]["content"])
            return replies[len(seen) - 1]

        async def passes(name, text):
            return ""
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
        with mock.patch.object(study_exam, "say", say), mock.patch.object(study_exam, "fault", passes):
            copy = await study_exam.fair_copy(None, "commerce", messages, "old\n```python\nprint(1)\n```", 0, 200, 100)
        self.assertEqual(copy, replies[1])               # the first reply talked about a correction
        self.assertIn("print(1)", seen[0])               # the teacher is shown the program that passed
        self.assertEqual(messages[0]["content"], "S")    # and the caller's conversation is left as it was


class StudySetTest(unittest.TestCase):
    def test_thinking_loses_talk_of_a_spent_budget(self):
        self.assertEqual(study_set.unlimited("Need the report. Not allowed more calls. Answer from the code."),
                         "Need the report. Answer from the code.")
        self.assertEqual(study_set.unlimited("I have used all 3 tool calls."), "The code I read answers this.")

    def test_capped_thinking_keeps_whole_first_sentences(self):
        text = "Need the cap. It is five per product. Then the program builds two carts and compares them."
        self.assertEqual(study_set.capped(text, 0), text)
        self.assertEqual(study_set.capped(text, 40), "Need the cap. It is five per product.")
        self.assertEqual(study_set.capped("one very long sentence without an end", 12), "one very")

    def test_recited_thinking_adds_the_studied_facts_about_the_evidence_most_overlapping_first_in_file_order(self):
        known = {"a.py": [{"path": "a.py", "symbol": "f", "start": 10, "end": 30, "fact": "F returns 1."},
                          {"path": "a.py", "symbol": "g", "start": 40, "end": 60, "fact": "G raises."},
                          {"path": "a.py", "symbol": "h", "start": 80, "end": 90, "fact": "H is unrelated."},
                          {"path": "a.py", "symbol": "k", "start": 45, "end": 45, "fact": "K is 3."}]}
        evidence = [{"path": "a.py", "start": 28, "end": 45}, {"path": "b.py", "start": 1, "end": 9}]
        text = study_set.recited("Where: a.py.", evidence, known, 6)
        self.assertEqual(text, "Where: a.py.\n- `f` in a.py: F returns 1.\n- `g` in a.py: G raises.\n- `k` in a.py: K is 3.")
        self.assertEqual(study_set.recited("Where: a.py.", evidence, known, 1), "Where: a.py.\n- `g` in a.py: G raises.")
        self.assertEqual(study_set.recited("Where: b.py.", evidence[1:], known, 6), "Where: b.py.")
        touching = [{"path": "a.py", "start": 30, "end": 39}]  # one line of f: not about it
        self.assertEqual(study_set.recited("Where: a.py.", touching, known, 6), "Where: a.py.")

    def test_a_thinking_only_example_ends_with_its_thinking_text(self):
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q?"},
                    {"role": "assistant", "reasoning_content": "It is in a.py.", "content": "The answer."}]
        whole, _ = render.sft(messages)
        ids, weights = render.sft(messages, thinking_only=True)
        self.assertEqual(ids, whole[:len(ids)])
        self.assertEqual(whole[len(ids)], render.END_MESSAGE)           # what closes the thinking is not studied,
        self.assertTrue(render.TOKENIZER.decode(ids).endswith("It is in a.py."))  # so more thinking may follow it
        self.assertEqual(weights[-1], 1.0)
        longer = [*messages[:2], {**messages[2], "reasoning_content": "It is in a.py.\nIt returns 1."}]
        self.assertEqual(render.sft(longer)[0][:len(ids)], ids)        # the same tokens open a longer thinking
        with self.assertRaises(ValueError):                            # nothing to study without thinking
            render.sft(messages[:2] + [{"role": "assistant", "content": "The answer."}], thinking_only=True)

    def test_an_opening_move_goes_on_to_the_students_own_most_frequent_other_windows_up_to_five_reads(self):
        move = study_exam.turn(study_exam.LEAD, ["`f` in a.py (lines 10-20)"], [{"path": "a.py", "start_line": 1, "end_line": 150}])
        samples = [[["a.py", 40, 190], ["c.py", 1, 150], ["b.py", 20, 170]], [["b.py", 1, 150], ["ghost.py", 1, 9]],
                   [["b.py", 10, 160], ["c.py", 400, 550]]]
        repo = mock.Mock(files=["a.py", "b.py", "c.py"])
        with mock.patch.object(study_set.episode, "repo", return_value=repo), \
                mock.patch.object(study_exam.units, "lines_of", return_value=[""] * 300), \
                mock.patch.object(study_exam.graph, "load", return_value={"nodes": {}}):
            out = study_set.with_alternates("commerce", move, samples)
            self.assertIs(study_set.with_alternates("commerce", move, []), move)
        read = [json.loads(c["function"]["arguments"]) for c in out["tool_calls"]]
        # a.py is already read; b.py was asked for by all three samples; c.py 1-150 exists, c.py 400-550 and ghost.py do not
        self.assertEqual(read, [{"path": "a.py", "start_line": 1, "end_line": 150}, {"path": "b.py", "start_line": 20, "end_line": 170},
                                {"path": "c.py", "start_line": 1, "end_line": 150}])
        self.assertEqual(out["reasoning_content"],
                         "The code that decides this: `f` in a.py (lines 10-20); b.py (lines 20-170); c.py (lines 1-150).")

    def test_capped_facts_are_the_first_ones_or_spread_over_the_unit(self):
        facts = [{"start": s} for s in (10, 20, 30, 300, 150, 40, 390)]
        self.assertEqual([i for i, _ in study_set.kept_facts(facts, 3, False)], [0, 1, 2])
        self.assertEqual([i for i, _ in study_set.kept_facts(facts, 3, True)], [0, 5, 6])   # lines 10, 40, 390
        self.assertEqual(len(study_set.kept_facts(facts, 0, True)), 7)
        self.assertEqual(len(study_set.kept_facts(facts[:2], 3, True)), 2)

    def test_a_catalog_fact_names_its_line(self):
        r = {"line": 57, "fact": "The marked line raises when empty; the marked guard is skipped otherwise."}
        self.assertEqual(study_set.fact_text(r), "line 57 raises when empty; the guard at line 57 is skipped otherwise.")


class MovesTest(unittest.TestCase):
    def test_sampled_windows_are_ranked_by_how_many_moves_asked_for_the_place(self):
        from studybench.train import study_moves
        samples = [[["a.py", 1, 150], ["b.py", 1, 150]], [["a.py", 100, 250]], [["a.py", 120, 270], ["c.py", 5, 60]]]
        self.assertEqual(study_moves.ranked(samples), [("a.py", 1, 150), ("b.py", 1, 150), ("c.py", 5, 60)])
        self.assertEqual(study_moves.ranked(samples, [("a.py", 140, 160)]), [("b.py", 1, 150), ("c.py", 5, 60)])


class BatchTest(unittest.TestCase):
    def test_steps_hold_a_number_of_examples_or_a_budget_of_tokens(self):
        from studybench.train import sft
        data = [mock.Mock(loss_fn_inputs={"weights": mock.Mock(data=[0.0] * n)}) for n in (50, 60, 200, 10, 10, 10)]
        self.assertEqual([len(b) for b in sft.batches(data, 4)], [4, 2])
        self.assertEqual([len(b) for b in sft.batches(data, 4, 120)], [2, 1, 3])  # a step is never empty, however long one example
        self.assertEqual(sft.batches([], 4, 120), [])


class SymbolIndexTest(unittest.TestCase):
    @pytest.mark.usefixtures("practice_checkout")
    def test_a_python_file_is_imported_by_its_dotted_name_from_its_outermost_package(self):
        from studybench.train import study_index
        self.assertEqual(study_index.module("commerce", "merchant-agent/core/merchant_agent/changes.py"),
                         "merchant_agent.changes")
        self.assertEqual(study_index.module("commerce", "examples/retail/api/mock_merchant.py"), "retail.api.mock_merchant")
        self.assertEqual(study_index.import_line("commerce", "merchant_agent.changes", ["ChangeLedger", "check_guardrails"]),
                         "from merchant_agent.changes import ChangeLedger, check_guardrails")

    def test_a_typescript_file_is_imported_by_its_path_from_the_root(self):
        from studybench.train import study_index
        self.assertEqual(study_index.module("openbot", "server/src/config.ts"), "./server/src/config")
        self.assertEqual(study_index.import_line("openbot", "./server/src/config", ["loadConfig"]),
                         'import { loadConfig } from "./server/src/config";')

    def test_a_functions_header_ends_with_its_signature_and_a_classes_is_its_first_lines(self):
        from studybench.train import study_index
        source = ["def stage(", "    self,", "    *, kind: str,", ") -> None:", "    body = 1", "    return body"]
        with mock.patch.object(study_index.units, "lines_of", return_value=source):
            d = {"path": "pkg/ledger.py", "start": 1, "end": 6, "kind": "function"}
            self.assertEqual(study_index.header("commerce", d), "\n".join(source[:4]))
            self.assertEqual(study_index.header("commerce", d | {"kind": "class"}), "\n".join(source))

    def test_index_examples_say_where_a_name_is_and_how_to_import_it(self):
        entries = [{"qual": "Ledger", "name": "Ledger", "kind": "class", "path": "pkg/ledger.py", "start": 1, "end": 9,
                    "header": "class Ledger:", "import": "from pkg.ledger import Ledger"},
                   {"qual": "Ledger.stage", "name": "stage", "kind": "method", "path": "pkg/ledger.py", "start": 2,
                    "end": 5, "header": "    def stage(self):", "import": ""}]
        graph = {"nodes": {}, "edges": {"refs": []}}
        with mock.patch.object(study_set, "rows", return_value=entries), \
                mock.patch.object(study_set.graph, "load", return_value=graph):
            made = study_set.indexed("commerce")
        self.assertEqual([e.kind for e in made], ["index-where", "index-where"])  # one importable name: no import drill
        first, method = (e.messages[-1] for e in made)
        self.assertEqual(first["reasoning_content"], "This is `Ledger` in pkg/ledger.py (lines 1-9).")
        self.assertIn("from pkg.ledger import Ledger", first["content"])
        self.assertNotIn("import", method["content"])


class FlowTest(unittest.TestCase):
    GRAPH = {"nodes": {
        "a.py::handle": {"kind": "function", "path": "a.py", "qual": "handle", "start": 10, "end": 40},
        "a.py::unused": {"kind": "function", "path": "a.py", "qual": "unused", "start": 50, "end": 60},
        "b.py::gate": {"kind": "function", "path": "b.py", "qual": "gate", "start": 5, "end": 300},
        "b.py::LIMIT": {"kind": "file", "path": "b.py"}}}

    def test_a_footprint_is_what_ran_with_the_writers_ranges_where_it_ran_them(self):
        from studybench.train import study_flow
        ran = {"a.py": [12, 13, 20], "b.py": [5, 6, 250]}
        named = [{"path": "a.py", "start": 18, "end": 22}, {"path": "a.py", "start": 52, "end": 55},
                 {"path": "c.py", "start": 1, "end": 3}]
        with mock.patch.object(study_flow.graph, "load", return_value=self.GRAPH):
            got = study_flow.footprint("commerce", ran, named)
        self.assertEqual([(s["path"], s["start"], s["end"], s["named"]) for s in got],
                         [("a.py", 18, 22, True),       # the writer's range, in a function that ran
                          ("b.py", 5, 84, False),       # a function that ran and the writer did not name: its first lines
                          ("c.py", 1, 3, True)])        # a declaration: no trace can show it; the unused function is gone
