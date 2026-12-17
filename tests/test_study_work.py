import json
import unittest
from unittest import mock

import pytest

from studybench.train import study_exam, study_work


def read(path: str, start: int, end: int, i: int = 0) -> dict:
    return {"id": f"read_{i}", "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": path, "start_line": start, "end_line": end})}}


class WorkedAnswerTest(unittest.IsolatedAsyncioTestCase):
    def test_the_program_is_the_last_block_that_imports_the_repository(self):
        answer = "Rule.\n```python\nfrom merchant_agent import x\nassert x\n```\nIt prints:\n```\nok\n```"
        self.assertIn("merchant_agent", study_work.program_of("commerce", answer))
        self.assertEqual(study_work.program_of("commerce", "```\nprint(1)\n```").strip(), "print(1)")
        self.assertIsNone(study_work.program_of("commerce", "no code"))

    @pytest.mark.usefixtures("practice_checkout")
    async def test_a_program_counts_only_with_two_real_asserts_no_exit_call_no_copy_and_no_talk_of_the_process(self):
        ran = mock.AsyncMock(return_value=(0, "ok"))
        with mock.patch.object(study_work.contracts, "run_checked", ran), \
                mock.patch.object(study_work.rules, "problems", return_value=[]):
            good = "```python\nfrom merchant_agent import x\nassert x.a == 1\nassert x.b == 2\nprint('ok')\n```"
            self.assertEqual(await study_work.checked("commerce", good), ("", "ok"))
            ran.assert_awaited_once()
            self.assertTrue(ran.await_args.kwargs["coverage"])        # every assert must have run
            for bad, why in ((good.replace("assert x.b == 2\n", ""), "two assert"),
                             (good.replace("assert x.b == 2", "assert x.b is not None"), "two assert"),
                             (good.replace("print('ok')", "import sys; sys.exit(0)"), "exit call"),
                             (good.replace("print('ok')", "# exact copy of the real decision logic"), "copy"),
                             (good.replace("print('ok')", "# check the actual import path"), "comments talk"),
                             (good.replace("from merchant_agent import x\n", ""), "does not import")):
                problem, _ = await study_work.checked("commerce", bad)
                self.assertIn(why, problem)
        self.assertEqual(ran.await_count, 1)                          # none of the bad ones was run

    @pytest.mark.usefixtures("practice_checkout")
    async def test_a_program_that_passes_every_mutant_of_the_evidence_or_has_none_does_not_count(self):
        ran = mock.AsyncMock(return_value=(0, "ok"))
        good = "```python\nfrom merchant_agent import x\nassert x.a == 1\nassert x.b == 2\nprint('ok')\n```"
        evidence = [{"path": "a.py", "start": 3, "end": 9}]
        tried = {"at": "exit 0", "exit": 0}
        for verdict, tier in (({"verified": True, "tried": [tried]}, "caught"), ({"verified": False, "tried": [tried]}, "unaffected"),
                              ({"verified": False, "tried": [{"at": "library", "exit": 1}]}, "changed"), ({"verified": False, "tried": []}, "none")):
            study_work._kills.clear()
            with mock.patch.object(study_work.contracts, "run_checked", ran), \
                    mock.patch.object(study_work.rules, "problems", return_value=[]), \
                    mock.patch.object(study_work.mutation, "verify", mock.AsyncMock(return_value=verdict)) as verify:
                problem, _ = await study_work.checked("commerce", good, evidence)
                self.assertEqual(await study_work.kills("commerce", study_work.program_of("commerce", good), evidence), tier)
                self.assertEqual(verify.await_count, 1)               # the second look is remembered
            self.assertEqual(bool(problem), tier in ("unaffected", "none"))

    def test_a_program_with_its_own_copy_of_the_function_in_question_is_a_replica(self):
        nodes = {"a": {"kind": "function", "name": "probeActionFor", "path": "s/store.ts", "start": 10, "end": 40},
                 "b": {"kind": "function", "name": "main", "path": "s/store.ts", "start": 50, "end": 60},
                 "c": {"kind": "function", "name": "elsewhere", "path": "s/store.ts", "start": 200, "end": 220}}
        evidence = [{"path": "s/store.ts", "start": 30, "end": 55}]
        with mock.patch.object(study_work.graph, "load", return_value={"nodes": nodes}):
            self.assertEqual(study_work.replica("openbot", "function probeActionFor(x) {\n  return 1;\n}\n", evidence), "probeActionFor")
            self.assertEqual(study_work.replica("openbot", "const probeActionFor = (x) => 1;\n", evidence), "probeActionFor")
            self.assertEqual(study_work.replica("openbot", "import { probeActionFor } from './s/store';\nconst r = probeActionFor(1);\n"
                                                           "async function main() {}\nfunction elsewhere() {}\n", evidence), "")

    def test_process_talk_in_a_program_is_looked_for_in_its_comments_only(self):
        code = "const url = 'http://example.com:8080/a.ts:12';\nlet observed: string = run(url);\n"
        talk = lambda p: study_work.PROGRAM_TALK.search(" ".join(m.group(0) for m in study_work.COMMENT.finditer(p)))  # noqa: E731
        self.assertIsNone(talk(code))
        self.assertTrue(talk(code + "// see registry.ts:88, which I could not read\n"))
        self.assertTrue(talk("x = 1  # check the actual import path\n"))

    def test_a_closed_book_write_up_may_not_mention_the_program_or_what_it_does_not_know(self):
        for text in ("The program checks both cases.", "The facts are silent on the cap.", "Rather than guessing, it compares.",
                     "That detail is not specified.", "Anything else is out of scope."):
            self.assertTrue(study_work.LIMITS.search(text), text)
        self.assertFalse(study_work.LIMITS.search("`absent_tools` drops the stage tool; the queue stays while any write system is on."))

    def test_asserts_that_check_nothing_are_not_counted(self):
        program = ("assert out is not None\nassert isinstance(out, dict)\nassert 'v' not in d or True\n"
                   "assert p is not None or p is None\nassert x == x\nassert True\n"
                   "assert out['total'] == 3\nassert outcome.is_error\nassert out is not None and out['n'] == 2\n")
        self.assertEqual(study_work.checks("python", program), 3)
        self.assertEqual(study_work.checks("python", "assert (\n"), 0)
        ts = ("assert.ok(result !== undefined);\nassert.equal(typeof run === 'function', true);\n"
              "assert.equal(result.allowed, false);\nassert.deepEqual(rows, [1, 2]);\nassert(ok || true);\n")
        self.assertEqual(study_work.checks("ts", ts), 2)

    def test_process_talk_is_recognised_and_plain_explanation_is_not(self):
        for text in ("I could not verify the constructor.", "The phrase list was truncated in the file view.",
                     "Not shown in my reads.", "See lines 40-52.", "As printed, the count is 3.", "It is in merchant.py:154-185.",
                     "Adjust the names if your build differs.", "I have no tool calls left.", "You're right, it fails.",
                     "My earlier answer used the wrong import.", "Working notes, plain sentences: the rule is x.",
                     "In the run, both changes stay pending.", "Expected output: three lines.", "The program builds two carts.",
                     "Four cases, matching the run.", "Is it trimmed? No: the test is on the raw value."):
            self.assertTrue(study_work.PROCESS.search(text), text)
        plain = "`check_guardrails` collects every violation in order, so the count failure comes first and both lines add theirs."
        self.assertFalse(study_work.PROCESS.search(plain))
        for domain in ("A tool call with no tools enabled raises with the message 'no tools'.",
                       "The user's expectation was wrong: the first match wins."):
            self.assertFalse(study_work.PROCESS.search(domain), domain)  # words about the code, not about the process
        self.assertEqual(study_work.clean(plain, 100), "")
        self.assertEqual(study_work.clean(plain * 9, 100), "145 words")
        self.assertEqual(study_work.clean(plain + "\n```\nx\n```", 100), "a code block")
        self.assertEqual(study_work.clean("You're right. " + plain, 100), "process talk")
        self.assertEqual(study_work.clean("  ", 100), "empty")
        self.assertTrue(study_work.NARRATES.search("The program builds two carts."))
        self.assertFalse(study_work.NARRATES.search("Both carts keep the cap: the program below shows it."))

    async def test_a_draft_that_is_too_long_is_asked_again_with_its_word_count(self):
        asked = []

        async def say(sampler, messages, seed, effort, max_tokens):
            asked.append(messages[-1]["content"])
            return {"content": "word " * (400 if len(asked) == 1 else 50)}
        args = mock.Mock(effort=200, max_tokens=100)
        with mock.patch.object(study_work, "say", say):
            text, rejected = await study_work.written(None, [], "Explain.", "write-up", 0, args)
        self.assertEqual(len(text.split()), 50)
        self.assertIn("400 words", asked[1])
        self.assertTrue(rejected.startswith("[400 words]"))

    def test_the_answer_is_the_explanation_and_the_program(self):
        answer = study_work.assembled("commerce", "The rule.\n", "assert True\n")
        self.assertEqual(answer, "The rule.\n\n```python\nassert True\n```")

    def test_later_reads_are_folded_into_the_opening_move_when_they_show_something_new(self):
        opening = study_exam.turn(study_exam.LEAD, ["`f` in a.py (lines 10-20)"], [{"path": "a.py", "start_line": 1, "end_line": 150}])
        later = [{"role": "assistant", "tool_calls": [read("a.py", 30, 60), read("b.py", 1, 40, 1)]},
                 {"role": "assistant", "tool_calls": [{"id": "g", "type": "function", "function": {"name": "grep", "arguments": "{}"}}]}]
        with mock.patch.object(study_work, "located", return_value=[("b.py", "`B` in b.py (lines 1-40)")]):
            move = study_work.folded("commerce", opening, later)
        windows = [json.loads(c["function"]["arguments"]) for c in move["tool_calls"]]
        self.assertEqual(windows, [{"path": "a.py", "start_line": 1, "end_line": 150}, {"path": "b.py", "start_line": 1, "end_line": 40}])
        self.assertEqual(move["reasoning_content"], "The code that decides this: `f` in a.py (lines 10-20); `B` in b.py (lines 1-40).")
        self.assertEqual(len({c["id"] for c in move["tool_calls"]}), 2)
        self.assertIs(study_work.folded("commerce", opening, later[1:]), opening)  # nothing new was read


class TidyReadsTest(unittest.TestCase):
    def test_a_span_the_previous_window_shows_gets_no_window_of_its_own(self):
        spans = [{"path": "a.py", "start": 100, "end": 110}, {"path": "a.py", "start": 270, "end": 280}]
        with mock.patch.object(study_exam.units, "lines_of", return_value=[""] * 1000):
            first = study_exam.reads("commerce", spans[:1])[0]
            inside = {"path": "a.py", "start": first["end_line"] - 12, "end": first["end_line"] - 2}
            self.assertEqual(len(study_exam.reads("commerce", [spans[0], inside], tidy=True)), 1)
            self.assertEqual(len(study_exam.reads("commerce", spans, tidy=True)), 2)  # a span outside it still gets one


class RulesTest(unittest.TestCase):
    def test_a_method_named_compile_is_not_the_builtin(self):
        from studybench.practice import rules
        self.assertEqual(rules.source_use("class T:\n    def compile(self, student):\n        return student\n"), [])
        self.assertEqual(rules.source_use("import re\nP = re.compile('x')\nt.compile(m)\n"), [])
        self.assertTrue(rules.source_use("code = compile(text, 'f', 'exec')\n"))


class SoundRowTest(unittest.TestCase):
    def row(self, working="The rule is applied per line, so two lines give two messages.", write_up="Each line is checked.",
            program="assert f(1) == 2\nassert f(2) == 3", read="(lines 1-9 of 20)\n0001: def f(x):"):
        return {"program": program, "messages": [
            {"role": "system", "content": ""}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": []}, {"role": "tool", "content": read},
            {"role": "assistant", "reasoning_content": working, "content": f"{write_up}\n\n```python\n{program}\n```"}]}

    def test_a_clean_row_is_sound(self):
        self.assertTrue(study_work.sound(self.row()))

    def test_residue_of_the_process_a_failed_read_and_a_check_that_cannot_fail_are_not(self):
        self.assertFalse(study_work.sound(self.row(working="It is dropped... actually the first walk shows it kept.")))
        self.assertFalse(study_work.sound(self.row(write_up="The draft program's odd line is gone.")))
        self.assertFalse(study_work.sound(self.row(working="import io, os\nprint(1)")))
        self.assertFalse(study_work.sound(self.row(read="Error: ValueError: no lines 145-40")))
        self.assertFalse(study_work.sound(self.row(program="assert f(1) == 2 or True\nassert f(2) == 3")))
