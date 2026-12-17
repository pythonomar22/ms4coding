import unittest

from studybench.experiments import linked_notes, linked_source


class LinkedStudyTest(unittest.TestCase):
    def test_calls_exclude_comments_and_nested_owners(self):
        site = {
            "path": "app/src/lib/time.ts",
            "kind": "function",
            "excerpt": "export function first() { /* pretend() */ function later() { wait(); } return real(); }",
        }
        self.assertEqual(linked_source.calls(site), {(False, "real")})
        site["path"] = "src/time.py"
        site["excerpt"] = (
            "def first():\n    def later():\n        wait()\n    return real()"
        )
        self.assertEqual(linked_source.calls(site), {(False, "real")})

    def test_alias_resolves_within_the_registered_snapshot(self):
        p = "app/src/view.ts"
        src = 'import { name as display } from "@/lib/fmt";'
        self.assertEqual(
            linked_source.ts_imports(p, src, {p, "app/src/lib/fmt.ts"}),
            {"display": "app/src/lib/fmt.ts::name"},
        )
        self.assertEqual(linked_source.ts_imports(p, src, {p}), {})

    def test_regex_literal_can_be_distinguished_from_a_process_call(self):
        path = "src/calendar.ts"
        harmless = "export function step(s: string) { return /^days/.exec(s); }"
        self.assertTrue(linked_source.blocked_source(path, harmless))
        self.assertFalse(
            linked_source.blocked_source(path, harmless, allow_literal_regex=True)
        )
        self.assertTrue(
            linked_source.blocked_source(
                path, "function test() { runner.exec(); }", allow_literal_regex=True
            )
        )

    def test_note_requires_distinct_evidence_on_both_sides(self):
        import json

        root = {"qual": "total", "path": "cost.py", "excerpt": "return twice(x)"}
        callee = {"excerpt": "return 2 * x"}
        bundle = {"caller": root, "callees": {"cost.py::twice": callee}}
        note = {
            "note": "The total doubles each input.",
            "question": "How is the total computed?",
            "root_quote": "twice(x)",
            "callee_quote": "2 * x",
        }
        self.assertIsNotNone(
            linked_notes.entry(json.dumps(note), bundle, {"cut": False})
        )
        note["callee_quote"] = "twice(x)"
        self.assertIsNone(linked_notes.entry(json.dumps(note), bundle, {"cut": False}))
