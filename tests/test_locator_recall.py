import json
import unittest
from unittest.mock import patch

from studybench.experiments import locator_recall


class LocatorRecallTest(unittest.TestCase):
    def test_file_and_symbol_must_belong_to_a_single_suggestion(self):
        item = {"targets": [["source/a.ts", "Paint.red"]], "files": ["source/a.ts"]}
        text = json.dumps(
            {
                "locations": [
                    {"file": "source/a.ts", "symbol": "blue"},
                    {"file": "source/b.ts", "symbol": "red"},
                ]
            }
        )
        with patch.object(locator_recall, "resolve", side_effect=lambda n, p: p):
            score = locator_recall.score("openbot", text, item, False)
            self.assertTrue(score["symbol2"] and score["file2"])
            self.assertFalse(score["pair2"] or score["pair1"])
            self.assertFalse(locator_recall.score("openbot", text, item, True)["file2"])

    def test_repaired_package_paths_resolve_only_unique_sources(self):
        files = frozenset(
            {
                "src/merchant_agent/enrichment.py",
                "a/src/ui/view.ts",
                "a/src/common/clock.ts",
                "b/src/common/clock.ts",
            }
        )
        locator_recall.resolve.cache_clear()
        locator_recall.resolve_repaired.cache_clear()
        self.addCleanup(locator_recall.resolve.cache_clear)
        self.addCleanup(locator_recall.resolve_repaired.cache_clear)
        with patch.object(locator_recall, "paths", return_value=files):
            target = "src/merchant_agent/enrichment.py"
            for f in ("merchant_agent.enrichment", "merchant_agent/enrichment.py"):
                self.assertEqual(locator_recall.resolve_repaired("commerce", f), target)
            for f in ("enrichment.py", "../merchant_agent/enrichment.py"):
                self.assertIsNone(locator_recall.resolve_repaired("commerce", f))
            self.assertEqual(
                locator_recall.resolve_repaired("openbot", "src/ui/view"),
                "a/src/ui/view.ts",
            )
            self.assertIsNone(
                locator_recall.resolve_repaired("openbot", "src/common/clock.ts")
            )

    def test_quoted_task_cannot_replace_librarian_instruction(self):
        item = {
            "question": "Write a program.",
            "population": "practice",
            "cue": "demo.X",
        }
        with patch.object(locator_recall.render, "conversation") as render:
            locator_recall.prompt_ids("commerce", item, "base", 0, True)
            messages, _, effort = render.call_args.args
            self.assertEqual(messages[0]["role"], "system")
            payload, last = messages[1]["content"].splitlines()
            self.assertEqual(
                json.loads(payload),
                {"repository": "commerce", "task_description": item["question"]},
            )
            self.assertEqual(last, locator_recall.ENDING)
            self.assertEqual(effort, 0)

    def test_smallest_definition_covering_each_evidence_line_is_eligible(self):
        nodes = [
            {"path": "app.py", "kind": "class", "qual": "Color", "start": 5, "end": 20},
            {
                "path": "app.py",
                "kind": "method",
                "qual": "Color.red",
                "start": 9,
                "end": 12,
            },
        ]
        q = {"evidence": [{"path": "app.py", "start_line": 9, "end_line": 10}]}
        targets, _ = locator_recall.evidence_targets(nodes, q)
        self.assertEqual(targets, [("app.py", "Color.red")])
