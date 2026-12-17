import unittest
from collections import Counter

from studybench.train import render
from studybench.experiments import api_cue_likelihood, api_cues


class ApiCueTest(unittest.TestCase):
    def test_import_cue_contains_only_repository_declarations(self):
        py = "import os, shopping_agent as shop\nfrom retail.api import cart as c  # a behavioral hint\nsolve(c)"
        self.assertEqual(
            api_cues.repository_imports("commerce", py),
            "import shopping_agent as shop\nfrom retail.api import cart as c",
        )
        ts = 'import { /* guess */ clock as c } from "./shared/clock";\nimport {foo} from "bun";'
        self.assertEqual(
            api_cues.repository_imports("openbot", ts),
            'import { clock as c } from "./shared/clock";',
        )

    def test_rotation_keeps_multiset_with_duplicate_records(self):
        source = {"a": "x", "b": "x", "c": "y", "d": "z"}
        assignment = api_cues.rotation("repo", source)
        self.assertEqual(
            Counter(source.values()), Counter(source[k] for k in assignment.values())
        )
        self.assertTrue(all(source[k] != source[v] for k, v in assignment.items()))

    def test_first_mention_handles_native_markers_and_multibyte_prefix(self):
        ids = render.TOKENIZER.encode_ordinary
        before = ids("café CheckCellular, then CheckCell")
        target = [render.THINKING, *before, render.ANSWER, *ids("CheckCell(x)")]
        found = api_cue_likelihood.first_mentions(
            target, ["CheckCell", "CheckCellular"], ""
        )
        self.assertEqual(set(found), {"CheckCell"})
        self.assertTrue(
            all(i < target.index(render.ANSWER) for i in found["CheckCell"])
        )
        self.assertIn(
            "CheckCell",
            render.TOKENIZER.decode([target[i] for i in found["CheckCell"]]),
        )
        self.assertEqual(
            api_cue_likelihood.first_mentions(
                target, ["CheckCell"], "Please use CheckCell."
            ),
            {},
        )
