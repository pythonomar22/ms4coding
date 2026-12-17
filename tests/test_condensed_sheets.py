import unittest

from studybench.experiments import condensed_evidence as repair
from studybench.experiments import condensed_sheets as sheets


class CondensedStudyTest(unittest.TestCase):
    def test_expanded_evidence_remains_an_exact_original_substring(self):
        line = (
            "- First point. The seasonal price includes tax; weekly shipping is extra."
        )
        excerpt = repair.span(line, "price includes tax")
        self.assertEqual(excerpt, "The seasonal price includes tax;")
        self.assertIn(excerpt, line)

    def test_entry_packing_charges_both_books_and_preserves_the_same_facts(self):
        rows = [
            {
                "supported": True,
                "note": "short note",
                "quote": "too long " * 400,
                "line": 1,
            },
            {
                "supported": True,
                "note": "Grounded rule",
                "quote": "A literal fact",
                "line": 2,
            },
        ]
        self.assertEqual(sheets.pack(rows), rows[1:])
