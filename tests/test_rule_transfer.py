import unittest

from studybench.experiments.rule_transfer import score


class ExecutionAnswerTest(unittest.TestCase):
    def test_boolean_and_numeric_answers_have_different_json_types(self):
        grade = score('[1,true,{"flag":[0]}]', [True, 1, {"flag": [False]}])
        self.assertEqual(grade["hits"], [0, 0, 0])

    def test_fenced_arrays_partial_credit_and_missing_results(self):
        expected = [None, "May", {"label": "Search", "detail": "inbox"}]
        good = '```json\n[null,"March",{"detail":"inbox","label":"Search"}]\n```'
        self.assertEqual(score(good, expected)["hits"], [1, 0, 1])
        self.assertFalse(score('[null,"May"]', expected)["parsed"])
        self.assertEqual(score(good, expected, failed=True)["credit"], 0)


if __name__ == "__main__":
    unittest.main()
