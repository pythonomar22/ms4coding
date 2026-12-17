import unittest

from studybench.experiments import paired_api_inputs as api
from studybench.experiments import rehearsal_behavior as behavior


class BehavioralCaseTest(unittest.TestCase):
    def test_only_consistent_native_mutation_can_support_a_question(self):
        inputs = [{"x": 1}, {"x": 2}]
        original = [{"value": 20}, {"value": 40}]
        mutation = [{"value": 19}, {"value": 40}]
        answers = [
            original,
            original,
            original[::-1],
            original[::-1],
            mutation,
            mutation,
        ]
        rows, errors = behavior.checked(answers, inputs)
        self.assertEqual(errors, {})
        self.assertEqual(
            behavior.select("sample", "task", rows)[0]["outputs"], [20, 40]
        )
        answers[-1] = original
        rows, _ = behavior.checked(answers, inputs)
        self.assertEqual(behavior.select("sample", "task", rows), [])

    def test_copy_answers_and_original_inputs_are_excluded(self):
        values = [{"x": "red"}, {"x": "blue"}]
        seen = {api.canon(values[0])}
        self.assertEqual(behavior.data_values({"cases": values}, seen), values[1:])
        rows = [
            {
                "input": x,
                "stable": {(): x["x"]},
                "changed": {()},
                "copied": {api.canon(x["x"])},
            }
            for x in values
        ]
        self.assertEqual(behavior.select("sample", "task", rows), [])
