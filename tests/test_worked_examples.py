import unittest
from types import SimpleNamespace
from unittest.mock import patch

from studybench.experiments import worked as w


class WorkedExampleTests(unittest.TestCase):
    def test_equal_active_and_submitted_lengths_preserve_the_complete_answer(self):
        context = [10, 11, 12]
        for text in ([31, 32, *w.END], [41, 42, 43, 44, 45, *w.END]):
            target = w.matched_datum(context, text, 4, 7)
            weights = target.loss_fn_inputs["weights"].data
            ids = target.loss_fn_inputs["target_tokens"].data
            self.assertEqual(len(weights), 9)
            self.assertEqual(sum(weights), 4)
            self.assertEqual(weights[:2], [0.0, 0.0])
            self.assertEqual(ids[2 : 2 + len(text)], text)
            self.assertEqual(weights[2 + len(text) - 2 : 2 + len(text)], [1.0, 1.0])
            self.assertTrue(all(x == 0 for x in weights[2 + len(text) :]))

    def test_selection_masks_private_thought_and_preserves_control_coincidences(self):
        task = SimpleNamespace(
            codebase="commerce", id="fixture", question="What's in the catalog?", defs=[{"path": "x"}]
        )
        rows = []
        traces = []
        for i, answer in enumerate(["missing", "short", "a substantially longer response", "flagged"]):
            traces.append(
                SimpleNamespace(
                    failed="",
                    truncated=False,
                    answer=answer,
                    calls=[SimpleNamespace(prompt=[8, 9], tokens=[5555555])],
                )
            )
            rows.append(
                {
                    "sample": i,
                    "answer_hash": w.dependence.digest(answer),
                    "passed": 0 if i == 0 else 1,
                    "audit": {"status": "tracked", "flags": ["rule"] if i == 3 else []},
                }
            )
        with (
            patch.object(w, "load_trace", side_effect=traces),
            patch.object(w, "trace_path", return_value="fixture"),
        ):
            pair = w.make_pair(task, rows, None)
        self.assertEqual(pair.record["verified_count"], 2)
        self.assertEqual(pair.record["samples"]["verified"], 1)
        self.assertEqual(
            pair.record["samples"]["unfiltered"],
            min(range(4), key=lambda i: w.seed("worked-control-v1", "commerce", "fixture", i)),
        )
        self.assertEqual(pair.contexts[1], [8, 9] + w.HEADER)
        self.assertTrue(all(5555555 not in x for x in pair.contexts))
