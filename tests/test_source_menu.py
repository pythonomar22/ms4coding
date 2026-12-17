import unittest

import numpy as np

from studybench.experiments import source_menu, source_menu_eval


class MenuDecisionTest(unittest.TestCase):
    def test_selector_cost_is_charged_to_every_tool_episode(self):
        cells = {"paths": np.zeros((2, 1, 5))}
        source_menu_eval.charge(
            cells,
            ["active", "abstain"],
            {"paths": {"active": [60, 1], "abstain": [42, 1]}},
        )
        np.testing.assert_array_equal(
            cells["paths"][:, 0, 2:], [[11, 60, 1], [8, 42, 1]]
        )
        np.testing.assert_array_equal(cells["paths"][:, :, :2], 0)

    def test_numeric_choice_preserves_abstention_and_distinct_files(self):
        labels = {41: 0, 42: 1, 43: 2, 44: 3}
        files = ["a.py", "b.py", "c.py"]
        self.assertEqual(
            source_menu.selected([(17, -0.1), (42, -1)], labels, files), []
        )
        self.assertEqual(
            source_menu.selected([(41, -0.1), (44, -1)], labels, files), []
        )
        top = [(43, -0.1), (9, -0.2), (43, -0.3), (42, -0.5), (41, -1), (44, -3)]
        self.assertEqual(source_menu.selected(top, labels, files), ["b.py", "a.py"])
