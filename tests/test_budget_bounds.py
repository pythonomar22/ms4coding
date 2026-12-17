import unittest

import numpy as np

from studybench.expertise import expertise
from studybench.experiments import budget_bounds


class BudgetBoundTest(unittest.TestCase):
    def test_vectorized_frontier_matches_scalar_at_and_between_budgets(self):
        cells = np.array(
            [
                [[2200, 55], [5000, 94]],
                [[9000, 72], [4000, 54]],
                [[3500, 70], [3500, 90]],
            ],
            float,
        )
        for c in (1500, 3500, 4000, 12000):
            for s in (0, 65, 100):
                got = budget_bounds.frontier(cells, cost=c, score=s)
                want = [expertise([*map(tuple, v), (c, s)]) for v in cells]
                np.testing.assert_allclose(got, want)

    def test_conditional_upper_uses_only_the_minimum_new_cost(self):
        rng = np.random.default_rng(8121)
        for _ in range(25):
            cells = np.column_stack(
                [rng.uniform(1000, 15000, 2), rng.uniform(0, 100, 2)]
            )[None]
            upper = budget_bounds.frontier(cells, cost=6000)[0]
            new = budget_bounds.frontier(
                cells, cost=rng.uniform(6000, 50000), score=rng.uniform(0, 100)
            )[0]
            self.assertLessEqual(new, upper + 1e-10)
            self.assertGreaterEqual(new, budget_bounds.frontier(cells)[0] - 1e-10)
