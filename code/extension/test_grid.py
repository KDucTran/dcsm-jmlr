"""Run with python test_grid.py. No saved scores or model weights required."""
from decimal import Decimal, localcontext
import math
import unittest

import numpy as np

from dcsm_grid import LN2, bayes, checked_dcsm, checked_tracker, dcsm, max_dd, origin_dd


class GridTests(unittest.TestCase):
    def test_within_block_decline(self):
        z = np.array([7.0, -7.0]) * LN2
        gain = checked_dcsm(z, [2])
        np.testing.assert_allclose(gain, [0.0, math.log2(64.5), 0.0], atol=1e-14)
        self.assertGreater(max_dd(gain), 6.0)
        self.assertLess(origin_dd(gain, [2]), 1e-14)
        self.assertLessEqual(max_dd(dcsm(z)), 6.0 + 1e-14)

    def test_tracker_update_schedule(self):
        z = np.array([-1., 4., -10., 4.])
        single = checked_tracker(z, [4])
        np.testing.assert_allclose(np.cumsum(single) / LN2, bayes(z)[1:], atol=1e-14)
        two = checked_tracker(z, [2, 4], eta=0.5)
        np.testing.assert_allclose(np.cumsum(two[2:]) / LN2, bayes(z[2:])[1:], atol=1e-14)

    def test_recovery_after_near_zero_surplus(self):
        z = np.r_[np.full(5000, -2.), np.full(5000, 2.), math.log(4.)]
        self.assertAlmostEqual(dcsm(z)[-1], math.log2(2.5), places=10)

    def test_input_validation(self):
        for ends in ([], [0, 2], [1], [1, 1, 2], [1.5, 2], [2, 1, 2]):
            with self.assertRaises(ValueError):
                dcsm([1., 1.], ends)
        for budgets in ((0, 1), (2, 1), (1, math.inf)):
            with self.assertRaises(ValueError):
                dcsm([0.], [1], *budgets)
        with self.assertRaises(ValueError):
            dcsm([np.nan])

    def test_decimal_crosscheck(self):
        # Match the order of the draws in the archived numerical experiment.
        rng = np.random.default_rng(3496)
        count = 0
        worst = 0.
        with localcontext() as ctx:
            ctx.prec = 130
            for _ in range(1000):
                n = int(rng.integers(1, 90))
                drawdown = rng.uniform(.25, 10)
                prefix = rng.uniform(.1, drawdown)
                z = rng.uniform(-3., 3., n)
                boundary = rng.binomial(1, .3, n)
                boundary[-1] = 1
                gain = checked_dcsm(z, np.flatnonzero(boundary) + 1, prefix, drawdown)

                # Independent recursion in probability space. Lift the same
                # floating-point starting constants to exact Decimal values.
                floor = Decimal(2.**(-prefix))
                d = Decimal(2.**(-drawdown))
                wealth = Decimal(1)
                for j, value in enumerate(z):
                    share = 1 - floor / wealth
                    wealth *= 1 - share + share * Decimal(math.exp(value))
                    if boundary[j]:
                        floor = max(floor, wealth * d)
                    worst = max(worst, abs(math.log2(wealth) - gain[j + 1]))
                    count += 1
        print(f"Checked {count:,} prefixes on 1,000 grids. Maximum error {worst:.6g} bits.")
        self.assertEqual(count, 44613)
        self.assertLess(worst, 5e-14)


if __name__ == "__main__":
    unittest.main()
