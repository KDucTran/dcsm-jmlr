"""Numerical checks of the online rule and the sharp variable-budget result."""
import math
import unittest
import numpy as np
from dcsm import DCSM, LN2, envelope


def apply(gains, limits):
    # For any real b, P(y)=1/(1+2**b) and Q(y)=2**b/(1+2**b) are feasible.
    ctrl = DCSM(limits[0])
    path = [0.]
    for b, limit in zip(gains, list(limits[1:]) + [np.inf]):
        p = -np.logaddexp(0., b * LN2)
        q = -np.logaddexp(0., -b * LN2)
        path.append(ctrl.observe(p, q, next_bits=limit))
    return np.array(path)


class ScheduleTest(unittest.TestCase):
    def test_examples(self):
        for cap, endpoint in [(6., 64.5/64 + (64.5 - 64.5/64)/128), (8., 1.), (np.inf, 1.)]:
            trajectory = apply([7., -7.], [1., cap])
            np.testing.assert_allclose(2.**trajectory, [1., 64.5, endpoint], atol=1e-12)

    def test_vector_forecast(self):
        state = DCSM(1.)
        rng = np.random.default_rng(42)
        total = 0.
        for i in range(500):
            p, q = rng.normal(size=(2, 103)) * 3.
            h, a, b = state.predict(p, q)
            self.assertAlmostEqual(np.exp(h).sum(), 1., places=12)
            y = int(np.argmax(h)) if i % 2 else int(np.argmax(q))
            total += (h[y] - a[y])/LN2
            result = state.observe(a[y], b[y], next_bits=6. if i%7 == 0 else 8.)
            self.assertAlmostEqual(total, result, places=9)

    def test_envelope(self):
        rng = np.random.default_rng(6301)
        errors = []
        for _ in range(2000):
            n = int(rng.integers(1, 41))
            B = rng.uniform(.25, 3.)
            limits = np.r_[B, B + rng.choice([0., .5, 2., 4., 7., 10., np.inf], n-1)]
            gain = rng.uniform(0., 180.)
            bound, increments = envelope(limits, gain)
            self.assertAlmostEqual(sum(increments), gain, places=9)
            # Construct a path achieving equality, then perturb it at fixed U_n.
            exact = apply(increments, limits)[-1]
            errors.append(abs(exact-bound))
            delta = rng.normal(0., 5., n)
            path = apply(increments + delta - delta.mean(), limits)
            self.assertGreaterEqual(path[-1]+1e-9, bound)
            self.assertTrue(np.all(path[1:] >= np.maximum.accumulate(path[:-1]-limits)-1e-9))
            reordered = np.r_[B, rng.permutation(limits[1:])]
            self.assertAlmostEqual(envelope(reordered, gain)[0], bound, places=9)
        self.assertLess(max(errors), 1e-9)
        print(f"2,000 extremal paths; largest absolute gap {max(errors):.3g} bits.")

    def test_block_reduction(self):
        for B, D in [(1., 6.), (2., 2.), (.2, 4.)]:
            c, d = 2.**(-B), 2.**(-D)
            star = c*(1.-d)/(d*(1.-c))
            for m in (1, 2, 7, 45):
                limits = [B] + [np.inf, D]*(m-1) + [np.inf]
                for gain in (0., math.log2(star), 10., 50., 200.):
                    u = 2.**gain
                    expected = c+(1.-c)*u if u <= star else c/d*(d+(1.-d)*(u/star)**(1/m))**m
                    self.assertAlmostEqual(envelope(limits, gain)[0], math.log2(expected), places=9)

    def test_underflow(self):
        ctrl = DCSM()
        for p, q in [(-1., -3.)]*5000 + [(-3., -1.)]*5000:
            ctrl.observe(p, q)
        self.assertAlmostEqual(ctrl.observe(-3., -3.+math.log(4.)), math.log2(2.5), places=9)

    def test_invalid_inputs(self):
        for B in (-1., math.inf, math.nan, 0.):
            with self.assertRaises(ValueError):
                DCSM(B)
        with self.assertRaises(ValueError):
            DCSM().predict([1., 2.], [1.])
        with self.assertRaises(ValueError):
            DCSM().observe(-1., -1., next_bits=math.nan)
        with self.assertRaises(ValueError):
            envelope([1., .5], 5.)


if __name__ == "__main__":
    unittest.main()
