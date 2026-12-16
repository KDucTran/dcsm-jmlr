"""DCSM for variable loss budgets. Scores use natural logs, budgets use bits.

A limit declared just after position i first affects the forecast at i+1.
Use math.inf to skip that starting point. Only two log masses persist.
"""
from __future__ import annotations

import math
from typing import Iterable
import numpy as np

LN2 = math.log(2.0)


def _log_pmf(logits):
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty vector of unmasked logits.")
    y = x - x.max()
    return y - math.log(np.exp(y).sum())


class DCSM:
    """Online controller on one stream of tokens, with a common vocabulary.

    Typical autoregressive use:
        mix = DCSM(prefix_bits=1)
        log_h, p, q = mix.predict(logits_p, logits_q)
        y = int(log_h.argmax())  # or take the annotation at this position
        mix.observe(p[y], q[y], next_bits=6 if y == end_id else 8)

    Feed the same token into both prompt histories before the next prediction.
    Pass externally normalised log probabilities to observe() to score a recorded
    target without storing an entire vocabulary. No forecast updates the state.
    """
    __slots__ = ("_floor", "_surplus")

    def __init__(self, prefix_bits=1.0):
        if not (0 < prefix_bits < math.inf):
            raise ValueError("The prefix budget must be positive and finite.")
        self._floor = -float(prefix_bits) * LN2
        self._surplus = math.log(-math.expm1(self._floor))

    @property
    def gain_bits(self):
        return float(np.logaddexp(self._floor, self._surplus)) / LN2

    @property
    def log_weight(self):
        """Log of the current proposal weight."""
        return self._surplus - float(np.logaddexp(self._floor, self._surplus))

    def predict(self, logits_p, logits_q):
        """Return log(H), log(P), log(Q) from two vectors of raw logits."""
        p, q = _log_pmf(logits_p), _log_pmf(logits_q)
        if p.shape != q.shape:
            raise ValueError("Both laws must share one vocabulary.")
        r = np.logaddexp(self._floor, self._surplus)
        h = np.logaddexp(p + (self._floor - r), q + (self._surplus - r))
        return h, p, q

    def observe(self, log_p, log_q, *, next_bits=6.0):
        """Score the same realised token once and protect the new origin.

        next_bits is the budget from this position to every future endpoint.
        Passing infinity keeps every earlier commitment in force.
        """
        p, q = float(log_p), float(log_q)
        if max(p, q) > 1e-12 or not math.isfinite(p) or not math.isfinite(q):
            raise ValueError("Expected two finite log probabilities.")
        if not next_bits > 0:
            raise ValueError("Use a positive number of bits or +infinity.")
        s = self._surplus + (q - p)
        r = float(np.logaddexp(self._floor, s))
        h = -float(next_bits) * LN2
        if r + h > self._floor:
            self._floor = r + h
            self._surplus = r + math.log(-math.expm1(h))
        else:
            self._surplus = s
        return r / LN2


def envelope(origin_bits: Iterable[float], proposal_bits: float):
    """Sharp lower bound on terminal gain and extremal log-ratios, in bits.

    origin_bits has length n: [B, D_1, ..., D_{n-1}]. Entry i determines
    protection from the end of i observations. Use +inf for omitted starts.
    Solve for the common log-odds by sorting finite thresholds in O(n log n).
    This is a retrospective certificate, separate from the O(1) online update.
    """
    b = np.array(list(origin_bits), dtype=np.float64)
    if (b.ndim != 1 or b.size == 0 or not np.isfinite(b[0]) or b[0] <= 0
            or not np.all(b >= b[0])):
        raise ValueError("Expected finite B > 0 and D_i >= B.")
    if not 0 <= proposal_bits < math.inf:
        raise ValueError("The sharp endpoint comparison requires U_n >= 1.")
    if proposal_bits == 0.0:
        return 0.0, np.zeros_like(b)
    # a_i = log((1-d_i)/d_i), finite even when exp(-D_i*LN2) underflows.
    finite = np.isfinite(b)
    h = b[finite] * LN2
    log_one_minus = np.log(-np.expm1(-h))
    a = h + log_one_minus
    thresholds = np.sort(a)
    k = np.arange(1, thresholds.size + 1)
    levels = (proposal_bits * LN2 + np.cumsum(thresholds)) / k
    level = levels[np.flatnonzero(levels <= np.r_[thresholds[1:], np.inf])[0]]
    increments = np.zeros_like(b)
    increments[finite] = np.maximum(0., level - a)
    factors = np.logaddexp(-h, log_one_minus + increments[finite])
    factors[increments[finite] == 0] = 0.0
    return math.fsum(factors) / LN2, increments / LN2
