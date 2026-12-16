"""Pathwise scores for two prediction laws and a choice of protected boundaries.

Inputs are *natural* log likelihood ratios of the observed tokens. All gains
include time zero and are expressed in bits. Endpoints are one-based counts
of observations, so the first block is ratios[:ends[0]].
"""
import math

import numpy as np

LN2 = math.log(2.0)


def _inputs(ratios, ends):
    z = np.asarray(ratios, dtype=float)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all():
        raise ValueError("Expected a nonempty vector of finite log ratios")
    if ends is None:
        return z, np.arange(1, z.size + 1)
    ends = np.asarray(ends)
    if (ends.ndim != 1 or not ends.size or ends.dtype.kind not in "iu"
            or ends[0] < 1 or ends[-1] != len(z)
            or np.any(ends[1:] <= ends[:-1])):
        raise ValueError("Use strictly increasing positive endpoints ending at n")
    return z, ends.astype(np.intp, copy=False)


def _dcsm(z, end_mask, prefix, drawdown):
    """Algorithm 1, using the ratio of the two realised-token probabilities."""
    floor = -prefix * LN2
    surplus = math.log(-math.expm1(floor))
    log_d = -drawdown * LN2
    keep = math.log(-math.expm1(log_d))
    gains = np.empty(z.size + 1)
    gains[0] = 0.0
    for t, value in enumerate(z, 1):
        surplus += value
        log_ratio = np.logaddexp(floor, surplus)
        gains[t] = log_ratio / LN2
        if end_mask[t - 1] and log_d + log_ratio > floor:
            floor = log_ratio + log_d
            surplus = log_ratio + keep
    return gains


def dcsm(ratios, ends=None, prefix=1.0, drawdown=6.0):
    """Run DCSM with budgets in bits. Omit ends to protect every token."""
    if not (0 < prefix <= drawdown and math.isfinite(drawdown)):
        raise ValueError("The budgets must satisfy 0 < prefix <= drawdown < infinity")
    z, ends = _inputs(ratios, ends)
    mask = np.zeros(z.size, dtype=bool)
    mask[ends - 1] = True
    return _dcsm(z, mask, prefix, drawdown)


def bayes(ratios):
    """Gain of the equal-prior sequence mixture of P and the proposal."""
    return np.logaddexp(0.0, np.r_[0.0, np.cumsum(ratios)]) / LN2 - 1.0


def max_dd(gain):
    """Largest decline between any two points in chronological order."""
    return float(np.max(np.maximum.accumulate(gain) - gain))


def origin_dd(gain, ends):
    """Decline from any completed block or time zero to any later token."""
    peaks = np.full(len(gain), -np.inf)
    peaks[0] = gain[0]
    peaks[ends] = gain[ends]
    return float(np.max(np.maximum.accumulate(peaks) - gain))


def checked_dcsm(ratios, ends, prefix=1.0, drawdown=6.0):
    """Check Theorem 8, including within-block endings and factorisation."""
    z, ends = _inputs(ratios, ends)
    gain = dcsm(z, ends, prefix, drawdown)
    if min(gain) < -prefix - 1e-8 or origin_dd(gain, ends) > drawdown + 1e-8:
        raise ArithmeticError("DCSM exceeded a protected loss budget")
    if len(ends) < len(z):
        collapsed = np.add.reduceat(z, np.r_[0, ends[:-1]])
        reference = dcsm(collapsed, prefix=prefix, drawdown=drawdown)
        np.testing.assert_allclose(gain[ends], reference[1:], rtol=0, atol=2e-8)
    return gain


def tracker(ratios, ends, eta=1 / 31):
    """Return log(T_t/P_t) at each token. Switch prompts only between answers."""
    if not 0 < eta < 1:
        raise ValueError("Switch probability must be strictly between zero and one")
    z, ends = _inputs(ratios, ends)
    stay, switch = math.log1p(-eta), math.log(eta)
    p = q = -LN2
    out = np.empty_like(z)
    start = 0
    for stop in ends:
        if start:
            p, q = (np.logaddexp(p + stay, q + switch),
                    np.logaddexp(q + stay, p + switch))
        for t in range(start, stop):
            log_mass = np.logaddexp(p, q + z[t])
            out[t] = log_mass
            p -= log_mass
            q += z[t] - log_mass
        start = stop
    return out


def checked_tracker(ratios, ends, eta=1 / 31):
    """Compare token updates to a two-state forward pass over whole answers."""
    z, ends = _inputs(ratios, ends)
    increments = tracker(z, ends, eta)
    starts = np.r_[0, ends[:-1]]
    # These answer odds are in the range of ordinary floating-point arithmetic.
    answer_odds = np.exp(np.add.reduceat(z, starts))
    weight = 0.5
    log_scores = []
    for odds in answer_odds:
        mass = (1 - weight) + weight * odds
        log_scores.append(math.log(mass))
        posterior = weight * odds / mass
        weight = (1 - eta) * posterior + eta * (1 - posterior)
    np.testing.assert_allclose(np.add.reduceat(increments, starts), log_scores,
                               rtol=0, atol=2e-11)
    return increments
