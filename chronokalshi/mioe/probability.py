"""Keep prices, evidence, executable quotes, and fair probabilities distinct."""

import numpy as np


def coherent(reference, bid, ask, possible):
    """Project weighted price evidence onto the bounded event simplex.

    Use fresh quote intervals when jointly feasible. If they conflict, relax
    the intervals and still give quoted mids more weight than trade marks.
    An unobserved bucket receives weak equal-mass regularization.
    """
    reference, bid, ask, possible = map(np.asarray, (reference, bid, ask, possible))
    if not possible.any(axis=1).all():
        raise ValueError("No feasible settlement bucket")
    quoted = np.isfinite(bid) & np.isfinite(ask) & possible
    weight = np.where(quoted, 1 / np.maximum(ask - bid, .02), np.where(np.isfinite(reference), 4., .5))
    estimate = np.where(quoted, (bid + ask) / 2, reference)
    fallback = 1 / possible.sum(axis=1, keepdims=True)
    estimate = np.where(np.isfinite(estimate), estimate.clip(0, 1), fallback)
    # Small probability floor keeps residual models numerically stable.
    floor = possible * 1e-6
    lower = np.maximum(np.where(quoted, bid, 0.), floor)
    upper = np.where(possible, np.where(quoted, np.maximum(ask, floor), 1.), 0.)
    compatible = (lower.sum(axis=1) <= 1.) & (upper.sum(axis=1) >= 1.)
    lower = np.where(compatible[:, None], lower, floor)
    upper = np.where(compatible[:, None], upper, possible)
    lo = np.full((len(reference), 1), -100.)
    hi = np.full((len(reference), 1), 100.)
    for _ in range(44):
        middle = (lo + hi) / 2
        mass = np.clip(estimate - middle / weight, lower, upper)
        too_much = mass.sum(axis=1, keepdims=True) > 1
        lo = np.where(too_much, middle, lo)
        hi = np.where(too_much, hi, middle)
    mass = np.clip(estimate - (lo + hi) / (2 * weight), lower, upper)
    return mass / mass.sum(axis=1, keepdims=True), estimate, compatible


def basket_screen(bid, ask, quote_time, rate, quantity=1, buffer=0.):
    """Return net guaranteed payoff candidates on raw synchronized quotes."""
    return basket_timeline(bid[None, :], ask[None, :], quote_time[None, :],
                           rate, quantity, buffer)[0]


def basket_timeline(bid, ask, quote_time, rate, quantity=1, buffer=0.):
    """Vectorized YES and NO basket screens on the same quote timestamp."""
    from ..conviction.execution import fee

    valid = np.isfinite(bid).all(axis=1) & np.isfinite(ask).all(axis=1) & (
        quote_time == quote_time[:, :1]).all(axis=1)
    prices = np.clip(np.stack([ask, 1 - bid], axis=1) + buffer, 0, 1)
    terminal = quantity * np.array([1, bid.shape[1] - 1])
    net = terminal - (prices * quantity + fee(rate, quantity, prices)).sum(axis=2)
    return np.where(valid[:, None], net, np.nan)
