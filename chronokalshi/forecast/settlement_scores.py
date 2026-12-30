"""Verification of discrete daily high distributions."""

import numpy as np

from .evaluate import INTERVALS


def support(settings):
    return np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 2)


def score(rows, mass, settings, *, fractions=None):
    grid = support(settings)
    actual = rows.actual.to_numpy()
    cdf = mass.cumsum(axis=1)
    truth = actual[:, None] <= grid[:-1]
    mean = mass @ grid
    q50 = grid[(cdf < .5).sum(axis=1).clip(max=len(grid) - 1)]
    result = rows.copy()
    result["crps"] = ((cdf[:, :-1] - truth) ** 2).sum(axis=1)
    result["error"] = q50 - actual
    result["absolute_error"] = abs(q50 - actual)
    result["square_error"] = (mean - actual) ** 2
    result["mean_error"] = mean - actual
    result["median"] = q50
    result["mean"] = mean
    result["std"] = np.sqrt((mass * (grid - mean[:, None]) ** 2).sum(axis=1))
    result["entropy"] = -(mass * np.log(np.where(mass > 0, mass, 1))).sum(axis=1)
    if fractions is not None:
        at = (np.floor(actual + .5).astype(int) - grid[0]).clip(0, len(grid) - 1)
        row = np.arange(len(at))
        result["pit"] = (cdf[row, at] - (1 - fractions) * mass[row, at]).clip(0, 1)
    for level in INTERVALS:
        lo = grid[(cdf < (1 - level) / 2).sum(axis=1).clip(max=len(grid) - 1)]
        hi = grid[(cdf < (1 + level) / 2).sum(axis=1).clip(max=len(grid) - 1)]
        tag = round(level * 100)
        result[f"covered_{tag}"] = (actual >= lo) & (actual <= hi)
        result[f"width_{tag}"] = hi - lo
    return result


