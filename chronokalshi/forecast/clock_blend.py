"""Two-model settlement PMF pooling with a validation-fitted Eastern-time handoff."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from .blending import day_weights, fit_pool


@dataclass(frozen=True)
class ClockBlend:
    """Static GNN weight ramps over four hours around the Eastern-time midpoint."""

    midpoint: float
    early_gnn: float
    late_gnn: float

    def gnn_weight(self, slot):
        fraction = np.clip((np.asarray(slot) - self.midpoint + 2) / 4, 0, 1)
        return self.early_gnn + fraction * (self.late_gnn - self.early_gnn)


def pool_pair(xgboost, static_gnn, gnn_weight):
    """Mix aligned PMFs. An all-zero row signals a missing forecast."""
    have_xgb = xgboost.any(axis=1)
    have_gnn = static_gnn.any(axis=1)
    weight = np.where(have_gnn, np.where(have_xgb, gnn_weight, 1.), 0.)
    return xgboost * (1 - weight[:, None]) + static_gnn * weight[:, None]


def fit_clock_blend(rows, xgboost, static_gnn, grid):
    """Fit ramp and constant weights on paired blend-validation rows only."""
    if rows.empty or not rows.validation_role.eq("blend_fit").all() or not rows.split.eq("validation").all():
        raise ValueError("Clock blend fitting requires the benchmark's blend-validation rows")
    paired = xgboost.any(axis=1) & static_gnn.any(axis=1) & rows.actual.notna().to_numpy()
    if not paired.any():
        raise ValueError("The two models share no labeled blend-validation issues")

    fit = rows.loc[paired]
    xgb_cdf = xgboost[paired].cumsum(axis=1, dtype=float)[:, :-1]
    gnn_cdf = static_gnn[paired].cumsum(axis=1, dtype=float)[:, :-1]
    truth = fit.actual.to_numpy()[:, None] <= grid[:-1]
    dates = fit.day.to_numpy()
    constant = fit_pool(np.stack([xgb_cdf, gnn_cdf], axis=1), truth, dates, np.array([.5, .5]), 0.)[1]
    weights = day_weights(dates)

    # CRPS is quadratic in the GNN weight because the mixture CDF is affine in it.
    error = xgb_cdf - truth
    shift = gnn_cdf - xgb_cdf
    base = weights @ np.square(error).sum(axis=1)
    linear = weights * 2 * (error * shift).sum(axis=1)
    quadratic = weights * np.square(shift).sum(axis=1)
    results = []
    for midpoint, early, late in product(range(8, 17, 2), (0., .25), (.75, 1.)):
        ramp = ClockBlend(midpoint, early, late)
        gnn = ramp.gnn_weight(fit.slot)
        results.append(dict(midpoint=midpoint, early_gnn=early, late_gnn=late,
                            crps=base + linear @ gnn + quadratic @ np.square(gnn)))
    search = pd.DataFrame(results).sort_values("crps", kind="stable", ignore_index=True)
    best = search.iloc[0]
    return ClockBlend(best.midpoint, best.early_gnn, best.late_gnn), float(constant), search
