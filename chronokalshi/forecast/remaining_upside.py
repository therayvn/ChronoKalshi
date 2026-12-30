"""Targets, reconstruction, and validation-only calibration for daily highs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..temperature import HIGH_COLUMNS, floor_argument
from .distributions import quantile_samples, settlement_bins

OBJECTIVES = ("direct", "residual", "latest", "high")
UPSIDE = ("latest", "high")


def offsets(frame, objective, sources=()):
    """Temperature to add to the model output before imposing the observed floor."""
    if objective == "latest":
        return frame["KNYC__temp_f"].to_numpy(dtype=float)
    if objective == "high":
        return frame.observed_extreme.to_numpy(dtype=float)
    if objective == "residual":
        return frame[[f"raw_{source}" for source in sources]].mean(axis=1, skipna=False).to_numpy()
    if objective == "direct":
        return np.zeros(len(frame))
    raise ValueError(f"Unknown remaining-upside objective: {objective}")


def targets(frame, objective, sources=()):
    """Exact labeled differences. Missing anchors stay missing, and discrepancies remain visible."""
    return frame.actual.to_numpy(dtype=float) - offsets(frame, objective, sources)


def reconstruct(draws, frame, objective, sources=(), *, positive=False, conditioned=True):
    """Add the anchor and enforce the physical floor before settlement rounding."""
    high = frame.observed_extreme.to_numpy(dtype=float)
    daily_high = np.asarray(draws) + offsets(frame, objective, sources)[:, None]
    if not conditioned:
        return daily_high
    # Exceedance is an event on the whole-Fahrenheit settlement grid.
    floor = np.floor(high) + .5 if positive else floor_argument(frame, "max")
    return np.where(np.isfinite(floor[:, None]), np.maximum(daily_high, floor[:, None]), daily_high)


def integrate_high_uncertainty(draws, frame):
    """Mix PMFs across compatible integer station highs with equal prior weights."""
    low = frame[HIGH_COLUMNS[1]].to_numpy(dtype=float)
    high = frame[HIGH_COLUMNS[2]].to_numpy(dtype=float)
    # Verified Celsius reports span at most two Fahrenheit integers.
    if ((high - low) > 1).any():
        raise ValueError("Expected an ASOS integer range of at most one degree Fahrenheit")
    return np.concatenate([np.fmax(draws, low[:, None]), np.fmax(draws, high[:, None])], axis=1)


@dataclass(frozen=True)
class Forecast:
    draws: np.ndarray
    weights: np.ndarray

    @classmethod
    def uniform(cls, draws):
        values = np.sort(np.asarray(draws, dtype=float), axis=1)
        return cls(values, np.full(values.shape, 1 / values.shape[1]))

    @classmethod
    def hurdle(cls, conditional, high, p_exceed, nonexceed=None):
        conditional = np.sort(conditional, axis=1)
        nonexceed = high[:, None] if nonexceed is None else np.sort(nonexceed, axis=1)
        draws = np.column_stack([nonexceed, conditional])
        if not (conditional > high[:, None]).all():
            raise ValueError("Hurdle conditional draws must exceed the observed high")
        weights = np.column_stack([np.broadcast_to((1 - p_exceed[:, None]) / nonexceed.shape[1], nonexceed.shape), np.broadcast_to(
            p_exceed[:, None] / conditional.shape[1], conditional.shape)])
        return cls(draws, weights)

    def mass(self, settings):
        low, high = settings["outcome_min"], settings["outcome_max"]
        bins = settlement_bins(self.draws, low, high) - low + 1
        mass = np.zeros((len(self.draws), high - low + 3))
        np.add.at(mass, (np.arange(len(self.draws))[:, None], bins), self.weights)
        return mass

    def exceed(self, high):
        return (self.weights * (self.draws > np.asarray(high)[:, None])).sum(axis=1)

    def integrate_bounds(self, rows):
        draws = integrate_high_uncertainty(self.draws, rows)
        weights = np.concatenate([self.weights, self.weights], axis=1) / 2
        order = np.argsort(draws, axis=1, kind="stable")
        return Forecast(np.take_along_axis(draws, order, axis=1), np.take_along_axis(weights, order, axis=1))


def from_quantiles(q, rows, objective, sources, settings):
    draws = reconstruct(quantile_samples(q, settings["quantiles"], settings["samples"]), rows, objective, sources)
    return Forecast.uniform(with_uncertainty(draws, rows, settings))


def with_uncertainty(draws, rows, settings):
    if settings.get("integrate_running_high_uncertainty") and HIGH_COLUMNS[2] in rows:
        return integrate_high_uncertainty(draws, rows)
    return draws


def settlement_bucket_probabilities(mass, outcomes, lower, upper):
    """Convert integer settlement PMFs to the ordered, inclusive contract ranges."""
    grid = np.asarray(outcomes)
    low, high = np.asarray(lower), np.asarray(upper)
    membership = (grid[:, None] >= low) & (grid[:, None] <= high)
    if not (membership.sum(axis=1) == 1).all():
        raise ValueError("Kalshi bucket ranges must partition the supplied settlement support")
    return np.asarray(mass) @ membership


def calibration_keys(rows):
    return pd.DataFrame({"stage": rows.stage.to_numpy(), "lead": rows.minutes_left.to_numpy() // 180})


def fit_calibration(forecast, rows, seed):
    """Estimate the PIT CDF on held-out validation dates, including modeled point masses."""
    y = rows.actual.to_numpy()[:, None]
    left = (forecast.weights * (forecast.draws < y)).sum(axis=1)
    right = (forecast.weights * (forecast.draws <= y)).sum(axis=1)
    # The rounding cell is the verification outcome. An impossible settlement remains extreme.
    low_cell = (forecast.weights * (forecast.draws < y - .5)).sum(axis=1)
    high_cell = (forecast.weights * (forecast.draws < y + .5)).sum(axis=1)
    tied = high_cell > low_cell
    pit = np.where(tied, low_cell, left) + np.random.default_rng(seed).random(len(y)) * np.where(
        tied, high_cell - low_cell, right - left)
    keys = calibration_keys(rows).assign(day=rows.day.to_numpy(), pit=pit)
    grid = np.linspace(0, 1, 101)

    def mapping(values, parent):
        ranks = np.searchsorted(np.sort(values), grid, side="right")
        blend = (ranks + 80 * parent) / (len(values) + 80)
        blend[0], blend[-1] = 0., 1.
        return .98 * blend + .02 * grid

    pooled = mapping(pit, grid)
    stage = {key: mapping(g.pit, pooled) for key, g in keys.groupby("stage") if g.day.nunique() >= 10}
    lead = {key: mapping(g.pit, stage.get(key[0], pooled))
            for key, g in keys.groupby(["stage", "lead"]) if g.day.nunique() >= 15}
    return grid, pooled, stage, lead


def calibrate(forecast, rows, fitted):
    grid, pooled, stage, lead = fitted
    cumulative = forecast.weights.cumsum(axis=1)
    cumulative[:, -1] = 1.
    mapped = np.empty_like(cumulative)
    for key, ids in calibration_keys(rows).groupby(["stage", "lead"]).indices.items():
        mapped[ids] = np.interp(cumulative[ids], grid, lead.get(key, stage.get(key[0], pooled)))
    return Forecast(forecast.draws, np.diff(mapped, axis=1, prepend=0.))
