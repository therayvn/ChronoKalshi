"""Temperature PMFs, official bucket partitions, and ASOS evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr, ndtri

from ..forecast.distributions import quantile_samples, settlement_bins
from ..temperature import HIGH_COLUMNS


def normalize(mass):
    mass = np.asarray(mass, dtype=float)
    totals = mass.sum(axis=-1, keepdims=True)
    if not np.isfinite(mass).all() or (mass < -1e-9).any() or (totals <= 0).any():
        raise ValueError("Expected finite, nonnegative probability mass in every forecast")
    return np.maximum(mass, 0) / np.maximum(mass, 0).sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Settlement:
    grid: np.ndarray

    def __post_init__(self):
        if len(self.grid) < 3 or not np.all(self.grid == np.arange(self.grid[0], self.grid[-1] + 1)):
            raise ValueError("Expected a contiguous integer grid with two overflow cells")

    @property
    def edges(self):
        return self.grid[:-1] + .5

    def from_cdf(self, cdf):
        cdf = np.asarray(cdf)
        if cdf.shape[-1] != len(self.edges):
            raise ValueError("CDF width differs from settlement grid")
        return normalize(np.diff(cdf, axis=-1, prepend=0., append=1.))

    def from_draws(self, draws, weights=None):
        draws = np.asarray(draws, dtype=float)
        if draws.ndim != 2 or draws.shape[1] == 0 or not np.isfinite(draws).all():
            raise ValueError("Expected finite issue-by-draw samples")
        values = settlement_bins(draws, self.grid[0] + 1, self.grid[-1] - 1) - self.grid[0]
        mass = np.zeros((len(values), len(self.grid)))
        probability = 1. if weights is None else np.broadcast_to(weights, values.shape)
        if not np.isfinite(probability).all() or np.any(np.asarray(probability) < 0):
            raise ValueError("Empirical draw weights must be finite and nonnegative")
        np.add.at(mass, (np.arange(len(values))[:, None], values), probability)
        return normalize(mass)

    def evidence(self, mass, rows, *, weight=.85, confirmed_floor=None):
        """Pool across the repository's two ASOS-compatible highs with soft weight.

        A sampled station high can disagree with the official label, even for a
        uniquely decoded Celsius report. Only a separately confirmed floor masks.
        """
        if not 0 <= weight <= 1:
            raise ValueError("Evidence weight must be in [0, 1]")
        mass = normalize(mass)
        if mass.shape != (len(rows), len(self.grid)):
            raise ValueError("ASOS evidence and PMF rows must align")
        pooled = np.zeros_like(mass)
        bounds = rows.loc[:, list(HIGH_COLUMNS[1:3])].to_numpy()
        for bound in bounds.T:
            usable = np.isfinite(bound) & (bound == np.floor(bound)) & (bound >= self.grid[0]) & (bound <= self.grid[-1])
            below = usable[:, None] & (self.grid < bound[:, None])
            pooled += np.where(below, 0, mass)
            index = np.where(usable, bound - self.grid[0], 0).astype(int)
            pooled[np.arange(len(mass)), index] += np.where(below, mass, 0).sum(axis=1)
        result = (1 - weight) * mass + weight * pooled / 2
        if confirmed_floor is not None:
            floor = np.broadcast_to(confirmed_floor, (len(mass),))
            if (floor > self.grid[-1]).any():
                raise ValueError("Confirmed floor lies above support")
            below = self.grid < floor[:, None]
            index = np.searchsorted(self.grid, np.where(np.isfinite(floor), floor, self.grid[0]))
            moved = np.where(below, result, 0).sum(axis=1)
            result = np.where(below, 0, result)
            result[np.arange(len(result)), index] += moved
        return normalize(result)

    def quantile_reconstruction(self, quantiles, levels, method, residuals=None):
        q = np.sort(np.asarray(quantiles, float), axis=1)
        levels = np.asarray(levels)
        probability = (np.arange(401) + .5) / 401
        if method == "linear":
            return self.from_draws(quantile_samples(q, levels, 401))
        if method == "cubic":
            draws = PchipInterpolator(levels, q, axis=1)(probability.clip(levels[0], levels[-1]))
            return self.from_draws(draws)
        if method == "gaussian":
            z = ndtri(levels)
            scale = ((q - q.mean(axis=1, keepdims=True)) @ (z - z.mean()) / ((z - z.mean()) ** 2).sum()).clip(.25)
            return self.from_cdf(ndtr((self.edges - (q.mean(axis=1) - scale * z.mean())[:, None]) / scale[:, None]))
        if method == "discrete":
            weights = np.diff(np.r_[0., (levels[1:] + levels[:-1]) / 2, 1.])
            return self.from_draws(q, weights)
        if method not in ("cdf", "empirical_tails"):
            raise ValueError(f"Unknown reconstruction method {method}")
        cdf = np.empty((len(q), len(self.edges)))
        for i, values in enumerate(q):
            # At ties the inverse quantile has an atom. Interpolate from the
            # last probability at the left knot to the first at the right knot.
            support, first, counts = np.unique(values, return_index=True, return_counts=True)
            left, right = levels[first], levels[first + counts - 1]
            lower = np.searchsorted(support, self.edges, side="left") - 1
            a, b = lower.clip(0), (lower + 1).clip(max=len(support) - 1)
            width = support[b] - support[a]
            fraction = np.divide(self.edges - support[a], width, out=np.zeros_like(self.edges), where=width > 0)
            cdf[i] = right[a] + fraction * (left[b] - right[a])
            cdf[i, self.edges <= support[0]] = 0
            cdf[i, self.edges > support[-1]] = 1
            if method == "empirical_tails":
                lo, hi = residuals
                below = self.edges <= support[0]
                above = self.edges > support[-1]
                cdf[i, below] = levels[0] * np.searchsorted(lo, self.edges[below] - support[0]) / len(lo)
                cdf[i, above] = levels[-1] + (1 - levels[-1]) * np.searchsorted(
                    hi, self.edges[above] - support[-1]) / len(hi)
        return self.from_cdf(cdf)


def hurdle(low, high, p_up):
    p = np.asarray(p_up, dtype=float)
    if p.shape != (len(low),) or np.shape(low) != np.shape(high) or not np.isfinite(p).all() or (
            (p < 0) | (p > 1)).any():
        raise ValueError("Hurdle branches and occurrence probabilities must align")
    return normalize(low * (1 - p[:, None]) + high * p[:, None])


def bucket_membership(grid, lower, upper):
    inside = (grid[:, None] >= lower) & (grid[:, None] <= upper)
    if not np.all(inside.sum(axis=1) == 1) or not inside.any(axis=0).all():
        raise ValueError("Contracts must partition the entire settlement support")
    return inside
