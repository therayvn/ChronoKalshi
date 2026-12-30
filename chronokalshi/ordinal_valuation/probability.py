"""Settlement support, ordinal projection, simplex construction and valuation."""

from dataclasses import dataclass
import logging

import numpy as np
from scipy.optimize import isotonic_regression

from ..forecast.distributions import settlement_bins
from ..temperature import asos_fahrenheit

LOG = logging.getLogger(__name__)


def integer_support(grid):
    original = np.asarray(grid)
    if (original.ndim != 1 or len(original) < 2 or not np.isfinite(original).all()
            or not np.equal(original, np.rint(original)).all() or not (np.diff(original) == 1).all()):
        raise ValueError("Settlement support must be a consecutive integer Fahrenheit grid")
    return original.astype(int)


def valid_mass(mass):
    return np.isfinite(mass).all(axis=1) & (mass >= 0).all(axis=1) & (mass.sum(axis=1) > 0)


def survival(mass):
    """The columns are P(T >= k) at grid[1:]; P(T >= grid[0]) is implicitly one."""
    return np.cumsum(np.asarray(mass)[:, :0:-1], axis=1)[:, ::-1].clip(0, 1)


def from_survival(curves):
    padded = np.pad(curves, ((0, 0), (1, 1)), constant_values=(1., 0.))
    return -np.diff(padded, axis=1)


class MonotonicSurvivalProjection:
    @staticmethod
    def violations(curves):
        increments = -from_survival(curves)
        violations = np.maximum(increments, 0)
        return violations.sum(axis=1), (violations > 1e-8).sum(axis=1), violations.max(axis=1)

    @staticmethod
    def transform(curves, weights=None):
        """Weighted least-squares projection onto the non-increasing unit interval."""
        curves = np.asarray(curves, dtype=float)
        if weights is not None:
            weights = np.broadcast_to(weights, curves.shape)
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("Isotonic weights must be finite and positive")
        result = curves.copy()
        usable = np.isfinite(curves).all(axis=1)
        for i in np.flatnonzero(usable & (np.diff(curves, axis=1) > 0).any(axis=1)):
            result[i] = isotonic_regression(curves[i], weights=None if weights is None else weights[i],
                                            increasing=False).x
        result[usable] = result[usable].clip(0, 1)
        return result


@dataclass(frozen=True)
class BucketLadder:
    """Sorted inclusive integer ranges, including both unbounded tails."""

    low: np.ndarray
    high: np.ndarray
    tickers: tuple = ()

    def membership(self, grid):
        grid = integer_support(grid)
        low, high = np.asarray(self.low, float), np.asarray(self.high, float)
        if (low.ndim != 1 or low.shape != high.shape or len(low) < 2
                or not np.isneginf(low[0]) or not np.isposinf(high[-1])
                or not np.all(low <= high) or not np.array_equal(low[1:], high[:-1] + 1)
                or not np.isfinite(low[1:]).all() or not np.equal(low[1:], np.rint(low[1:])).all()
                or self.tickers and len(self.tickers) != len(low)):
            raise ValueError("Buckets must form an exhaustive, nonoverlapping integer ladder")
        return (grid[:, None] >= low) & (grid[:, None] <= high)


@dataclass(frozen=True)
class SettlementOperator:
    """Map to official Fahrenheit cells and distinguish estimated and confirmed floors."""

    grid: np.ndarray
    evidence_weight: float = 0.

    def __post_init__(self):
        object.__setattr__(self, "grid", integer_support(self.grid))
        if not 0 <= self.evidence_weight <= 1:
            raise ValueError("evidence_weight must be in [0, 1]")

    @staticmethod
    def celsius_evidence(value, precision, *, negative_zero=False):
        return asos_fahrenheit(value, precision, negative_zero=negative_zero)

    def from_draws(self, values, weights=None, *, celsius=False):
        """Bin latent draws once, keeping low/high overflow at their support endpoints."""
        values = np.atleast_2d(np.asarray(values, float))
        if not np.isfinite(values).all() or values.shape[1] == 0:
            raise ValueError("Settlement draws must be finite and nonempty")
        if celsius:
            values = values * 1.8 + 32
        values = settlement_bins(values, self.grid[0] + 1, self.grid[-1] - 1)
        weights = np.ones(values.shape) if weights is None else np.broadcast_to(weights, values.shape)
        if not valid_mass(weights).all():
            raise ValueError("Settlement draw weights must be valid")
        mass = np.zeros((len(values), len(self.grid)))
        np.add.at(mass, (np.arange(len(values))[:, None], values - self.grid[0]), weights)
        return mass / mass.sum(axis=1, keepdims=True)

    def apply(self, mass, fundamental, *, estimated_low=np.nan, estimated_high=np.nan, confirmed_floor=np.nan):
        """Partially pool below-observation mass into compatible cells; mask only confirmed bounds."""
        mass, fundamental = np.asarray(mass, float), np.asarray(fundamental, float)
        if mass.ndim != 2 or mass.shape != fundamental.shape or mass.shape[1] != len(self.grid):
            raise ValueError("Settlement PMFs must share a two-dimensional integer support")
        floor = np.broadcast_to(confirmed_floor, (len(mass),))
        low = np.broadcast_to(estimated_low, (len(mass),))
        high = np.broadcast_to(estimated_high, (len(mass),))
        if (floor > self.grid[-1]).any():
            raise ValueError("Confirmed floor exceeds the settlement support")
        feasible = ~(self.grid[None, :] < floor[:, None])
        fallback = np.where(feasible, fundamental, 0.)
        if not valid_mass(fundamental).all() or not valid_mass(fallback).all():
            raise ValueError("Fundamental fallback has no valid feasible distribution")
        good = valid_mass(mass)
        result = np.where(feasible, mass, 0.)
        good &= valid_mass(result)
        if (~good).any():
            LOG.warning("Used feasible fundamental distribution for %d invalid PMFs", (~good).sum())
            result[~good] = fallback[~good]
        if self.evidence_weight:
            adjusted = np.zeros_like(result)
            # A two-cell ASOS observation is soft evidence about sampled station maxima.
            for bound in (low, high):
                usable = np.isfinite(bound) & (bound == np.rint(bound)) & (bound >= self.grid[0]) & (bound <= self.grid[-1])
                below = usable[:, None] & (self.grid < bound[:, None])
                moved = np.where(below, result, 0.).sum(axis=1)
                adjusted += np.where(below, 0., result)
                at = np.where(usable, bound - self.grid[0], 0).astype(int)
                adjusted[np.arange(len(result)), at] += moved
            result = (1 - self.evidence_weight) * result + self.evidence_weight * adjusted / 2
        return result / result.sum(axis=1, keepdims=True)


class BucketValuationEngine:
    def __init__(self, settlement):
        self.settlement = settlement

    def bucket_probabilities(self, mass, ladder):
        mass = np.asarray(mass)
        if (mass.ndim != 2 or mass.shape[1] != len(self.settlement.grid) or not valid_mass(mass).all()
                or not np.allclose(mass.sum(axis=1), 1., atol=1e-6)):
            raise ValueError("Bucket valuation requires normalized settlement PMFs")
        return mass @ ladder.membership(self.settlement.grid)

    def from_curves(self, curves, fundamental, ladder, **evidence):
        projected = MonotonicSurvivalProjection.transform(curves)
        mass = self.settlement.apply(from_survival(projected), fundamental, **evidence)
        return mass, self.bucket_probabilities(mass, ladder)


class DistributionBlender:
    """Convex pooling on a common settlement support, with optional clock-dependent weights."""

    def __init__(self, weight=0.):
        self.weight = weight

    def transform(self, fundamental, ordinal, clock=None):
        weight = self.weight
        if isinstance(weight, dict):
            if clock is None:
                raise ValueError("Clock groups are required for conditional blend weights")
            weight = np.array([weight.get(group, weight["global"]) for group in clock])
        weight = np.broadcast_to(weight, (len(fundamental),))[:, None]
        if ((weight < 0) | (weight > 1) | ~np.isfinite(weight)).any():
            raise ValueError("Blend weights must lie in [0, 1]")
        return (1 - weight) * fundamental + weight * ordinal
