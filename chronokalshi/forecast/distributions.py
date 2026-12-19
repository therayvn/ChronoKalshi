"""Empirical forecast interface in degrees Fahrenheit and integer settlement bins."""

from dataclasses import dataclass

import numpy as np


def constrain(samples, observed, target, slack):
    observed = np.asarray(observed, dtype=float)
    bound = observed[:, None] + (-slack if target == "max" else slack)
    clamp = np.fmax if target == "max" else np.fmin
    return np.where(np.isfinite(samples) & np.isfinite(bound), clamp(samples, bound), samples)


def quantile_samples(quantiles, levels, count):
    """Monotone rearrangement followed by piecewise linear quantile interpolation."""
    probabilities = (np.arange(count) + .5) / count
    corrected = np.sort(np.asarray(quantiles, dtype=float), axis=1)
    return np.stack([np.interp(probabilities, levels, row) for row in corrected])


def settlement_bins(values, low, high):
    # Integer CLI outcomes. End categories retain probability beyond the explicit support.
    return np.clip(np.floor(np.array(values) + .5), low - 1, high + 1).astype(int)


@dataclass(frozen=True)
class Distribution:
    samples: np.ndarray
    low: int
    high: int

    def __post_init__(self):
        values = np.asarray(self.samples, dtype=float)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty vector of finite predictive samples")
        object.__setattr__(self, "samples", np.sort(values))

    @property
    def mean(self):
        return float(self.samples.mean())

    @property
    def median(self):
        return float(np.median(self.samples))

    @property
    def std(self):
        return float(self.samples.std())

    def quantiles(self, levels):
        return np.quantile(self.samples, levels)

    def interval(self, level):
        return self.quantiles([(1 - level) / 2, (1 + level) / 2])

    def cdf(self, values):
        return np.searchsorted(self.samples, values, side="right") / len(self.samples)

    def pmf(self):
        bins, counts = np.unique(settlement_bins(self.samples, self.low, self.high), return_counts=True)
        return bins, counts / len(self.samples)

    def scores(self, actual, levels, random_fraction):
        n = len(self.samples)
        weights = 2 * np.arange(1, n + 1) - n - 1
        crps = np.abs(self.samples - actual).mean() - np.dot(weights, self.samples) / n**2
        outcomes, mass = self.pmf()
        observed = int(settlement_bins(actual, self.low, self.high))
        own_mass = mass[outcomes == observed].sum()
        pit = mass[outcomes < observed].sum() + random_fraction * own_mass
        thresholds = np.arange(self.low - 1, self.high + 1)
        cumulative = np.r_[0., np.cumsum(mass)][np.searchsorted(outcomes, thresholds, side="right")]
        brier = (cumulative - (observed <= thresholds)) ** 2
        diff = actual - self.quantiles(levels)
        pinball = np.maximum(diff * levels, diff * (levels - 1))
        return dict(crps=max(0., crps), log_score=-np.log(max(own_mass, 1e-12)),
                    zero_mass=own_mass == 0., pit=pit, pinball=pinball.mean(), rps=brier.sum(),
                    brier=brier.mean(), entropy=-np.dot(mass, np.log(mass)),
                    lower_tail_mass=mass[outcomes < self.low].sum(),
                    upper_tail_mass=mass[outcomes > self.high].sum())


def empirical_pool(values, count):
    return np.quantile(np.asarray(values, dtype=float), (np.arange(count) + .5) / count)
