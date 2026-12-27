"""Native temperature quantiles, integer outcomes, and explicit window alignment."""

import numpy as np
import pandas as pd

SUPPORT = np.arange(-100, 161)
QUANTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def quantile_curve(levels, temperatures):
    levels, temperatures = np.asarray(levels, dtype=float), np.asarray(temperatures, dtype=float)
    order = levels.argsort(kind="stable")
    levels, temperatures = levels[order], temperatures[order]
    if (len(levels) < 2 or not np.isfinite(temperatures).all() or not np.isfinite(levels).all()
            or levels[0] < 0 or levels[-1] > 1 or np.any(np.diff(levels) <= 0)
            or np.any(np.diff(temperatures) < 0)):
        raise ValueError("Expected at least two unique, ordered levels and non-crossing native quantiles")
    return np.r_[0, levels, 1], np.r_[temperatures[0], temperatures, temperatures[-1]]


def integer_mass(levels, temperatures, support=SUPPORT):
    """Interpolate between native quantiles and put unobserved tail mass at the endpoints."""
    support = np.asarray(support)
    if not len(support) or not np.all(np.diff(support) == 1):
        raise ValueError("Integer support must be contiguous")
    levels, temp = quantile_curve(levels, temperatures)
    edges = support[:-1] + .5
    right = np.searchsorted(temp, edges, side="left")
    cdf = np.zeros_like(edges)
    cdf[right == len(temp)] = 1
    inside = (right > 0) & (right < len(temp))
    i = right[inside]
    cdf[inside] = levels[i - 1] + ((edges[inside] - temp[i - 1]) / (temp[i] - temp[i - 1])) * (
        levels[i] - levels[i - 1])
    return np.diff(np.r_[0, cdf, 1])


def apply_observed_high(mass, observed, support=SUPPORT):
    """Distribution of max(X, observed) under the stated rounding and observed-floor convention."""
    if not np.isfinite(observed):
        return mass.copy()
    minimum = np.floor(observed + .5)
    index = int(np.searchsorted(support, minimum))
    if index >= len(support):
        raise ValueError("Observed high exceeds probability support")
    shifted = mass.copy()
    shifted[index] += shifted[:index].sum()
    shifted[:index] = 0
    return shifted


def integer_crps(mass, actual, support=SUPPORT):
    """The ordered-outcome CDF loss used in the Crazy 8 integer PMF evaluation."""
    cutoff = support[:-1]
    tails = max(float(support[0] - actual), float(actual - support[-1]), 0.)
    return float(np.square(np.cumsum(mass)[:-1] - (actual <= cutoff)).sum()) + tails


def market_buckets(mass, low, high, support=SUPPORT):
    low, high = np.asarray(low), np.asarray(high)
    if (not len(low) or len(low) != len(high) or not np.isneginf(low[0])
            or not np.isposinf(high[-1]) or np.any(low > high) or np.any(low[1:] != high[:-1] + 1)):
        raise ValueError("Market bounds must partition all integer outcomes")
    membership = (support[:, None] >= low) & (support[:, None] <= high)
    if not np.all(membership.sum(axis=1) == 1):
        raise ValueError("Market buckets overlap or omit an integer outcome")
    return mass @ membership


def window_relation(start, end, climate_start, climate_end):
    if pd.isna(start) or pd.isna(end):
        return "unknown"
    if start == climate_start and end == climate_end:
        return "exact_climate_day"
    if start >= climate_start and end <= climate_end:
        return "within_climate_day"
    if start <= climate_start and end >= climate_end:
        return "covers_climate_day"
    if start < climate_end and end > climate_start:
        return "partial_overlap"
    return "disjoint"


def summarize(group):
    """Expose native percentiles and spread metrics without fitting a calibration model."""
    quantiles = group.loc[group.statistic.eq("quantile")].drop_duplicates("quantile").sort_values("quantile")
    named = {f"p{round(q * 100):02}": v for q, v in zip(quantiles["quantile"].to_numpy(), quantiles.value)}
    values = {}
    for stat in ("mean", "stddev"):
        matching = group.loc[group.statistic.eq(stat), "value"]
        values[stat] = matching.iloc[0] if len(matching) else np.nan
    values.update({f"p{q:02}": named.get(f"p{q:02}", np.nan) for q in QUANTILES})
    for name, high, low in (("iqr", 75, 25), ("p90_p10", 90, 10), ("p95_p05", 95, 5),
                            ("upper_tail", 90, 50), ("lower_tail", 50, 10)):
        values[name] = values[f"p{high:02}"] - values[f"p{low:02}"]
    values["asymmetry"] = values["upper_tail"] - values["lower_tail"]
    values["levels"] = quantiles["quantile"].to_numpy(dtype=float)
    values["temperatures_f"] = quantiles.value.to_numpy(dtype=float)
    values["usable_quantiles"] = len(quantiles) >= 2 and (np.diff(values["temperatures_f"]) >= 0).all()
    return values
