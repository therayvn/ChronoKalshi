"""Issue-time and threshold-relative predictors with explicit feature groups."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import entr

from ..temperature import HIGH_COLUMNS
from .probability import integer_support, survival

WEATHER = {
    "running_high": ("KNYC__temp_f", "running_high_observed_f", "observed_extreme",
                     "KNYC__deficit", "KNYC__hours_since_peak", "KNYC__temp_age"),
    "intraday": ("minutes_left", "local_day_offset", "solar_elevation", "daylight_left", "hours_to_sunset",
                 "clear_sky_solar_proxy", "season_sin", "season_cos"),
    "mesonet": ("KNYC__temp_change_15", "KNYC__temp_change_60", "KNYC__temp_acceleration_60",
                "KNYC__wind_u", "KNYC__wind_v", "KNYC__wind_kt", "KNYC__cloud", "KNYC__temp_gradient",
                "KNYC__advection_minutes", "KNYC__upwind_temperature", "KNYC__propagation_60", "network_coverage"),
    "nwp_disagreement": ("raw_hrrr", "raw_nbm", "nwp__hrrr__KNYC_remain_temperature_high",
                         "nwp__nbm__KNYC_remain_temperature_high", "nwp__hrrr__KNYC_remain_rise_from_high",
                         "nwp__nbm__KNYC_remain_rise_from_high", "nwp__hrrr__KNYC_remain_cloud_cover_mean",
                         "nwp__hrrr__KNYC_remain_shortwave_radiation_mean"),
    "rounding": (*HIGH_COLUMNS[1:3], HIGH_COLUMNS[4]),
}
QUANTILES = (.01, .025, .05, .10, .25, .50, .75, .90, .95, .975, .99)
CONSTRAINED = {"k_minus_mean": -1, "k_minus_median": -1, "k_standardized": -1,
               "k_minus_high": -1, "k_minus_station_temp": -1, "k_minus_nwp_max": -1,
               "backbone_exceedance": 1, "market_exceedance": 1}


def input_columns(schema):
    expected = {name for fields in WEATHER.values() for name in fields}
    return [name for name in schema if name in expected or name.endswith("__temp_f")]


def clock_groups(hours):
    return np.asarray(pd.cut(hours, [-1, 5, 11, 17, 23],
                             labels=["overnight", "morning", "afternoon", "evening"]).astype(str))


def read_feature(rows, name):
    if name in rows:
        return rows[name].to_numpy(dtype=float, na_value=np.nan)
    return np.full(len(rows), np.nan)


@dataclass
class ThresholdDesign:
    values: np.ndarray
    names: tuple
    groups: dict
    active: np.ndarray
    base: np.ndarray

    def select(self, group=None):
        if group is None:
            return self.values, self.names
        keep = np.array([self.groups[name] != group for name in self.names])
        return self.values[..., keep], tuple(np.asarray(self.names)[keep])

    def expand(self, prediction):
        result = self.base.copy()
        np.put_along_axis(result, self.active, prediction, axis=1)
        return result

    def threshold_targets(self, actual, grid):
        return np.asarray(actual)[:, None] >= grid[1:][self.active]


class ThresholdFeatureBuilder:
    def __init__(self, grid, radius=18):
        self.grid = integer_support(grid)
        if radius < 1:
            raise ValueError("Threshold radius must be positive")
        self.radius = radius

    def transform(self, rows, mass, *, quantiles=None, market=None, market_context=None):
        grid = self.grid
        mass = np.asarray(mass, dtype=float)
        full_survival = survival(mass)
        cumulative = mass.cumsum(axis=1)
        from_pmf = grid[np.column_stack([(cumulative < q).sum(axis=1) for q in QUANTILES]).clip(max=len(grid) - 1)]
        quantiles = from_pmf if quantiles is None else np.where(np.isfinite(quantiles), quantiles, from_pmf)
        median = from_pmf[:, 5]
        mean = mass @ grid
        centered = grid - mean[:, None]
        sd = np.sqrt((mass * centered**2).sum(axis=1))
        standardized = centered / sd.clip(.25)[:, None]
        high = read_feature(rows, "observed_extreme")
        station_temp = read_feature(rows, "KNYC__temp_f")
        nwp_max = np.fmax(read_feature(rows, "nwp__hrrr__KNYC_remain_temperature_high"),
                          read_feature(rows, "nwp__nbm__KNYC_remain_temperature_high"))
        width = min(2 * self.radius + 1, len(grid) - 1)
        start = (median - grid[1] - self.radius).clip(0, len(grid) - 1 - width)
        active = start[:, None] + np.arange(width)
        thresholds = grid[1:][active]
        local_survival = np.take_along_axis(full_survival, active, axis=1)
        fields, groups = {}, {}

        def add(group, **columns):
            for name, column in columns.items():
                val = np.asarray(column)
                fields[name] = np.broadcast_to(val[:, None] if val.ndim == 1 else val, active.shape)
                groups[name] = group

        add("fundamental", pmf_mean=mean, pmf_median=median, pmf_sd=sd,
            pmf_iqr=quantiles[:, 6] - quantiles[:, 4], pmf_80_range=quantiles[:, 7] - quantiles[:, 3],
            pmf_skew=(mass * standardized**3).sum(axis=1), pmf_kurtosis=(mass * standardized**4).sum(axis=1),
            pmf_entropy=entr(mass).sum(axis=1),
            **{f"quantile_{q:g}": quantiles[:, i] for i, q in enumerate(QUANTILES)})
        add("threshold", k_minus_mean=thresholds - mean[:, None], k_minus_median=thresholds - median[:, None],
            k_standardized=(thresholds - mean[:, None]) / sd.clip(.25)[:, None], backbone_exceedance=local_survival)
        add("running_high", k_minus_high=thresholds - high[:, None], predicted_upside=mean - high,
            no_additional_upside=np.where(np.isfinite(high), (mass * (grid <= high[:, None])).sum(axis=1), np.nan))
        add("mesonet", k_minus_station_temp=thresholds - station_temp[:, None])
        add("nwp_disagreement", k_minus_nwp_max=thresholds - nwp_max[:, None])
        for half_width in (.5, 1., 2.):
            left = np.ceil(thresholds - half_width).astype(int) - grid[0] - 1
            right = np.floor(thresholds + half_width).astype(int) - grid[0]
            padded = np.pad(cumulative, ((0, 0), (1, 0)))
            near = np.take_along_axis(padded, (right + 1).clip(0, len(grid)), axis=1)
            near -= np.take_along_axis(padded, (left + 1).clip(0, len(grid)), axis=1)
            add("threshold", **{f"mass_within_{half_width:g}f": near})
        # Centered CDF slope and settlement-cell density around the half-degree cut.
        add("threshold", cut_density=np.take_along_axis(mass[:, 1:], active, axis=1),
            local_cdf_slope=.5 * np.take_along_axis(mass[:, :-1] + mass[:, 1:], active, axis=1))
        for group, columns in WEATHER.items():
            add(group, **{name: read_feature(rows, name) for name in columns})
        hour = rows.issue_at.dt.tz_convert("America/New_York").dt.hour.to_numpy()
        add("intraday", eastern_hour_sin=np.sin(hour * np.pi / 12), eastern_hour_cos=np.cos(hour * np.pi / 12))
        surrounding = rows[[name for name in rows if name.endswith("__temp_f") and not name.startswith("KNYC__")]]
        add("mesonet", regional_sd=surrounding.std(axis=1).to_numpy(),
            regional_range=(surrounding.max(axis=1) - surrounding.min(axis=1)).to_numpy())
        add("nwp_disagreement", hrrr_nbm_disagreement=read_feature(rows, "raw_hrrr") - read_feature(rows, "raw_nbm"))
        if market is not None:
            implied = np.take_along_axis(survival(market), active, axis=1)
            market_mean = market @ grid
            add("market", market_exceedance=implied, market_vs_backbone=implied - local_survival,
                market_mean=market_mean, market_variance=(market * (grid - market_mean[:, None])**2).sum(axis=1),
                market_entropy=entr(market).sum(axis=1), **(market_context or {}))
        return ThresholdDesign(np.stack(list(fields.values()), axis=2).astype("float32"),
                               tuple(fields), groups, active, full_survival)
