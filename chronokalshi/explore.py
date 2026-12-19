"""Statistics used by the historical exploration notebook."""

import numpy as np
import pandas as pd

from .features import exact_observations, weather_day


def observed_panel(rows, station_ids, start, stop, minutes, field="temp_f"):
    step = f"{minutes}min"
    axis = pd.date_range(start.ceil(step), stop, freq=step, inclusive="left")
    input_field = "station_pressure_inhg" if field == "pressure_hpa" else field
    columns = ["station", "source", "observed_at", "received_at", "record_id", input_field]
    slim = rows.reindex(columns=columns)
    data = {}
    for station in station_ids:
        source = exact_observations(slim, station, research_event_time=True)
        series = source[field].dropna() if field in source else pd.Series(dtype=float)
        if series.empty:
            data[station] = pd.Series(index=axis, dtype=float)
        else:
            data[station] = series.groupby(series.index.ceil(step)).last().reindex(axis)
    return pd.DataFrame(data, index=axis)


def anomalies(panel):
    local = panel.index.tz_convert("America/New_York")
    # The exploratory climatology pools day-of-year bands and hours within the analysis window.
    return panel - panel.groupby([((local.dayofyear - 1) // 15), local.hour]).transform("mean")


def correlations(panel, target="KNYC", minimum=30):
    return panel.corr(min_periods=minimum)[target].drop(target)


def lead_lag(panel, minutes, maximum_minutes=180, target="KNYC"):
    rows = []
    center = panel[target].to_numpy(dtype=float)
    for station in panel.columns.drop(target):
        neighbor = panel[station].to_numpy(dtype=float)
        for lag in range(-maximum_minutes // minutes, maximum_minutes // minutes + 1):
            if lag > 0:
                left, right = neighbor[:-lag], center[lag:]
            elif lag < 0:
                left, right = neighbor[-lag:], center[:lag]
            else:
                left, right = neighbor, center
            paired = np.isfinite(left) & np.isfinite(right)
            count = paired.sum()
            rho = np.nan
            if count >= 30:
                x, y = left[paired], right[paired]
                x, y = x - x.mean(), y - y.mean()
                norm = np.sqrt((x*x).sum() * (y*y).sum())
                if norm > 0:
                    rho = (x*y).sum() / norm
            rows.append((station, lag * minutes, count, rho))
    return pd.DataFrame(rows, columns=["station", "lead_minutes", "pairs", "correlation"])


def conditional_associations(tendencies, temp_anomalies, minutes, target="KNYC"):
    """Partial correlations conditioned on current and prior observed KNYC tendencies."""
    rows = []
    for horizon in [15, 30, 60, 120]:
        if horizon % minutes:
            continue
        ahead = temp_anomalies[target].shift(-horizon // minutes) - temp_anomalies[target]
        current = tendencies[target]
        past = current.shift(max(1, 60 // minutes))
        for station in tendencies.columns.drop(target):
            joint = pd.concat([tendencies[station], ahead, current, past, temp_anomalies[target]], axis=1).dropna()
            joint.columns = ["neighbor", "future_change", "own_tendency", "older_tendency", "own_anomaly"]
            if len(joint) < 50:
                continue
            raw = joint.corr().iloc[0, 1]
            precision = np.linalg.pinv(joint.cov().to_numpy())
            denominator = precision[0, 0] * precision[1, 1]
            partial = -precision[0, 1] / np.sqrt(denominator) if denominator > 0 else np.nan
            rows.append((station, horizon, len(joint), raw, partial))
    return pd.DataFrame(rows, columns=["station", "horizon_minutes", "pairs", "correlation", "partial_correlation"])


def regimes(temp, wind_deg, wind_speed, pressure, low_cloud, coast, inland):
    """Return scores for interpretable surface-observation regime screens."""
    target = temp["KNYC"]
    local = target.index.tz_convert("America/New_York")
    warm = pd.Series(local.month.isin([5, 6, 7, 8, 9]), index=target.index)
    hour = pd.Series(local.hour, index=target.index)
    delta = temp.diff(3)
    regional = delta.median(axis=1).where(delta.count(axis=1) >= 4)
    onshore = wind_deg[coast].ge(75) & wind_deg[coast].le(200) & wind_speed[coast].ge(5)
    coastal_wind = onshore.sum(axis=1)
    differential = temp[inland].mean(axis=1) - temp[coast].mean(axis=1)
    pressure_change = pressure.diff(3).median(axis=1)
    target_wind = wind_speed["KNYC"]
    night = hour.ge(22) | hour.le(6)
    calm = target_wind.le(6)
    cloud_fraction = low_cloud[coast].mean(axis=1)
    scores = {
        "Sea breeze": (differential + coastal_wind).where(
            warm & hour.between(12, 20) & coastal_wind.ge(2) & differential.ge(1)
            & coastal_wind.gt(coastal_wind.shift(3)),
        ),
        "Cold frontal passage": (-regional + pressure_change.clip(lower=0)).where(regional.le(-5)),
        "Warm frontal passage": (regional - pressure_change.clip(upper=0)).where(regional.ge(5) & pressure_change.lt(0)),
        "Radiational cooling": (-target.diff(3)).where(night & calm & target.diff(3).le(-4)
                                                        & low_cloud["KNYC"].eq(0)),
        "Inversion breakup proxy": (target.diff(2) - regional).where(
            hour.between(7, 11) & target.diff(2).ge(5) & calm.shift(2, fill_value=False),
        ),
        "Heat wave": target.where(target.rolling(72, min_periods=60).max().ge(90)).where(
            target.groupby(weather_day(target.index)).transform("max").ge(90)
            & target.shift(24).groupby(weather_day(target.index)).transform("max").ge(90)
            & target.shift(-24).groupby(weather_day(target.index)).transform("max").ge(90),
        ),
        "Rapid temperature change": target.diff().abs().where(target.diff().abs().ge(5)),
        "Marine cloud development": (cloud_fraction - cloud_fraction.shift(3)).where(
            coastal_wind.ge(2) & cloud_fraction.ge(0.5) & cloud_fraction.shift(3).lt(0.5),
        ),
    }
    return pd.DataFrame(scores)


def indicative_distribution(quotes, markets):
    """Build an indicative discrete distribution from a simultaneous consistent quote panel."""
    quote_keys = ["ticker", "yes_bid_close", "yes_ask_close"]
    if not set(quote_keys) <= set(quotes):
        return pd.DataFrame()
    fields = ["ticker", "strike_type", "floor_strike_numeric", "cap_strike_numeric"]
    combined = markets.reindex(columns=fields).merge(quotes[quote_keys], on="ticker", how="left")
    b = combined["yes_bid_close"].to_numpy(dtype=float)
    a = combined["yes_ask_close"].to_numpy(dtype=float)
    if len(b) < 3 or np.any(~np.isfinite(a + b) | (b < 0) | (a > 1) | (b > a)):
        return pd.DataFrame()
    if not (combined["floor_strike_numeric"].notna() | combined["cap_strike_numeric"].notna()).all():
        return pd.DataFrame()
    if combined["strike_type"].eq("greater").all():
        order = np.argsort(combined["floor_strike_numeric"].to_numpy())
        strike = combined["floor_strike_numeric"].to_numpy()[order]
        if np.any(np.diff(strike) <= 0):
            return pd.DataFrame()
        lower = np.maximum.accumulate(b[order][::-1])[::-1]
        upper = np.minimum.accumulate(a[order])
        if np.any(lower > upper):
            return pd.DataFrame()
        survival = (lower + upper) / 2
        probabilities = -np.diff(np.r_[1., survival, 0.])
        labels = [f"≤{strike[0]:g}"] + [f"({left:g}, {right:g}]" for left, right in zip(strike, strike[1:])] + [f">{strike[-1]:g}"]
        return pd.DataFrame({"temperature_bin_f": labels, "probability": probabilities, "method": "consistent threshold midpoints"})
    integer_ranges = []
    for kind, floor, cap in combined[fields[1:]].itertuples(index=False, name=None):
        if kind == "less" and np.isfinite(cap) and cap == int(cap):
            integer_ranges.append((-np.inf, int(cap) - 1))
        elif kind == "greater" and np.isfinite(floor) and floor == int(floor):
            integer_ranges.append((int(floor) + 1, np.inf))
        elif kind == "between" and np.isfinite(floor + cap) and floor == int(floor) and cap == int(cap):
            integer_ranges.append((int(floor), int(cap)))
        else:
            return pd.DataFrame()
    order = sorted(range(len(integer_ranges)), key=lambda position: integer_ranges[position][0])
    bins = [integer_ranges[position] for position in order]
    if (not np.isneginf(bins[0][0]) or not np.isposinf(bins[-1][1])
            or any(left > right for left, right in bins)
            or any(right + 1 != left for (_, right), (left, _) in zip(bins, bins[1:]))):
        return pd.DataFrame()
    if b.sum() > 1 + 1e-10 or a.sum() < 1 - 1e-10:
        return pd.DataFrame()
    slack = (a - b).sum()
    probabilities = b if slack == 0 else b + (1 - b.sum()) * (a - b) / slack
    labels = [f"≤{right:g}" if np.isneginf(left) else f"≥{left:g}" if np.isposinf(right)
              else f"{left:g}–{right:g}" for left, right in bins]
    return pd.DataFrame({
        "temperature_bin_f": labels, "probability": probabilities[order],
        "method": "complete integer bands within simultaneous quote bounds",
    })
