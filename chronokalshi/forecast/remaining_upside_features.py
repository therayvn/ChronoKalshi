"""Causal additional-warming predictors and separate retrospective diagnostics."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..features import exact_observations, read_observations, solar_elevation, weather_day
from ..ifs_archive import TEMP
from ..temperature import HIGH_COLUMNS
from .data import forecast_station_reports, match_climate_samples
from .deterministic_features import day_summary, mean
from .full_gnn_nwp import HOUR
from .models import feature_sets

NODE_EXTRA = ("daily_high", "deficit", "hours_since_peak", "temp_change_180", "temp_acceleration_60",
              "upwind_temperature", "advection_minutes", "temp_gradient", "propagation_60")
TIME_EXTRA = ("hours_to_sunset", "daylight_left", "clear_sky_solar_proxy",
              "warming_history_median", "warming_history_p90", "warming_history_no_exceed")
NWP_PATH = (TEMP, "shortwave_radiation", "cloud_cover", "wind_u_10m", "wind_v_10m", "surface_pressure")


def station_high(reports, rows):
    """Running maximum, using only arrivals before the replayed observation cutoff."""
    high = np.full(len(rows), np.nan, dtype="float32")
    age = high.copy()
    if reports.empty:
        return high, age
    values = reports.dropna(subset=["temp_f"]).sort_values(
        ["available_at", "priority", "record_id"], ascending=[True, False, True])
    values = values.drop_duplicates(["available_at", "observed_at"])
    daily = values.groupby(weather_day(pd.DatetimeIndex(values.observed_at))).indices
    for day, ids in rows.groupby("day").indices.items():
        group = values.iloc[daily.get(day, [])]
        if group.empty:
            continue
        cutoff = pd.DatetimeIndex(rows.observation_cutoff_utc.iloc[ids]).as_unit("ns").asi8
        released = pd.DatetimeIndex(group.available_at).as_unit("ns").asi8
        observed = pd.DatetimeIndex(group.observed_at).as_unit("ns").asi8
        chosen = released.searchsorted(cutoff, side="right") - 1
        temp = group.temp_f.to_numpy()
        maximum = np.maximum.accumulate(temp)
        peaks = np.maximum.accumulate(np.where(np.r_[True, maximum[1:] > maximum[:-1]],
                                               np.arange(len(temp)), 0))
        good = chosen >= 0
        high[ids[good]] = maximum[chosen[good]]
        age[ids[good]] = (cutoff[good] - observed[peaks[chosen[good]]]) / HOUR.value
    return high, age


def observation_features(lake, frame, geography, settings, *, retrospective=True):
    """Read only temperature reports for the station-day extrema and peak regimes."""
    out, diagnostics = {}, {}
    first, end = frame.start_at.min(), frame.end_at.max()

    def station_values(station):
        raw = read_observations(lake, [station], first, end, ["temp_f"])
        high, age = station_high(forecast_station_reports(raw, station, settings), frame)
        if station != "KNYC" or not retrospective:
            return station, high, age, {}
        exact = exact_observations(raw, station, research_event_time=True).temp_f.dropna()
        day = weather_day(exact.index)
        grouped = exact.groupby(day)
        peak = grouped.idxmax()
        observed = frame.day.map(peak)
        # CLINYC highs can differ from station reports. Only use a single continuous
        # temperature record to define the realized timing diagnostics.
        presence = grouped.apply(lambda x: x.index.floor("h").nunique())
        usable = frame.day.map(presence).ge(18)
        within = frame.issue_at.ge(frame.start_at) & frame.issue_at.lt(frame.end_at)
        since = (frame.issue_at - observed).dt.total_seconds() / 3600
        timing = np.select([since.lt(0), since.eq(0), since.gt(0)],
                           ["before peak", "at peak", "after peak"], default="unknown")
        details = {"peak_timing": np.where(usable, timing, "unknown"),
                   "observed_peak_at": observed.where(usable)}
        found = match_climate_samples(exact, pd.DatetimeIndex(frame.issue_at))
        future = match_climate_samples(exact, pd.DatetimeIndex(frame.issue_at + HOUR))
        delta = future - found
        details["realized_weather"] = np.select([
            ~within | (frame.minutes_left <= 60) | ~np.isfinite(delta),
            delta >= 2, (delta <= -2) & frame.solar_elevation.gt(0),
        ], ["unknown", "continued warming", "daylight cooling"], default="other")
        return station, high, age, details

    with ThreadPoolExecutor(max_workers=min(settings["threads"], 3)) as pool:
        for station, high, age, detail in pool.map(station_values, geography.station):
            temp = frame[f"{station}__temp_f"].to_numpy()
            if station == "KNYC":
                out["running_high_observed_f"] = high
                out["running_high_observed_age_hours"] = age
                same = np.isclose(high, frame.observed_extreme, equal_nan=True)
                high = frame.observed_extreme.to_numpy()
                if HIGH_COLUMNS[-1] in frame:
                    age = (frame.observation_cutoff_utc - frame[HIGH_COLUMNS[-1]]) / HOUR
                else:
                    age = np.where(same, age, np.nan)
            out[f"{station}__daily_high"] = high
            out[f"{station}__hours_since_peak"] = age
            out[f"{station}__deficit"] = high - temp
            out[f"{station}__upwind_temperature"] = frame[f"{station}__temp_f"].where(
                frame.get(f"spatial__{station}_wind_alignment", pd.Series(np.nan, index=frame.index)).gt(.5))
            for field, original in (("advection_minutes", "advection_min"), ("temp_gradient", "gradient"),
                                    ("propagation_60", "temp_change_60")):
                out[f"{station}__{field}"] = frame.get(f"spatial__{station}_{original}", np.nan)
            diagnostics.update(detail)

    center = geography.iloc[0]
    unique = frame[["day", "start_at"]].drop_duplicates("day")
    start = pd.DatetimeIndex(unique.start_at).as_unit("ns").asi8
    minutes = 15 * np.arange(96)
    grid = start[:, None] + minutes * pd.Timedelta(minutes=1).value
    sun = solar_elevation(pd.to_datetime(grid.ravel(), utc=True), center.latitude, center.longitude)
    daylight = sun.reshape(grid.shape) > -.833
    ids = pd.Index(unique.day).get_indexer(frame.day)
    issue = (frame.issue_at - frame.start_at).dt.total_seconds().to_numpy() / 60
    sunset = np.where(daylight, minutes, 0).max(axis=1) + 15
    out["hours_to_sunset"] = np.maximum(sunset[ids] - issue, 0) / 60
    out["daylight_left"] = (daylight[ids] & (minutes >= issue[:, None])).sum(axis=1) / 4
    out["clear_sky_solar_proxy"] = np.maximum(np.sin(np.deg2rad(frame.solar_elevation)), 0)
    return (pd.DataFrame(out, index=frame.index, dtype="float32"),
            pd.DataFrame(diagnostics, index=frame.index))


def historical_warming(frame):
    """Past observed-high upside at the same lead to CLI close, as of publication."""
    result = np.full((len(frame), 3), np.nan, dtype="float32")
    records = frame.loc[frame.observed_extreme.notna() & frame.actual.notna() & frame.label_at.gt(frame.issue_at)]
    records = records.sort_values("issue_at").drop_duplicates(["day", "minutes_left"])
    records = records.assign(upside=records.actual - records.observed_extreme)
    for fields, minimum in ((["minutes_left"], 10), (["minutes_left", "season"], 15), (["minutes_left", "season", "regime"], 25)):
        by_key = records.groupby(fields, observed=True).indices
        for key, ids in frame.groupby(fields, observed=True).indices.items():
            group = records.iloc[by_key.get(key, [])].sort_values("label_at")
            if len(group) < minimum:
                continue
            published = pd.DatetimeIndex(group.label_at).as_unit("ns").asi8
            issued = pd.DatetimeIndex(frame.issue_at.iloc[ids]).as_unit("ns").asi8
            count = published.searchsorted(issued, side="left")
            enough = count >= minimum
            span = group.upside.expanding()
            summaries = np.column_stack([span.median(), span.quantile(.9), group.upside.le(0).expanding().mean()])
            result[ids[enough]] = summaries[count[enough] - 1]
    return pd.DataFrame(result, index=frame.index, columns=list(TIME_EXTRA[3:]))


def forward_features(frame, provider, batch_size):
    batches = []
    for first in range(0, len(frame), batch_size):
        batch = frame.iloc[first:first + batch_size]
        path = provider.get(batch)
        columns = {}
        for j, source in enumerate(provider.schema.models):
            for field in NWP_PATH:
                if field not in provider.schema.fields:
                    continue
                field_index = provider.schema.fields.index(field)
                values = np.where(path.settlement_day[:, None, :], path.values[..., j, field_index], np.nan)
                if field == TEMP:
                    values = values * 1.8 + 32
                    for i, station in enumerate(provider.schema.stations):
                        maximum, peak = day_summary(values[:, i])
                        prefix = f"nwp__{source}__{station}_remain_"
                        columns[prefix + "temperature_high"] = maximum
                        columns[prefix + "temperature_peak_hours"] = peak + 1
                        columns[prefix + "rise_from_latest"] = maximum - batch[f"{station}__temp_f"].to_numpy()
                        columns[prefix + "rise_from_high"] = maximum - batch[f"{station}__daily_high"].to_numpy()
                else:
                    central = values[:, 0]
                    for hour in (0, 3, 6, 12):
                        columns[f"nwp__{source}__KNYC_remain_{field}_{hour + 1:02}"] = central[:, hour]
                    columns[f"nwp__{source}__KNYC_remain_{field}_mean"] = mean(central, 1)
                    if field in ("surface_pressure", "wind_u_10m", "wind_v_10m"):
                        columns[f"nwp__{source}__KNYC_remain_{field}_change"] = (
                            mean(central[:, 3:6], 1) - mean(central[:, :3], 1))
        batches.append(pd.DataFrame(columns, index=batch.index, dtype="float32"))
    return pd.concat(batches)


def tree_columns(frame, stations, sources, variant="corrected"):
    prefixes = tuple(f"nwp__{key}__" for key in (*sources, *(("dis",) if len(sources) == 3 else ())))
    columns = [key for key in feature_sets(frame, stations)["residual"]
               if not key.startswith("nwp__") or key.startswith(prefixes)] + list(TIME_EXTRA)
    if variant == "unconditioned":
        columns = [key for key in columns if key != "observed_extreme"
                   and not key.startswith("warming_history_")
                   and not key.endswith(("__daily_high", "__deficit", "__hours_since_peak", "_rise_from_high"))]
    if variant == "corrected":
        columns += [key for key in (*HIGH_COLUMNS[1:3], HIGH_COLUMNS[4]) if key in frame]
    return columns
