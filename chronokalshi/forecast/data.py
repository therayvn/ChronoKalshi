"""Official targets and reusable causal observation features."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from ..features import (CONTEXT_COLUMNS, MINUTE_SOURCES, causal_report_samples,
                        exact_observations, read_files, read_observations,
                        solar_elevation, station_reports, weather_day)
from ..store import atomic, months, utc
from ..temperature import HIGH_COLUMNS, running_high

EASTERN = "America/New_York"
CLIMATE_DAY = pd.Timedelta(days=1)
CLIMATE_OFFSET = pd.Timedelta(hours=5)
WINDOWS = (5, 15, 60, 180, 720, 1440)
OBS = ("temp_f", "dewpoint_f", "rh_pct", "wind_kt", "wind_from_deg", "pressure_hpa",
       "slp_hpa", "station_pressure_inhg", "precip_1min_in", *CONTEXT_COLUMNS)
NODE = ("temp_f", "dewpoint_f", "rh_pct", "wind_u", "wind_v", "pressure_hpa",
        "cloud", "temp_change_60", "temp_mean_15", "temp_std_15", "temp_age")
STATIC = ("elevation_m", "coastline_km", "built_up_fraction", "water_fraction",
          "terrain_relief_m", "impervious_fraction")
LOG = logging.getLogger(__name__)


def climate_start_utc(days):
    """Convert CLINYC summary dates to midnight Eastern standard time in UTC."""
    return utc(days) + CLIMATE_OFFSET


def cli_calendar_checks(frame):
    """Check CLI windows, issue clocks and label timing on saved forecast rows."""
    start = climate_start_utc(frame.day)
    end = start + CLIMATE_DAY
    local = frame.issue_at.dt.tz_convert(EASTERN)
    day = start.dt.tz_localize(None).dt.normalize()
    day_offset = (local.dt.tz_localize(None).dt.normalize() - day).dt.days
    minutes_left = (end - frame.issue_at) // pd.Timedelta(minutes=1)
    labels = frame.actual.notna()
    by_day = frame.groupby("day", sort=False)
    checks = {
        "wrong_cli_window": start.ne(frame.start_at) | end.ne(frame.end_at),
        "wrong_cli_lead": minutes_left.ne(frame.minutes_left) | minutes_left.lt(0),
        "wrong_eastern_clock": (local.dt.strftime("%H:%M").ne(frame.clock_et)
                                | local.dt.strftime("%z").ne(frame.offset_et)),
        "wrong_cli_endpoint": frame.checkpoint.eq("endpoint").ne(frame.issue_at.eq(end)),
        "cli_label_before_close": labels & (frame.label_at.isna() | frame.label_at.lt(end)),
        "cli_label_available_at_issue": labels & frame.label_at.le(frame.issue_at) & frame.split.ne("excluded"),
        "mixed_cli_labels": (by_day.actual.transform("nunique", dropna=False).gt(1)
                             | by_day.label_at.transform("nunique", dropna=False).gt(1)),
        "mixed_cli_splits": by_day.split.transform("nunique").gt(1),
    }
    if "local_day_offset" in frame:
        checks["wrong_eastern_clock"] |= day_offset.ne(frame.local_day_offset)
    for earlier, later in (("train", "validation"), ("train", "test"), ("validation", "test")):
        next_issue = frame.loc[frame.split.eq(later), "issue_at"].min()
        checks[f"{earlier}_label_overlaps_{later}"] = frame.split.eq(earlier) & (
            frame.label_at.isna() | frame.label_at.ge(next_issue))
    return checks


def checkpoint_keys(frame):
    tags = frame.local_day_offset.astype(str) + "/" + frame.clock_et
    repeated = pd.DataFrame({"day": frame.day, "tag": tags}).duplicated(keep=False)
    tags.loc[repeated] += "/" + frame.loc[repeated, "offset_et"]
    return tags.mask(frame.minutes_left.eq(0), "endpoint")


def schedule(start, end, minutes):
    if minutes not in (1, 5, 15, 60):
        raise ValueError("Issue cadence must be 1, 5, 15 or 60 minutes")
    days = pd.date_range(start, end, freq="D", inclusive="left")
    if not len(days):
        raise ValueError("Expected a nonempty half-open target date range")
    frames = []
    for day in days:
        first = (day - pd.Timedelta(hours=14)).tz_localize(EASTERN).tz_convert("UTC")
        start_at = climate_start_utc(day)
        end_at = start_at + CLIMATE_DAY
        issues = pd.date_range(first, end_at, freq=f"{minutes}min")
        local = issues.tz_convert(EASTERN)
        frames.append(pd.DataFrame(dict(
            day=day.strftime("%Y-%m-%d"), issue_at=issues, start_at=start_at, end_at=end_at,
            local_day_offset=(local.tz_localize(None).normalize() - day).days,
            clock_et=local.strftime("%H:%M"), offset_et=local.strftime("%z"),
            minutes_left=(end_at - issues).total_seconds().astype(int) // 60)))
    result = pd.concat(frames, ignore_index=True)
    result["checkpoint"] = checkpoint_keys(result)
    result["stage"] = np.select(
        [result.local_day_offset.lt(0), result.clock_et.lt("06:00") & result.local_day_offset.eq(0),
         result.clock_et.lt("10:00") & result.local_day_offset.eq(0), result.minutes_left.gt(180)],
        ["day_ahead", "overnight", "early_morning", "intraday"], default="nowcast")
    return result


def cli_labels(root, target):
    rows = read_files(sorted(root.glob("normalized/daily/source=nws_cli/year=*/rows.parquet")),
                      ["day", "max_f", "product_id", "issued_at", "product_fields_json"])
    expected_end = climate_start_utc(rows.day) + CLIMATE_DAY
    if target == "min":
        rows["actual"] = pd.to_numeric(rows.product_fields_json.map(
            lambda value: json.loads(value).get("low") if pd.notna(value) else None), errors="coerce")
    else:
        rows["actual"] = rows.max_f
    return (rows.loc[rows.issued_at.ge(expected_end) & rows.actual.between(-100, 160)]
            .sort_values(["issued_at", "product_id"]).drop_duplicates("day", keep="last")
            [["day", "actual", "issued_at", "product_id"]].rename(
                columns={"issued_at": "label_at", "product_id": "label_product"}))


def settlement_outcomes(root, target):
    """Read only the reported temperature outcome and timing fields for reconciliation."""
    if target == "max":
        rows = read_files(root.glob("normalized/kalshi/settled_daily_max/**/rows.parquet"),
                          ["day", "value_f", "settlement_at", "listed_series_ticker"])
    else:
        rows = read_files(root.glob("normalized/kalshi/markets/series=KXLOWTNYC/rows.parquet"),
                          ["contract_day", "expiration_value_numeric", "settlement_ts", "listed_series_ticker"])
        rows = rows.rename(columns={"contract_day": "day", "expiration_value_numeric": "value_f",
                                    "settlement_ts": "settlement_at"})
    rows["value_f"] = pd.to_numeric(rows.value_f, errors="coerce")
    rows["settlement_at"] = utc(rows.settlement_at)
    rows = rows.loc[rows.value_f.between(-100, 160) & rows.settlement_at.notna() & rows.day.notna()]
    consistent = rows.groupby("day").value_f.transform("nunique").eq(1)
    return (rows.loc[consistent].sort_values("settlement_at").drop_duplicates("day")
            .rename(columns={"value_f": "settlement_f", "listed_series_ticker": "settlement_series"}))


def split_days(frame, settings, training_start):
    validation = frame.loc[frame.day.ge(settings["validation_start"]), "issue_at"].min()
    test = frame.loc[frame.day.ge(settings["test_start"]), "issue_at"].min()
    if pd.isna(validation) or pd.isna(test):
        raise ValueError("The data range must include the chronological validation and test boundaries")
    train = (frame.day.ge(training_start) & frame.day.lt(settings["validation_start"])
             & frame.end_at.lt(validation) & frame.label_at.lt(validation))
    calibrate = (frame.day.ge(settings["validation_start"]) & frame.day.lt(settings["test_start"])
                 & frame.end_at.lt(test) & frame.label_at.lt(test))
    return np.select([train, calibrate, frame.day.ge(settings["test_start"])],
                     ["train", "validation", "test"], default="excluded")


def _stream(report, column, grid, max_age, minute_age):
    if report.empty or column not in report or not report[column].notna().any():
        empty = pd.Series(np.nan, index=grid)
        return empty, empty, pd.Series(False, index=grid), empty.iloc[:0]
    arrival = report.loc[report[column].notna(), "available_at"].dt.ceil("min")
    eligible_grid = pd.DatetimeIndex(arrival.unique()).sort_values()
    samples = causal_report_samples(report, column, eligible_grid)
    if column.startswith("skyc"):
        samples[column] = samples[column].map({"CLR": 0., "SKC": 0., "FEW": .2,
                                              "SCT": .45, "BKN": .75, "OVC": 1., "VV": 1.})
    points = samples.dropna(subset=[column])
    state = points.reindex(grid, method="ffill")
    age = pd.Series((grid - pd.DatetimeIndex(state.observed_at)).total_seconds() / 60, index=grid)
    native = state.source.isin(MINUTE_SOURCES)
    limit = np.where(native & (column in ("temp_f", "precip_1min_in")), minute_age, max_age)
    values = state[column].where(age.le(limit))
    measured = points.loc[~points.observed_at.duplicated(), column]
    return values, age, native & values.notna(), measured


def station_grid(report, grid, max_age, minute_age):
    values, streams = {}, {}
    for field in ("temp_f", "dewpoint_f", "rh_pct", "wind_kt", "wind_from_deg",
                  "pressure_hpa", "slp_hpa", "precip_1min_in", "precip_1h_in", *CONTEXT_COLUMNS[1:]):
        state, age, native, actual = _stream(report, field, grid, max_age, minute_age)
        values[field], streams[field] = state, actual
        if field == "temp_f":
            values["temp_age"], values["minute_temp_available"] = age, native
    values["pressure_hpa"] = values["pressure_hpa"].fillna(values.pop("slp_hpa"))
    angle = np.deg2rad(values["wind_from_deg"])
    for field, trig in (("wind_u", np.sin), ("wind_v", np.cos)):
        values[field] = (-.514444 * values["wind_kt"] * trig(angle)).mask(values["wind_kt"].eq(0), 0)
    values["cloud"] = pd.concat([values.pop(f"skyc{i}") for i in range(1, 5)], axis=1).max(axis=1)
    for width in WINDOWS:
        lag = pd.Timedelta(minutes=width)
        for field, name in (("temp_f", "temp"), ("dewpoint_f", "dewpoint"),
                            ("pressure_hpa", "pressure"), ("wind_kt", "wind")):
            current = values[field]
            values[f"{name}_change_{width}"] = current - current.reindex(grid - lag).to_numpy()
        samples = streams["temp_f"].reindex(streams["temp_f"].index.union(grid))
        rolling = samples.rolling(lag, min_periods=1)
        for name in ("mean", "max", "min", "std", "count"):
            values[f"temp_{name}_{width}"] = getattr(rolling, name)().reindex(grid)
        if width in (5, 15, 60):
            second = values["temp_f"].reindex(grid - 2 * lag).to_numpy()
            first = values["temp_f"].reindex(grid - lag).to_numpy()
            values[f"temp_acceleration_{width}"] = (values["temp_f"] - 2 * first + second) / width**2
    return pd.DataFrame(values, index=grid, dtype="float32")


def running_extremes(report, cohort, target):
    out = np.full(len(cohort), np.nan, dtype=np.float32)
    if report.empty:
        return out
    rows = report.dropna(subset=["temp_f"]).sort_values(
        ["available_at", "priority", "record_id"], ascending=[True, False, True])
    rows = rows.drop_duplicates(["available_at", "observed_at"])
    rows = rows.assign(day=weather_day(pd.DatetimeIndex(rows.observed_at)))
    by_day = {day: group for day, group in rows.groupby("day")}
    for day, ids in cohort.groupby("day").indices.items():
        group = by_day.get(day)
        if group is None:
            continue
        issues = utc(cohort.issue_at.iloc[ids]).array.as_unit("ns").asi8
        indices = np.searchsorted(group.available_at.array.as_unit("ns").asi8, issues, side="right") - 1
        accumulate = np.maximum.accumulate if target == "max" else np.minimum.accumulate
        ext = accumulate(group.temp_f.to_numpy())
        out[ids] = np.where(indices >= 0, ext[indices.clip(0)], np.nan)
    return out


def match_climate_samples(samples, valid, tolerance=pd.Timedelta(minutes=10)):
    """Match nearest observations within the same half-open CLI window."""
    if samples.empty:
        return np.full(len(valid), np.nan, dtype="float32")
    observed = samples.index.as_unit("ns").asi8
    requested = valid.as_unit("ns").asi8
    insertion = observed.searchsorted(requested)
    neighbors = np.stack([insertion - 1, insertion], axis=1).clip(0, len(observed) - 1)
    times = observed[neighbors]
    distance = np.abs(times - requested[:, None])
    cli_day = (requested - CLIMATE_OFFSET.value) // CLIMATE_DAY.value
    same_day = (times - CLIMATE_OFFSET.value) // CLIMATE_DAY.value == cli_day[:, None]
    distance = np.where(same_day, distance, tolerance.value + 1)
    chosen = np.where(distance[:, 0] < distance[:, 1], 0, 1)
    rows = np.arange(len(requested))
    return np.where(distance[rows, chosen] <= tolerance.value,
                    samples.to_numpy()[neighbors[rows, chosen]], np.nan).astype("float32")


def observation_cache_version(settings, *, version=7):
    if settings.get("legacy_running_high"):
        version = 6
    keys = ("issue_minutes", "context_minutes", "context_steps", "trajectory_minutes")
    base = f"obs{version}_" + "_".join(str(settings[key]) for key in keys)
    delay = settings.get("station_feed_delay_minutes")
    return base if delay is None else f"{base}_station_feeds_{delay}min"


def forecast_station_reports(rows, station, settings):
    """Simulate the station feeds available for an operational forecast."""
    delay = settings.get("station_feed_delay_minutes")
    if delay is None:
        return station_reports(rows, station)
    sources = ("iem_metar",) if station == "KNYC" else ("iem_metar", *MINUTE_SOURCES)
    reports = station_reports(rows.loc[rows.source.isin(sources)], station)
    if not reports.empty:
        floor = reports.observed_at + pd.Timedelta(minutes=delay)
        reports["available_at"] = reports.available_at.where(reports.available_at.ge(floor), floor)
    return reports


def _observation_month(root, cache, stations, settings, interval, *, cutoff=None):
    first, last = interval
    cadence, step, length, trajectory = (settings[k] for k in (
        "issue_minutes", "context_minutes", "context_steps", "trajectory_minutes"))
    version = observation_cache_version(settings)
    path = cache / version / f"{first:%Y-%m-%d}_{last:%Y-%m-%d}.parquet"
    if cutoff is None and path.exists():
        return pd.read_parquet(path)
    cohort = schedule(first.date(), last.date(), cadence)
    if cutoff is not None:
        cohort = cohort.loc[cohort.issue_at.le(cutoff)].reset_index(drop=True)
        if cohort.empty or cohort.issue_at.iat[-1] != cutoff:
            raise ValueError("The issue timestamp is outside the target's scheduled cutoffs")
    issues = pd.DatetimeIndex(cohort.issue_at)
    ticks = issues.unique().sort_values()
    # Include actual one-minute samples in rolling windows even at hourly issuance.
    grid = pd.date_range(ticks[0] - pd.Timedelta(minutes=step * (length - 1) + 1440),
                         ticks[-1], freq=f"{np.gcd(np.gcd(cadence, step), 5)}min")
    locator = ticks.get_indexer(issues)
    offsets = pd.to_timedelta(np.arange(length - 1, -1, -1) * step, unit="min")
    context_positions = grid.get_indexer(ticks)[:, None] - (offsets // (grid[1] - grid[0])).to_numpy()
    features, contexts, verified, diagnostics = [], [], [], {}
    days = cohort[["day", "start_at"]].drop_duplicates().reset_index(drop=True)
    valid = pd.date_range(days.start_at.iloc[0], cohort.end_at.iloc[-1], freq=f"{trajectory}min", inclusive="left")
    for station in stations.itertuples():
        observation_stop = (ticks[-1] + pd.Timedelta(nanoseconds=1) if cutoff is not None
                            else ticks[-1] + pd.Timedelta(minutes=11))
        rows = read_observations(root, [station.station], grid[0] - pd.Timedelta(hours=2), observation_stop, OBS)
        reports = forecast_station_reports(rows, station.station, settings)
        series = station_grid(reports, grid, 75, 5)
        at_issue = series.loc[ticks].iloc[locator].reset_index(drop=True).add_prefix(f"{station.station}__")
        features.append(at_issue)
        contexts.append(series[list(NODE)].to_numpy()[context_positions][locator])
        if cutoff is None:
            exact = exact_observations(rows, station.station, research_event_time=True).temp_f.dropna()
            matched = match_climate_samples(exact, valid).reshape(len(days), -1)
            verified.append(matched)
        if station.station == "KNYC":
            if settings.get("legacy_running_high"):
                cohort["observed_max"] = running_extremes(reports, cohort, "max")
            else:
                cohort = cohort.join(running_high(reports, cohort))
                cohort["observed_max"] = cohort[HIGH_COLUMNS[0]]
            cohort["observed_min"] = running_extremes(reports, cohort, "min")
            cohort["solar_elevation"] = solar_elevation(issues, station.latitude, station.longitude)
            if cutoff is None:
                retrospective = series.reindex(valid)
                for name in ("cloud", "temp_f", "pressure_hpa", "wind_kt", "precip_1h_in", "precip_1min_in",
                             "wind_from_deg", "dewpoint_f"):
                    diagnostics[f"retro_{name}"] = retrospective[name].to_numpy().reshape(len(days), -1)
    frame = pd.concat([cohort, *features], axis=1)
    span = np.stack(contexts, axis=2)
    frame["history"] = list(span.reshape(len(span), -1))
    if cutoff is not None:
        return frame
    expanded = pd.Index(days.day).get_indexer(frame.day)
    frame["verification"] = list(np.stack(verified, axis=-1).reshape(len(days), -1)[expanded])
    for name, array in diagnostics.items():
        frame[name] = list(array[expanded])
    atomic(path, lambda file: frame.to_parquet(file, index=False, compression="zstd"))
    LOG.info("Cached weather features through %s", last.date())
    return frame


def observations(root, cache, settings, start, end, target, *, cutoff=None):
    stations = pd.read_parquet(root / "metadata/stations.parquet")
    stations = stations.sort_values("station", key=lambda s: s.where(s.ne("KNYC"), ""))
    work = partial(_observation_month, root, cache, stations, settings, cutoff=cutoff)
    with ThreadPoolExecutor(max_workers=min(3, settings["threads"])) as pool:
        frame = pd.concat(pool.map(work, months(start, end)), ignore_index=True)
    return frame.assign(observed_extreme=frame[f"observed_{target}"],
                        checkpoint=checkpoint_keys(frame)), stations.reset_index(drop=True)


def observation_delay(frame, stations, settings):
    """Replay the causal station state from an earlier scheduled cutoff."""
    delay = settings["observation_delay_minutes"]
    if delay <= 0 or delay % settings["issue_minutes"]:
        raise ValueError("Observation delay must be a positive multiple of issuance cadence")
    requests = frame.issue_at - pd.Timedelta(minutes=delay)
    unique = frame.drop_duplicates("issue_at")
    station_fields = [name for name in frame if name.partition("__")[0] in stations]
    upstream = [*station_fields, "history"]
    aligned = unique.set_index("issue_at")[upstream].reindex(requests).set_axis(frame.index)
    empty_history = np.full(settings["context_steps"] * len(stations) * len(NODE), np.nan, dtype="float32")
    aligned["history"] = [value if isinstance(value, np.ndarray) else empty_history for value in aligned.history]
    high_columns = ["observed_extreme", *(name for name in HIGH_COLUMNS if name in frame)]
    same_day = frame.set_index(["day", "issue_at"])[high_columns].reindex(pd.MultiIndex.from_arrays([frame.day, requests]))
    aligned[high_columns] = same_day.set_axis(frame.index)
    aligned["observation_cutoff_utc"] = requests
    return pd.concat([frame.drop(columns=[*upstream, *high_columns]), aligned], axis=1)


def shared_features(frame, stations, edges):
    angle = 2 * np.pi * (pd.to_datetime(frame.day).dt.dayofyear - 1) / 365.2425
    frame["season_sin"], frame["season_cos"] = np.sin(angle), np.cos(angle)
    frame["climate_position"] = (1440 - frame.minutes_left) / 1440
    frame["previous_cli"] = np.nan
    frame["network_coverage"] = frame[[f"{s}__temp_f" for s in stations.station]].notna().sum(axis=1)
    extras = {}
    for edge in edges.loc[edges.destination.eq("KNYC")].itertuples():
        s = edge.origin
        for width in ("temp_f", "temp_change_15", "temp_change_60", "temp_change_180"):
            extras[f"spatial__{s}_{width}"] = frame[f"{s}__{width}"] - frame[f"KNYC__{width}"]
        projection = (frame[f"{s}__wind_u"] * edge.east_km + frame[f"{s}__wind_v"] * edge.north_km) / edge.distance_km
        extras[f"spatial__{s}_wind_alignment"] = projection
        extras[f"spatial__{s}_advection_min"] = (edge.distance_km * 1000 / projection.where(projection.gt(.5))) / 60
        extras[f"spatial__{s}_gradient"] = extras[f"spatial__{s}_temp_f"] / edge.distance_km
    return pd.concat([frame, pd.DataFrame(extras, index=frame.index, dtype="float32")], axis=1)


def add_labels(frame, labels):
    frame = frame.merge(labels, on="day", how="left", validate="many_to_one")
    previous = labels.sort_values("label_at").drop_duplicates("label_at", keep="last")
    for day_jump in (1, 2, 3):
        candidate = (pd.to_datetime(frame.day) - pd.Timedelta(days=day_jump)).dt.strftime("%Y-%m-%d")
        lookup = previous.set_index("day")
        available = candidate.map(lookup.label_at).le(frame.issue_at)
        frame["previous_cli"] = frame.previous_cli.fillna(candidate.map(lookup.actual).where(available))
    return frame
