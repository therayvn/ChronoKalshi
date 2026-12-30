"""Input assembly for the Crazy 8 probability experiments."""

import json
import logging

import numpy as np
import pandas as pd

from ..ifs_archive import ARCHIVE_START, MODEL, TEMP
from ..store import months, utc
from . import data
from .extended_metrics import clock_slot
from .full_gnn_nwp import Schema
from .ifs_features import IFSRuns, issue_features
from .ifs_run import KEY, observation_delay, validate_schedule
from .settlement_prices import archived_market, price_snapshots
from .models import feature_sets

LOG = logging.getLogger(__name__)
GRAPH_AUX = ["season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme"]
MARKET_WEATHER = [
    "hour", "minutes_left", "observed_extreme", "KNYC__temp_f", "below_observed",
    "hours_since_high_report", "daylight_hours_left", "solar_elevation", "network_coverage",
    "KNYC__temp_change_15", "KNYC__temp_change_60", "KNYC__temp_change_180",
    "KNYC__cloud", "KNYC__pressure_hpa", "KNYC__dewpoint_f", "KNYC__wind_u", "KNYC__wind_v",
    "network_change_3h", "front_rising", "front_falling", "recent_ifs_error",
    "raw_ifs_archived_hours", "nwp__ifs_shortwave_radiation", "raw_remaining_leads",
    "remaining_shortwave_mean",
]


def operational_provider(root, original, settings, last):
    schema = Schema(tuple(original["station_ids"]), (MODEL,), tuple(original["ifs_fields"]))
    return IFSRuns.from_lake(root, schema, settings["ifs"] | {"allow_hindcasts": False},
                             ARCHIVE_START + pd.Timedelta(hours=settings["ifs"]["max_run_age_hours"]), last)


def weather_month(root, start, end, settings, geo, edges, provider, *, midnight_only=False):
    """Keep only causal features in the training matrix and store verification separately."""
    monthly = data.observations(root, root / "forecast/cache", settings, str(start.date()), str(end.date()), "max")[0]
    frame = data.shared_features(observation_delay(monthly, tuple(geo.station), settings), geo, edges)
    frame["hour"] = clock_slot(frame)
    frame["below_observed"] = frame.observed_extreme - frame.KNYC__temp_f
    frame["network_change_3h"] = frame[[f"{s}__temp_change_180" for s in geo.station if s != "KNYC"]].mean(axis=1)
    high_changed = frame.observed_extreme.notna() & frame.observed_extreme.ne(frame.groupby("day").observed_extreme.shift())
    last_update = frame.observation_cutoff_utc.where(high_changed).groupby(frame.day).ffill()
    frame["hours_since_high_report"] = (frame.issue_at - last_update).dt.total_seconds() / 3600
    frame["daylight_hours_left"] = (frame.solar_elevation.gt(0) & frame.issue_at.ge(frame.start_at)
                                    & frame.issue_at.lt(frame.end_at)).iloc[::-1].groupby(frame.day).cumsum()
    history = np.stack(frame.history).reshape(len(frame), settings["context_steps"], len(geo), len(data.NODE))
    pressure = history[:, -1, 0, data.NODE.index("pressure_hpa")] - history[:, -4, 0, data.NODE.index("pressure_hpa")]
    change = frame.KNYC__temp_change_180
    frame["front_rising"] = (pressure <= -2) & change.ge(8)
    frame["front_falling"] = (pressure >= 2) & change.le(-8)
    frame["weather_regime"] = np.select(
        [frame.front_falling, frame.front_rising, change.abs().ge(8), frame.KNYC__cloud.ge(.75),
         frame.KNYC__cloud.le(.25) & frame.solar_elevation.gt(10)],
        ["Cold-front proxy", "Warm-front proxy", "Rapid temperature change", "Cloudy", "Clear"], default="Other")
    # Use the same run for retrospective, measured error and all forward trajectory values.
    if frame.issue_at.max() >= ARCHIVE_START:
        features, nodes = issue_features(frame, provider)
        frame = pd.concat([frame, features], axis=1)
        chosen = provider.select(frame.issue_at)
        cutoff = pd.DatetimeIndex(frame.observation_cutoff_utc).as_unit("ns").asi8
        j = provider.schema.fields.index(TEMP)
        temp = provider.values(chosen, cutoff[:, None])[:, 0, 0, j] * 1.8 + 32
        frame["recent_ifs_error"] = frame.KNYC__temp_f - temp
        frame["nwp__ifs_recent_residual"] = frame.recent_ifs_error
        hour = pd.Timedelta(hours=1).value
        future_at = pd.DatetimeIndex(frame.issue_at).as_unit("ns").asi8[:, None] + np.arange(1, 25) * hour
        path = provider.values(chosen, future_at)[:, :, 0, :]
        future_temp = path[..., j] * 1.8 + 32
        shortwave = np.where(future_at < pd.DatetimeIndex(frame.end_at).as_unit("ns").asi8[:, None],
                             path[..., provider.schema.fields.index("shortwave_radiation")], np.nan)
        counts = np.isfinite(shortwave).sum(axis=1)
        frame["remaining_shortwave_mean"] = np.nansum(shortwave, axis=1) / np.where(counts, counts, np.nan)
    else:
        nodes = np.full((len(frame), len(geo), len(provider.schema.fields) + 3), np.nan, dtype="float32")
        future_temp = np.full((len(frame), 24), np.nan, dtype="float32")
    local = pd.DatetimeIndex(frame.issue_at).tz_convert(data.EASTERN)
    if midnight_only:
        keep = (frame.checkpoint.eq("endpoint") & frame.clock_et.eq("00:00")).to_numpy()
        frame.loc[keep, "hour"] = 24
    else:
        keep = ((frame.hour >= -12) & (frame.hour <= 24) & (local.minute == 0)).to_numpy()
    predictors = feature_sets(frame, list(geo.station))["residual"]
    diagnostics = frame.loc[~frame.day.duplicated(), ["day", "start_at", "retro_temp_f", "retro_pressure_hpa"]]
    keys = [*KEY, "start_at", "end_at", "checkpoint", "observation_cutoff_utc", "weather_regime", *data.HIGH_COLUMNS]
    nwp_audit = ["initialization_time_utc", "available_time_utc", "availability_basis", "cycle", "first_forward_lead_hours"]
    cols = list(dict.fromkeys(keys + MARKET_WEATHER + predictors + nwp_audit))
    trimmed = frame.reindex(columns=cols).loc[keep].copy()
    trimmed = pd.concat([trimmed, pd.DataFrame(future_temp[keep], index=trimmed.index,
                         columns=[f"nwp_path_{lead:02d}" for lead in range(1, 25)])], axis=1)
    floats = trimmed.select_dtypes("float").columns
    trimmed[floats] = trimmed[floats].astype("float32")
    LOG.info("Prepared weather features %s to %s", start.date(), end.date())
    return trimmed, history[keep], nodes[keep], diagnostics


def day_cohort(frame, start, end):
    return frame.day.ge(start).to_numpy() & frame.day.lt(end).to_numpy()


def fit_before(frame, start, *, label="label_at"):
    """Purge the whole target date if its label could not be known at the next first issue."""
    cutoff = frame.loc[frame.day.ge(start), "issue_at"].min()
    by_day = frame.groupby("day")[label].transform("max")
    return frame.day.lt(start).to_numpy() & by_day.lt(cutoff).to_numpy()


def prepare_weather(root, output, calendar, settings, *, midnight_only=False):
    baseline = root / "forecast/ifs_hres_single_run_max"
    original = json.loads((baseline / "configuration.json").read_text())["settings"]
    geo = pd.read_parquet(root / "metadata/stations.parquet").set_index("station").loc[original["station_ids"]].reset_index()
    edges = pd.read_parquet(root / "metadata/edges.parquet")
    provider = operational_provider(root, original, settings, pd.Timestamp(calendar["end"], tz="UTC"))
    parts, histories, nodes, diagnostic = [], [], [], []
    start_day = calendar["test_start"] if midnight_only else calendar["start"]
    for start, end in months(start_day, calendar["end"]):
        frame, history, nwp, daily = weather_month(root, start, end, settings, geo, edges, provider,
                                                   midnight_only=midnight_only)
        parts.append(frame)
        histories.append(history)
        nodes.append(nwp)
        diagnostic.append(daily)
    frame = pd.concat(parts, ignore_index=True)
    for key in ("initialization_time_utc", "available_time_utc"):
        frame[key] = utc(frame[key])
    frame["availability_basis"] = frame.availability_basis.fillna("missing")
    frame = data.add_labels(frame, data.cli_labels(root, "max")).copy()
    frame["split"] = np.select([frame.day.lt(calendar["validation_start"]), frame.day.lt(calendar["test_start"])],
                                ["train", "validation"], default="test")
    if frame.availability_basis.eq("retrospective").any():
        raise ValueError("Retrospective IFS forecasts are ineligible")
    name = "midnight_point_in_time_checks" if midnight_only else "point_in_time_checks"
    validate_schedule(frame).to_parquet(output / f"{name}.parquet", index=False)
    return frame, np.concatenate(histories), np.concatenate(nodes), pd.concat(diagnostic, ignore_index=True), geo, edges
