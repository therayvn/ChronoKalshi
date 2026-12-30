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
from .market_history import MarketRules, midpoints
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


def archived_market(root):
    """Read the audited calendar and pre-close price provenance from notebook 15."""
    directory = root / "forecast/kalshi_market_evaluation"
    events = pd.read_parquet(directory / "settlement_event_audit.parquet")
    contracts = pd.read_parquet(directory / "settlement_contract_audit.parquet", columns=[
        "event_ticker", "ticker", "created_time", "open_time", "close_time", "low", "high"])
    prices = pd.read_parquet(directory / "hourly_contract_prices.parquet", columns=[
        *KEY, "event_ticker", "ticker", "source", "candle_end_at", "trade_at",
        "price_age", "spread", "stale", "raw_probability"])
    for field in ("created_time", "close_time", "open_time"):
        contracts[field] = utc(contracts[field])
    events = events.loc[events.eligible].copy()
    if events.day.duplicated().any():
        raise ValueError("Eligible market target dates must be unique")
    for field in ("open_at", "close_at", "settlement_at", "actual_available_at"):
        events[field] = utc(events[field])
    return events, contracts, prices


def price_snapshots(frame, events, contracts, prices, support):
    """Use complete listed partitions and time-stamped price sources, with no backfill."""
    listed = contracts.sort_values(["low", "high"]).merge(
        events[["event_ticker", "settlement_at"]], on="event_ticker", validate="many_to_one")
    groups = {}
    for ticker, group in listed.groupby("event_ticker", sort=False):
        low, high = group.low.to_numpy(), group.high.to_numpy()
        membership = (support[:, None] >= low) & (support[:, None] <= high)
        if not (np.isneginf(low[0]) and np.isposinf(high[-1])
                and np.array_equal(low[1:], high[:-1] + 1) and membership.sum(axis=1).min() == 1
                and membership.any(axis=0).all()):
            continue
        created = group.created_time.fillna(group.open_time)
        opens = max(created.max(), group.open_time.max())
        groups[ticker] = (low, high, membership, group.ticker.to_numpy(), midpoints(low, high),
                          opens, min(group.close_time.min(), group.settlement_at.iat[0]))
    audit = frame[KEY].merge(events[["day", "event_ticker", "actual", "winner", "actual_available_at"]],
                             on="day", how="left", validate="many_to_one")
    audit["n_contracts"] = 0
    audit["metadata_available"] = False
    audit["market_window"] = False
    audit["price_count"] = 0
    audit["stale_count"] = 0
    audit["future_price_count"] = 0
    audit["max_price_age"] = np.nan
    audit["raw_sum"] = np.nan
    width = max(len(group[0]) for group in groups.values())
    shape = (len(audit), width)
    market = np.zeros(shape, dtype="float32")
    lagged = np.full((*shape, 2), np.nan, dtype="float32")
    winner = np.full(len(audit), -1, dtype=int)
    group_ids = np.full(len(audit), -1, dtype=int)
    listings = []
    prices = prices.copy()
    prices["issue_at"] = utc(prices.issue_at)
    if prices.duplicated([*KEY, "ticker"]).any():
        raise ValueError("Duplicate archived contract price issue keys")
    price_groups = dict(iter(prices.groupby("event_ticker", sort=False)))
    rules = MarketRules()
    for event, rows in audit.groupby("event_ticker", sort=False):
        if event not in groups:
            continue
        low, high, membership, tickers, centers, opens, closes = groups[event]
        k = len(tickers)
        actual = rows.actual.iat[0]
        y = np.flatnonzero(tickers == rows.winner.iat[0])
        if len(y) != 1 or not low[y[0]] <= actual <= high[y[0]]:
            raise ValueError(f"Settlement winner disagrees with official temperature for {event}")
        open_ids = rows.index[rows.issue_at.ge(opens)]
        open_rows = rows.loc[open_ids]
        live_ids = open_rows.index[open_rows.issue_at.lt(closes)]
        audit.loc[rows.index, "n_contracts"] = k
        audit.loc[open_ids, "metadata_available"] = True
        audit.loc[live_ids, "market_window"] = True
        group_ids[open_ids] = len(listings)
        winner[open_ids] = y[0]
        listings.append((membership, low, high, centers, tuple(tickers)))
        if event not in price_groups or not len(live_ids):
            continue
        records = price_groups[event].set_index(["issue_at", "ticker"]).reindex(
            pd.MultiIndex.from_product([rows.loc[live_ids, "issue_at"], tickers]))
        available = utc(records.candle_end_at).where(records.source.eq("midpoint"), utc(records.trade_at))
        issue = records.index.get_level_values("issue_at")
        future = available.gt(issue)
        age = records.price_age
        source_valid = (records.source.eq("midpoint") & age.between(0, rules.quote_max_minutes)
                        | records.source.eq("trade") & age.between(0, rules.trade_max_minutes))
        good = source_valid & available.notna() & ~future & available.ge(opens) & available.lt(closes)
        raw = records.raw_probability.where(good & records.raw_probability.between(0, 1)).to_numpy().reshape(-1, k)
        sums = np.nansum(raw, axis=1)
        counts = np.isfinite(raw).sum(axis=1)
        complete = (counts == k) & (sums > 0)
        audit.loc[live_ids, "price_count"] = counts
        audit.loc[live_ids, "stale_count"] = (good & age.gt(rules.stale_minutes)).to_numpy().reshape(-1, k).sum(axis=1)
        audit.loc[live_ids, "future_price_count"] = future.to_numpy().reshape(-1, k).sum(axis=1)
        audit.loc[live_ids, "max_price_age"] = age.where(good).groupby(level=0).max().to_numpy()
        audit.loc[live_ids, "raw_sum"] = np.where(counts, sums, np.nan)
        market[live_ids[complete], :k] = raw[complete] / sums[complete, None]
        # Exact hourly lags remain missing across missing snapshots and closure.
        history = pd.DataFrame(np.where(complete[:, None], market[live_ids, :k], np.nan),
                               index=pd.DatetimeIndex(rows.loc[live_ids, "issue_at"]))
        for column, hours in enumerate((1, 3)):
            lagged[live_ids, :k, column] = history.reindex(history.index - pd.Timedelta(hours=hours))
    audit["complete"] = market.any(axis=1)
    audit["history_1h_complete"] = audit.complete & (np.isfinite(lagged[:, :, 0]).sum(axis=1) == audit.n_contracts)
    audit["history_3h_complete"] = audit.complete & (np.isfinite(lagged[:, :, 1]).sum(axis=1) == audit.n_contracts)
    if audit.future_price_count.any():
        raise ValueError("The source market archive contains prices timestamped after issuance")
    return audit, listings, group_ids, winner, market, lagged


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
