"""Prepare reproducible NBM research tables. This module performs no model fitting."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from filelock import FileLock

from ..features import read_observations, weather_day
from ..forecast import data as forecast_data
from ..forecast.extended_metrics import clock_slot
from ..store import atomic
from . import archive
from .distributions import SUPPORT, apply_observed_high, integer_crps, integer_mass, market_buckets
from .features import DAY, HOUR, KEY, MAX, regional_uncertainty, selected_features, spatial_features
from .schema import as_utc

EXPERIMENTS = {
    "NBM Hourly standalone": ["hourly"],
    "NBM Probabilistic standalone": ["probabilistic"],
    "NBM residual XGBoost": ["any_nbm"],
    "Crazy 8 + NBH": ["crazy8", "hourly"],
    "Crazy 8 + NBP": ["crazy8", "probabilistic"],
    "Crazy 8 + Full NBM": ["crazy8", "any_nbm"],
    "Static GNN + NBM": ["network"],
    "Multi-hop GNN + NBM": ["network", "spatial"],
    "Probabilistic NBM calibration": ["probabilistic"],
    "Market comparison": ["probabilistic", "market_prices", "market_target"],
}
CRAZY8_WEATHER = {
    "season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme",
    "hour", "minutes_left", "KNYC__temp_f", "below_observed", "hours_since_high_report",
    "daylight_hours_left", "network_coverage", "KNYC__temp_change_15", "KNYC__temp_change_60",
    "KNYC__temp_change_180", "KNYC__cloud", "KNYC__pressure_hpa", "KNYC__dewpoint_f", "KNYC__wind_u",
    "KNYC__wind_v", "network_change_3h", "front_rising", "front_falling", "recent_ifs_error",
    "raw_ifs_archived_hours", "nwp__ifs_shortwave_radiation", "raw_remaining_leads", "remaining_shortwave_mean",
}


def partition(frame, calendar):
    boundaries = [calendar["training_start"], calendar["validation_start"], calendar["test_start"]]
    if boundaries != sorted(set(boundaries)):
        raise ValueError("The training, validation, and test start dates must be strictly increasing")
    _, validation, test = boundaries
    cutoff_validation, cutoff_test = (forecast_data.schedule(
        date, (pd.Timestamp(date) + DAY).date().isoformat(), 60).issue_at.min() for date in (validation, test))
    train = (frame.day.ge(boundaries[0]) & frame.day.lt(validation) & frame.end_at.lt(cutoff_validation)
             & frame.label_at.lt(cutoff_validation))
    calibrate = (frame.day.ge(validation) & frame.day.lt(test) & frame.end_at.lt(cutoff_test)
                 & frame.label_at.lt(cutoff_test))
    return np.select([train, calibrate, frame.day.ge(test)], ["train", "validation", "test"], default="excluded")


def read_reports(root, start, stop):
    values = read_observations(root, ["KNYC"], start, stop, variables=["temp_f"])
    values = values.loc[values.temp_f.notna()].copy()
    receipt = pd.to_datetime(values.received_at, utc=True)
    observed = pd.to_datetime(values.observed_at, utc=True)
    fallback = observed + pd.Timedelta(minutes=15)
    values["available_at"] = receipt.fillna(fallback).clip(lower=observed)
    values["observed_at"] = observed
    values["receipt_assumed"] = receipt.isna()
    return values


def native_maximum(reports, start, end):
    if pd.isna(start) or pd.isna(end):
        return np.nan, 0, pd.NaT
    subset = reports.loc[reports.observed_at.between(start, end, inclusive="left")]
    hours = subset.observed_at.dt.floor("h").nunique()
    expected = int(np.ceil((end - start) / HOUR))
    # Native verification uses a sampled window maximum. Preserve coverage and eventual receipt.
    if not expected or hours < np.ceil(.9 * expected):
        return np.nan, hours, pd.NaT
    return subset.temp_f.max(), hours, subset.available_at.max()


def probabilities(distributions, schedule, issue_features, reports):
    if distributions.empty:
        return pd.DataFrame()
    inputs = distributions.loc[distributions.variable.eq(MAX)].merge(
        schedule[[*KEY, "actual", "split", "clock_et", "minutes_left", "start_at", "end_at"]],
        on=KEY, validate="many_to_one").merge(issue_features[[*KEY, "observed_high_f", "observed_floor_f", "observed_available_at"]],
                                             on=KEY, validate="many_to_one")
    result, observed = [], {}
    for row in inputs.itertuples(index=False):
        key = row.window_start, row.window_end
        if key not in observed:
            observed[key] = native_maximum(reports, *key)
        sampled, native_hours, native_label_at = observed[key]
        values = {name: getattr(row, name) for name in [
            *KEY, "station", "product", "init_at", "available_at", "window_start", "window_end", "source_object",
            "window_relation", "native_quantiles", "clock_et", "minutes_left", "split", "actual", "observed_high_f",
            "observed_available_at", "observed_floor_f", "p50", "stddev", "p90_p10"]}
        values.update(sampled_native_max_f=sampled, native_observed_hours=native_hours, native_label_at=native_label_at,
                      horizon_hours=(row.window_end - row.issue_at) / HOUR if pd.notna(row.window_end) else np.nan)
        if not row.station == "KNYC" or row.native_quantiles < 2:
            continue
        try:
            native = integer_mass(row.levels, row.temperatures_f)
        except ValueError as exc:
            result.append(dict(values, quality="invalid_native_quantiles", detail=str(exc)))
            continue
        proxy = row.window_relation in {"exact_climate_day", "within_climate_day", "partial_overlap", "covers_climate_day"}
        supported = values["horizon_hours"] > 0 and row.issue_at < row.end_at
        if not supported:
            proxy = False
        settlement = apply_observed_high(native, row.observed_floor_f) if proxy else None
        native_crps = integer_crps(native, np.floor(sampled + .5)) if np.isfinite(sampled) and supported else np.nan
        settlement_crps = integer_crps(settlement, row.actual) if proxy and pd.notna(row.actual) else np.nan
        result.append(dict(values, quality="ok", integer_support=SUPPORT.copy(), native_integer_pmf=native,
                           settlement_integer_pmf=settlement,
                           settlement_basis=("matched_window_observed_floor" if row.window_relation == "exact_climate_day"
                                             else "window_proxy_observed_floor") if proxy else "unavailable",
                           raw_native_crps=native_crps, settlement_proxy_crps=settlement_crps,
                           native_error_f=(row.p50 - sampled) if supported else np.nan))
    return pd.DataFrame(result)


def archived_markets(root, first, last):
    market = root / "forecast/kalshi_market_evaluation"
    try:
        events = pd.read_parquet(market / "settlement_event_audit.parquet")
        contracts = pd.read_parquet(market / "settlement_contract_audit.parquet", columns=[
            "event_ticker", "ticker", "created_time", "open_time", "close_time", "low", "high"])
        prices = pd.read_parquet(market / "hourly_contract_prices.parquet", columns=[
            *KEY, "event_ticker", "ticker", "source", "candle_end_at", "trade_at",
            "price_age", "stale", "raw_probability"], filters=[("day", ">=", first), ("day", "<", last)])
    except FileNotFoundError:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    events = events.loc[events.eligible & events.day.ge(first) & events.day.lt(last)].copy()
    if events.day.duplicated().any():
        raise ValueError("Eligible market target dates must be unique")
    contracts = contracts.loc[contracts.event_ticker.isin(events.event_ticker)].copy()
    prices = prices.loc[prices.event_ticker.isin(events.event_ticker)].copy()
    for name in ("open_at", "close_at", "settlement_at", "actual_available_at"):
        events[name] = pd.to_datetime(events[name], utc=True)
    for name in ("created_time", "open_time", "close_time"):
        contracts[name] = pd.to_datetime(contracts[name], utc=True)
    prices["issue_at"] = pd.to_datetime(prices.issue_at, utc=True)
    return events, contracts, prices


def listed_buckets(probability_rows, events, contracts, prices):
    if probability_rows.empty or events.empty or "settlement_integer_pmf" not in probability_rows:
        return pd.DataFrame()
    event_table = events.set_index("day")
    listings = dict(iter(contracts.groupby("event_ticker", sort=False)))
    price_table = prices.set_index(["event_ticker", "issue_at", "ticker"])
    if price_table.index.has_duplicates:
        raise ValueError("Duplicate Kalshi price keys")
    rows = []
    for sample in probability_rows.itertuples(index=False):
        if sample.day not in event_table.index or not isinstance(sample.settlement_integer_pmf, np.ndarray):
            continue
        event = event_table.loc[sample.day]
        group = listings.get(event.event_ticker)
        if group is None or pd.isna(event.open_at) or pd.isna(event.close_at):
            continue
        if not event.open_at <= sample.issue_at < min(event.close_at, event.settlement_at):
            continue
        group = group.sort_values(["low", "high"])
        opened = group.created_time.fillna(group.open_time).le(sample.issue_at) & group.open_time.le(sample.issue_at)
        if not (opened & group.close_time.gt(sample.issue_at)).all():
            continue
        try:
            chance = market_buckets(sample.settlement_integer_pmf, group.low, group.high)
        except ValueError:
            continue
        winner = group.ticker.eq(event.winner)
        if (winner.sum() != 1 or not group.loc[winner, "low"].iat[0] <= event.actual <= group.loc[winner, "high"].iat[0]):
            raise ValueError(f"Settlement result conflicts with listing for {event.event_ticker}")
        keys = pd.MultiIndex.from_product([[event.event_ticker], [sample.issue_at], group.ticker])
        snapshots = price_table.reindex(keys)
        at = pd.to_datetime(snapshots.candle_end_at, utc=True).where(
            snapshots.source.eq("midpoint"), pd.to_datetime(snapshots.trade_at, utc=True))
        if at.gt(sample.issue_at).any():
            raise ValueError("Kalshi snapshot timestamp follows NBM issuance")
        from ..forecast.market_history import MarketRules

        rules = MarketRules()
        age_valid = (snapshots.source.eq("midpoint") & snapshots.price_age.between(0, rules.quote_max_minutes)
                     | snapshots.source.eq("trade") & snapshots.price_age.between(0, rules.trade_max_minutes))
        price = snapshots.raw_probability.where(
            at.between(event.open_at, sample.issue_at) & ~snapshots.stale.fillna(True).astype(bool)
            & age_valid & snapshots.raw_probability.between(0, 1))
        complete = price.notna().all() and price.sum() > 0
        normalized = price / price.sum() if complete else price * np.nan
        for i, contract in enumerate(group.itertuples(index=False)):
            outcome = int(contract.ticker == event.winner)
            rows.append(dict(day=sample.day, issue_at=sample.issue_at, product=sample.product, init_at=sample.init_at,
                             source_object=sample.source_object, event_ticker=event.event_ticker, ticker=contract.ticker,
                             low=contract.low, high=contract.high, settlement_basis=sample.settlement_basis,
                             split=sample.split, clock_et=sample.clock_et, probability=chance[i],
                             actual_outcome=outcome, brier=(chance[i] - outcome)**2,
                             market_price=price.iloc[i], market_probability=normalized.iloc[i],
                             price_available_at=at.iloc[i] if pd.notna(price.iloc[i]) else pd.NaT,
                             market_complete=complete, actual_available_at=event.actual_available_at))
    return pd.DataFrame(rows)


def membership(schedule, tables, crazy8):
    out = schedule[[*KEY, "split", "actual", "label_at"]].merge(
        tables["issue_features"], on=KEY, how="left", validate="one_to_one")
    out["crazy8"] = pd.MultiIndex.from_frame(out[KEY]).isin(pd.MultiIndex.from_frame(crazy8[KEY]))
    stations, dist = tables["station_features"], tables["distributions"]
    flags = {}
    if not stations.empty and "native_temp_points" in stations:
        temp = stations.loc[stations.native_temp_points.gt(0)]
        for product, label in (("NBH", "hourly"), ("NBS", "short_term"), ("core", "core")):
            choices = [product] if product != "core" else ["core", "cog_core"]
            flags[label] = temp.loc[temp["product"].isin(choices) & temp.station.eq("KNYC"), KEY].drop_duplicates()
        flags["network"] = (temp.groupby(KEY).station.nunique().loc[lambda n: n >= 2].reset_index()[KEY])
    if not dist.empty:
        usable = dist["usable_quantiles"] if "usable_quantiles" in dist else dist.native_quantiles.ge(2)
        flags["probabilistic"] = dist.loc[dist.variable.eq(MAX) & dist.station.eq("KNYC")
                                           & usable, KEY].drop_duplicates()
    if not tables["spatial_features"].empty:
        flags["spatial"] = tables["spatial_features"].dropna(subset=["gradient_f_per_km"])[KEY].drop_duplicates()
    if not tables["market_buckets"].empty:
        buckets = tables["market_buckets"]
        flags["market_prices"] = buckets.loc[buckets.market_complete, KEY].drop_duplicates()
        flags["market_target"] = buckets[KEY].drop_duplicates()
    for flag in ("hourly", "short_term", "core", "network", "probabilistic", "spatial", "market_prices", "market_target"):
        out[flag] = pd.MultiIndex.from_frame(out[KEY]).isin(pd.MultiIndex.from_frame(flags[flag])) if flag in flags else False
    out["any_nbm"] = out[["hourly", "short_term", "core", "probabilistic"]].any(axis=1)
    labeled = out.actual.notna() & out.split.ne("excluded")
    for experiment, required in EXPERIMENTS.items():
        out[experiment] = labeled & out[required].all(axis=1)
    out["common_weather"] = out[[name for name in EXPERIMENTS if name != "Market comparison"]].all(axis=1)
    out["common_with_market"] = out.common_weather & out["Market comparison"]
    return out


def sample_counts(frame):
    result = []
    for split in ("train", "validation", "test"):
        for name in [*EXPERIMENTS, "common_weather", "common_with_market"]:
            rows = frame.loc[frame.split.eq(split) & frame[name]]
            result.append(dict(experiment=name, split=split, issues=len(rows), days=rows.day.nunique(),
                               first_day=rows.day.min(), last_day=rows.day.max()))
    return pd.DataFrame(result)


def read_prepared(root, table, start, end):
    """Use the newest input snapshot among completed preparations for each target date."""
    directory = Path(root) / "nbm/prepared"
    left, right = str(as_utc(start).date()), str(as_utc(end).date())
    candidates = [p for p in (directory / "schedule").glob("*.parquet") if p.stem[:10] < right and p.stem[11:] > left]
    selected = {}
    frames = []
    def order(path):
        parquet = pq.ParquetFile(path)
        if "input_snapshot_at" not in parquet.schema_arrow.names:
            return path.stat().st_mtime_ns, path.name
        captured = parquet.read_row_group(0, columns=["input_snapshot_at"]).column(0)[0].as_py()
        return pd.Timestamp(captured).value, path.name

    for schedule_path in sorted(candidates, key=order):
        first, last = max(left, schedule_path.stem[:10]), min(right, schedule_path.stem[11:])
        for day in pd.date_range(first, last, freq="D", inclusive="left").strftime("%Y-%m-%d"):
            selected[day] = schedule_path.name
    for name in sorted(set(selected.values())):
        path = directory / table / name
        if path.exists():
            frame = pd.read_parquet(path)
            if "day" in frame:
                frame = frame.loc[frame.day.map(selected).eq(name)]
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def experiment(root, start, end, name, *, cohort="maximum", crazy8_columns=()):
    """Return issue keys, feature tables and labels separately for an existing architecture."""
    if name not in EXPERIMENTS or cohort not in {"maximum", "common_weather", "common_with_market"}:
        raise ValueError("Unknown NBM experiment or cohort")
    root = Path(root)
    samples = read_prepared(root, "samples", start, end)
    if samples.empty:
        raise ValueError("No prepared sample partitions in the requested date range")
    if samples.duplicated(KEY).any():
        raise ValueError("Overlapping prepared partitions have duplicate issuance keys")
    keep = samples[name]
    if cohort != "maximum":
        keep &= samples[cohort]
    samples = samples.loc[keep]
    keys = samples[KEY]
    targets = samples[[*KEY, "split", "actual", "label_at"]]
    predictors = {"issue": samples.drop(columns=["actual", "label_at", "split", *EXPERIMENTS,
                                                "common_weather", "common_with_market"])}
    for table in ("station_features", "spatial_features", "trajectories", "distributions",
                  "raw_distributions", "probabilistic_surface", "regional_uncertainty",
                  "cross_model_features", "cross_model_trajectories"):
        data = read_prepared(root, table, start, end)
        predictors[table] = data.merge(keys, on=KEY, validate="many_to_one") if not data.empty else data
    if "Market comparison" == name:
        market = read_prepared(root, "market_buckets", start, end)
        if not market.empty:
            columns = [*KEY, "event_ticker", "ticker", "low", "high", "market_price", "market_probability",
                       "price_available_at", "market_complete"]
            predictors["market"] = market[columns].drop_duplicates().merge(keys, on=KEY, validate="many_to_one")
    if crazy8_columns:
        if set(crazy8_columns) - CRAZY8_WEATHER:
            raise ValueError("Choose named causal weather columns from the Crazy 8 feature allowlist")
        weather = pd.read_parquet(root / "forecast/crazy8_pmf/weather.parquet", columns=[*KEY, *crazy8_columns])
        weather["issue_at"] = pd.to_datetime(weather.issue_at, utc=True)
        predictors["crazy8_weather"] = keys.merge(weather, on=KEY, how="left", validate="one_to_one")
    return predictors, targets


def deterministic_scores(station_features, issue_features, schedule):
    if station_features.empty or "sampled_max_f" not in station_features:
        return pd.DataFrame()
    frame = station_features.loc[station_features.station.eq("KNYC") & station_features.sampled_max_f.notna()].merge(
        issue_features, on=KEY, validate="many_to_one").merge(
        schedule[[*KEY, "actual", "split", "clock_slot", "clock_et", "end_at"]], on=KEY, validate="many_to_one")
    frame["horizon_hours"] = (frame.end_at - frame.issue_at) / HOUR
    frame = frame.loc[frame.horizon_hours.gt(0) & frame.actual.notna()].copy()
    frame["error_f"] = frame.sampled_max_f - frame.actual
    frame["absolute_error_f"] = frame.error_f.abs()
    return frame


def prepare(root, start, end, calendar, *, minutes=60, max_age_hours=48):
    from .cross_models import compare, read_models

    root = Path(root)
    labels = forecast_data.cli_labels(root, "max")
    output = root / "nbm/prepared"
    stations = pd.read_parquet(root / "metadata/stations.parquet")
    inputs = root / "forecast/crazy8_pmf/weather.parquet"
    crazy8 = pd.read_parquet(inputs, columns=KEY) if inputs.exists() else pd.DataFrame(columns=KEY)
    crazy8["issue_at"] = pd.to_datetime(crazy8.issue_at, utc=True)
    all_counts = []
    period = start
    while period < end:
        stop = min(end, period + pd.offsets.MonthBegin())
        first, last = str(period.date()), str(stop.date())
        schedule = forecast_data.schedule(first, last, minutes).merge(labels, how="left", on="day", validate="many_to_one")
        schedule["split"] = partition(schedule, calendar)
        schedule["clock_slot"] = clock_slot(schedule)
        start_at = schedule.issue_at.min() - max_age_hours * HOUR
        schedule["input_snapshot_at"] = pd.Timestamp.now(tz="UTC")
        forecasts = archive.load(root, start_at.floor("h"), stop + DAY)
        reports = read_reports(root, period, stop + 2 * DAY)
        tables = selected_features(schedule, forecasts, reports, max_age_hours=max_age_hours)
        tables["probability_scores"] = probabilities(tables["distributions"], schedule, tables["issue_features"], reports)
        tables["deterministic_scores"] = deterministic_scores(tables["station_features"], tables["issue_features"], schedule)
        events, contracts, prices = archived_markets(root, first, last)
        tables["market_buckets"] = listed_buckets(tables["probability_scores"], events, contracts, prices)
        tables["spatial_features"] = spatial_features(tables["station_features"], stations)
        tables["regional_uncertainty"] = regional_uncertainty(tables["distributions"])
        models = read_models(root, start_at, stop + DAY) if not tables["trajectories"].empty else pd.DataFrame()
        tables["cross_model_features"], tables["cross_model_trajectories"] = compare(tables["trajectories"], models)
        tables["samples"] = membership(schedule, tables, crazy8)
        tables["observations"] = reports.assign(day=weather_day(pd.DatetimeIndex(reports.observed_at)))
        tables["observations"] = tables["observations"].loc[
            tables["observations"].day.ge(first) & tables["observations"].day.lt(last)]
        tables["schedule"] = schedule  # The schedule is the completion marker and is published last.
        audit_tables(tables)
        all_counts.append(tables["samples"])
        output.mkdir(parents=True, exist_ok=True)
        with FileLock(str(output / f"{first}_{last}.lock")):
            for name, frame in tables.items():
                filename = output / name / f"{first}_{last}.parquet"
                atomic(filename, lambda temp: frame.to_parquet(temp, index=False, compression="zstd"))
        period = stop
    counts = sample_counts(pd.concat(all_counts, ignore_index=True))
    atomic(output / f"sample_counts_{start:%Y%m%d}_{end:%Y%m%d}.parquet",
           lambda temp: counts.to_parquet(temp, index=False, compression="zstd"))
    return counts


def audit_tables(tables):
    for name in ("issue_features", "station_features", "trajectories", "distributions", "raw_distributions",
                 "probabilistic_surface", "regional_uncertainty", "cross_model_features", "cross_model_trajectories",
                 "market_buckets"):
        frame = tables.get(name, pd.DataFrame())
        for column in ("init_at", "available_at", "price_available_at", "observed_available_at",
                       "previous_observation_available_at", "comparison_available_at", "available_at_nbm",
                       "available_at_comparison", "comparison_init_at"):
            if not frame.empty and column in frame and pd.to_datetime(frame[column], utc=True).gt(frame.issue_at).any():
                raise ValueError(f"Future {column} in {name}")
