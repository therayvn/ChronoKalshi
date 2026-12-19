"""KNYC forecast checkpoints and observation availability for retrospective verification."""

import numpy as np
import pandas as pd

from .features import MINUTE_SOURCES, read_observations, station_reports, weather_day
from .store import atomic, months, utc

FIVE_MINUTES = pd.Timedelta(minutes=5)
EASTERN = "America/New_York"


def issue_schedule(start, end):
    """Use Eastern clock times for issuance and a fixed UTC−05 climate day for the target."""
    days = pd.date_range(start, end, freq="D", inclusive="left")
    frames = []
    for day in days:
        prior = (day - pd.Timedelta(hours=3)).tz_localize(EASTERN).tz_convert("UTC")
        morning = (day + pd.Timedelta(hours=8)).tz_localize(EASTERN).tz_convert("UTC")
        climate_start = day.tz_localize("UTC") + pd.Timedelta(hours=5)
        climate_end = climate_start + pd.Timedelta(days=1)
        intraday = pd.date_range(morning, climate_end, freq=FIVE_MINUTES, inclusive="left")
        issues = pd.DatetimeIndex([prior]).append(intraday)
        local = issues.tz_convert(EASTERN)
        frames.append(pd.DataFrame({
            "day": day.strftime("%Y-%m-%d"), "issue_at": issues,
            "checkpoint_et": local.strftime("%H:%M"),
            "local_day_offset": (local.tz_localize(None).normalize() - day).days,
            "score_hourly": local.minute == 0,
            "minutes_to_climate_end": (climate_end - issues) // pd.Timedelta(minutes=1),
        }))
    if not frames:
        raise ValueError("The exclusive end must be after the start date")
    return pd.concat(frames, ignore_index=True)


def native_temperature_state(reports, issue_times):
    """Use event time as the historical availability proxy where receipt is absent."""
    if reports.empty:
        return pd.Series(np.nan, index=issue_times, dtype="float32")
    eligible = reports.dropna(subset=["temp_f", "observed_at", "available_at"]).sort_values(
        ["available_at", "observed_at", "priority", "record_id"], ascending=[True, True, True, False])
    if eligible.empty:
        return pd.Series(np.nan, index=issue_times, dtype="float32")
    observed = pd.DatetimeIndex(eligible.observed_at).as_unit("ns").asi8
    arrival = pd.DatetimeIndex(eligible.available_at).as_unit("ns").asi8
    current = observed == np.maximum.accumulate(observed)
    eligible = eligible.loc[current].copy()
    best_priority = eligible.groupby("observed_at", sort=False).priority.cummax()
    eligible = eligible.loc[eligible.priority.eq(best_priority)]
    arrival = pd.DatetimeIndex(eligible.available_at).as_unit("ns").asi8
    observed = pd.DatetimeIndex(eligible.observed_at).as_unit("ns").asi8
    issues = issue_times.as_unit("ns").asi8
    found = np.searchsorted(arrival, issues, side="right") - 1
    latest = found.clip(min=0)
    fresh = (found >= 0) & (issues - observed[latest] <= FIVE_MINUTES.value)
    values = np.where(fresh, eligible.temp_f.to_numpy()[latest], np.nan)
    return pd.Series(values, index=issue_times, dtype="float32")


def build_verification(lake, config, start, end):
    """Build one five-minute availability ledger and the distinct daily label table."""
    schedule = issue_schedule(start, end)
    daily_path = lake.root / "readiness/daily_reconciliation.parquet"
    if daily_path.exists():
        daily = pd.read_parquet(daily_path)
    else:
        from .readiness_markets import daily_reconciliation

        daily = daily_reconciliation(lake.root)
    labels = daily.reindex(columns=["day", "cli_final_f", "cli_final_issued_at", "settlement_f", "event_ticker", "settlement_at",
                                    "market_first_open_at", "market_last_close_at"])
    labels = schedule[["day"]].drop_duplicates().merge(labels, on="day", how="left", validate="one_to_one")
    official = labels.set_index("day").cli_final_f
    stations = list(config["stations"])
    verified, peak_matches = [], []
    for first, last in months(start, end):
        cohort = schedule.loc[schedule.day.between(first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d"), inclusive="left")].copy()
        issues = pd.DatetimeIndex(cohort.issue_at)
        # Include the rest of the final climate day for retrospective peak diagnostics only.
        records = read_observations(lake.root, stations, issues.min() - FIVE_MINUTES,
                                   last + pd.Timedelta(hours=5), ["temp_f"], sources=MINUTE_SOURCES)
        for station in stations:
            reports = station_reports(records, station)
            cohort[f"{station}_fresh_temp"] = native_temperature_state(reports, issues).notna().to_numpy()
            if station == "KNYC" and not reports.empty:
                sampled = reports.assign(day=weather_day(pd.DatetimeIndex(reports.observed_at)))
                match = (sampled.temp_f - sampled.day.map(official)).abs().le(.01)
                matching = sampled.loc[match & sampled.day.isin(cohort.day.unique())]
                peak_matches.append(matching.groupby("day").available_at.min())
        cohort["fresh_station_count"] = cohort[[f"{station}_fresh_temp" for station in stations]].sum(axis=1).astype("uint8")
        verified.append(cohort)
    checkpoints = pd.concat(verified, ignore_index=True)
    labels["native_cli_high_first_seen_at"] = (labels.day.map(pd.concat(peak_matches).groupby(level=0).min())
                                               if peak_matches else utc(pd.Series(pd.NaT, index=labels.index)))
    summary = checkpoints.loc[checkpoints.score_hourly].merge(labels, on="day", validate="many_to_one")
    summary["cli_available"] = summary.cli_final_f.notna()
    summary["fresh_knyc_with_cli"] = summary.KNYC_fresh_temp & summary.cli_available
    summary["fresh_network_with_cli"] = summary.fresh_station_count.eq(len(stations)) & summary.cli_available
    summary["settlement_while_market_open"] = (summary.settlement_f.notna()
        & summary.issue_at.ge(summary.market_first_open_at) & summary.issue_at.lt(summary.market_last_close_at))
    summary = summary.groupby(["local_day_offset", "checkpoint_et"], as_index=False).agg(
        candidate_days=("day", "size"), cli_label_days=("cli_available", "sum"),
        knyc_fresh_with_cli_days=("fresh_knyc_with_cli", "sum"), all_stations_fresh_with_cli_days=("fresh_network_with_cli", "sum"),
        settlement_while_market_open_days=("settlement_while_market_open", "sum"))
    directory = lake.root / "readiness" / "verification" / f"{start}_to_{end}"
    for name, frame in (("checkpoints", checkpoints), ("daily_labels", labels)):
        atomic(directory / f"{name}.parquet", lambda file: frame.to_parquet(file, index=False))
    atomic(directory / "hourly_coverage.csv", lambda file: summary.to_csv(file, index=False))
    return directory, summary
