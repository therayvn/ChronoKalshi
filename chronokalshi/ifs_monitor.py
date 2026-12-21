"""Read-only progress summaries for the IFS HRES monitoring notebook."""

from contextlib import closing

import pandas as pd
import pyarrow.parquet as pq

from .ifs_archive import ARCHIVE_START, MODEL, TARGET, TEMP, archive_paths, legacy_rows
from .ifs_ingest import deferred_cycles, estimate, expected_cycles, load_coverage, open_ledger, plan, quota


def request_summary(root, points, settings, at):
    cycles = expected_cycles(settings, at)
    coverage = load_coverage(root, points, cycles, settings, apply=False)
    with closing(open_ledger(root)) as db:
        deferred = deferred_cycles(db, at)
        jobs, _ = plan(1, cycles, (), coverage, deferred, settings, at)
        attempts = pd.read_sql_query("SELECT * FROM attempts ORDER BY id", db)
        cooldown = db.execute("SELECT until FROM state WHERE name = 'rate_limit'").fetchone()
        summary = estimate(cycles, jobs, deferred, coverage, quota(db, settings, at))
    summary["rate_limit_until_utc"] = (
        pd.Timestamp(cooldown[0], unit="s", tz="UTC").isoformat()
        if cooldown and cooldown[0] > at.timestamp() else None
    )
    attempts["at"] = pd.to_datetime(attempts["at"], unit="s", utc=True)
    attempts["estimated_calls"] = attempts.cost / 1000
    return cycles, coverage, deferred, summary, attempts


def lead_counts(root, points, settings, cycles, *, station=TARGET):
    """Count temperature values at each lead and cycle hour for one station."""
    columns = ["initialization_time_utc", "forecast_lead_hours"]
    group_keys = ["cycle_hour", "forecast_lead_hours"]
    first, last = cycles[0], cycles[-1]
    filters = [("station_id", "=", station), ("variable", "=", TEMP),
               ("forecast_lead_hours", ">=", 0), ("forecast_lead_hours", "<", settings.horizon_hours)]
    parts = [pd.read_parquet(path, columns=columns, filters=filters)
             for path in archive_paths(root, first, last)]
    parts.extend(rows[columns] for rows in legacy_rows(
        root, points.loc[[station]], first, last, settings.horizon_hours,
        settings.publication_lag_hours, variables=(TEMP,),
    ))
    if not parts:
        return pd.DataFrame(columns=[*group_keys, "values"])
    rows = pd.concat(parts, ignore_index=True).drop_duplicates(columns)
    rows = rows.loc[rows.initialization_time_utc.isin(cycles)]
    return (rows.assign(cycle_hour=rows.initialization_time_utc.dt.hour)
            .groupby(group_keys).size().rename("values").reset_index())


def stitched_knyc_days(root):
    base = root / "normalized/nwp/source=open_meteo_history" / f"model={MODEL}"
    days = []
    for path in sorted(base.glob("month=*/rows.parquet")):
        if TEMP not in pq.read_schema(path).names:
            continue
        rows = pd.read_parquet(path, columns=["valid_at", TEMP], filters=[("station", "=", TARGET)])
        days.extend(rows.loc[rows[TEMP].notna(), "valid_at"].dt.normalize().unique())
    return pd.DatetimeIndex(days, tz="UTC").unique().sort_values()
