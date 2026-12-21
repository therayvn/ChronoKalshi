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


def lead_counts(root, points, settings, last):
    cols = ["initialization_time_utc", "station_id", "variable", "forecast_lead_hours"]
    # Aggregate one month at a time. Legacy forecasts have the same keys and are
    # counted only for hours absent from the new archive.
    legacy = {part.initialization_time_utc.iat[0].strftime("%Y-%m"): part[cols] for part in
              legacy_rows(root, points, ARCHIVE_START, last, settings.horizon_hours,
                          settings.publication_lag_hours)}
    counts = []
    for path in archive_paths(root, ARCHIVE_START, last):
        part = pd.read_parquet(path, columns=cols)
        cached = legacy.pop(path.parent.name.removeprefix("month="), None)
        if cached is not None:
            part = pd.concat([part, cached], ignore_index=True).drop_duplicates(cols)
        counts.append(part.groupby(cols[1:]).size())
    counts.extend(part.groupby(cols[1:]).size() for part in legacy.values())
    if not counts:
        return pd.DataFrame(columns=[*cols[1:], "values"])
    return pd.concat(counts).groupby(level=[0, 1, 2]).sum().rename("values").reset_index()


def stitched_knyc_days(root):
    base = root / "normalized/nwp/source=open_meteo_history" / f"model={MODEL}"
    days = []
    for path in sorted(base.glob("month=*/rows.parquet")):
        if TEMP not in pq.read_schema(path).names:
            continue
        rows = pd.read_parquet(path, columns=["valid_at", TEMP], filters=[("station", "=", TARGET)])
        days.extend(rows.loc[rows[TEMP].notna(), "valid_at"].dt.normalize().unique())
    return pd.DatetimeIndex(days, tz="UTC").unique().sort_values()
