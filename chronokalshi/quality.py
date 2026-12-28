"""Measured archive coverage and partition-level quality checks."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pyarrow import ArrowInvalid
import pyarrow.parquet as pq

from .features import MINUTE_SOURCES, OBS_COLUMNS
from .store import atomic, months, set_range, utcnow

TIME_FIELDS = {
    "observations": "observed_at", "nwp": "valid_at", "daily": "day",
    "markets": "open_time", "events": "last_updated_ts", "candles": "candle_end_at",
    "trades": "created_time", "official_index": "event_at", "settled_daily_max": "day",
    "reconstructed": "event_at", "trajectories": "observed_at", "sampled_daily": "day",
    "nwp_residuals": "valid_at", "nwp_ensemble": "valid_at",
}
OBS_AUDIT = [*OBS_COLUMNS, "precip_1h_in", "vis1_coeff", "vis1_nd", "skyc1", "skyl1", "skyc2", "skyl2",
             "skyc3", "skyl3", "skyc4", "skyl4", "ceiling_height", "sky_cover_layer_1", "precipitation",
             "wxcodes", "ptype", "metar", "received_at", "qc_flags"]


def key_parts(path):
    return dict(piece.split("=", 1) for piece in path.parts if "=" in piece)


def parquet_stats(parquet, name):
    fields = parquet.schema.names
    if name not in fields:
        return None, None, 0
    index = fields.index(name)
    minima, maxima = [], []
    present = 0
    for group in range(parquet.metadata.num_row_groups):
        partition = parquet.metadata.row_group(group)
        stats = partition.column(index).statistics
        if not stats or not stats.has_min_max:
            continue
        minima.append(stats.min)
        maxima.append(stats.max)
        present += partition.num_rows - (stats.null_count or 0)
    return (min(minima), max(maxima), present) if minima else (None, None, 0)


def table_name(parts):
    if parts[0] == "normalized" and parts[1] == "kalshi":
        return parts[2]
    if parts[0] == "derived" and parts[1] in {"targets", "index"}:
        return parts[2]
    return parts[1]


def audit_cache(lake):
    def load(name):
        path = lake.root / "metadata" / (name + ".parquet")
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    path = lake.root / "metadata/inventory.parquet"
    if not path.exists():
        return 0, {}, {}, {}, {}
    finished_at = path.stat().st_mtime_ns
    inventory = {row["path"]: row for row in load("inventory").to_dict("records")}
    keys = ["source", "station", "month"]
    def grouped(name, fields):
        frame = load(name)
        if frame.empty:
            return {}
        field = fields[0] if len(fields) == 1 else fields
        return {key: group.to_dict("records") for key, group in frame.groupby(field, dropna=False)}

    return (finished_at, inventory, grouped("observation_quality", keys),
            grouped("hourly_quality", keys), grouped("nwp_variables", ["path"]))


def audit(lake, *, full=False):
    inventory, obs_quality, hourly_quality, variable_counts = [], [], [], []
    cached_at, old_files, old_obs, old_hours, old_nwp = audit_cache(lake) if not full else (0, {}, {}, {}, {})
    for directory in ["normalized", "derived"]:
        for path in sorted((lake.root / directory).rglob("*.parquet")):
            relative = path.relative_to(lake.root)
            path_key = relative.as_posix()
            parts = key_parts(relative)
            table = table_name(relative.parts)
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            cached = old_files.get(path_key)
            if cached and cached["bytes"] == info.st_size:
                old_mtime = cached.get("mtime_ns")
                still_current = (
                    old_mtime == info.st_mtime_ns if old_mtime is not None and pd.notna(old_mtime)
                    else info.st_mtime_ns < cached_at
                )
                key = parts.get("source"), parts.get("station"), parts.get("month")
                cached_obs = old_obs.get(key)
                if still_current and (directory != "normalized" or table != "observations" or cached_obs):
                    inventory.append({**cached, "mtime_ns": info.st_mtime_ns, "inconsistent_rows": cached.get("inconsistent_rows")})
                    if directory == "normalized" and table == "observations":
                        obs_quality.extend(cached_obs)
                        hourly_quality.extend(old_hours.get(key, []))
                    if directory == "normalized" and table == "nwp":
                        variable_counts.extend(old_nwp.get(path_key, []))
                    continue
            field = TIME_FIELDS.get(table, "timestamp")
            try:
                pq_file = pq.ParquetFile(path)
            except (ArrowInvalid, OSError) as error:
                inventory.append(dict(path=path_key, layer=directory, table=table, source=parts.get("source"),
                    station=parts.get("station"), model=parts.get("model"), series=parts.get("series"),
                    month=parts.get("month"), rows=0, bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                    first=None, last=None, timestamps_present=0, inconsistent_rows=None, read_error=str(error)))
                continue
            lower, upper, present = parquet_stats(pq_file, field)
            count = pq_file.metadata.num_rows
            inventory.append(dict(
                path=path_key, layer=directory, table=table, source=parts.get("source"),
                station=parts.get("station"), model=parts.get("model"), series=parts.get("series"),
                month=parts.get("month"), rows=count, bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                first=str(lower) if lower is not None else None,
                last=str(upper) if upper is not None else None, timestamps_present=present,
                inconsistent_rows=None,
            ))
            if directory == "normalized" and table == "nwp":
                fields = ["station", "valid_at", "init_at", "lead_minutes", "run_key", "member"]
                time = pq_file.read(columns=fields).to_pandas()
                known_lead = time["init_at"].notna()
                signed = (time["valid_at"] - time["init_at"]).dt.total_seconds() / 60
                inconsistent = (
                    time["valid_at"].isna() | time.duplicated(["station", "valid_at", "run_key", "member"])
                    | (known_lead & (time["lead_minutes"].isna() | signed.ne(time["lead_minutes"])))
                    | time["lead_minutes"].dropna().lt(0).reindex(time.index, fill_value=False)
                )
                inventory[-1]["inconsistent_rows"] = int(inconsistent.fillna(False).sum())
                exclude = {
                    "valid_at", "init_at", "ingested_at", "run_key", "member", "station", "model",
                    "provider_model", "source", "product", "model_latitude", "model_longitude", "units_json",
                    "zarr_arrays_json", "grib_steps_json", "lead_minutes", "output_interval_minutes",
                    "available_at", "availability_basis", "source_object", "source_etag", "model_version",
                }
                for column in set(pq_file.schema_arrow.names) - exclude:
                    _, _, good = parquet_stats(pq_file, column)
                    variable_counts.append(dict(
                        source=parts["source"], model=parts["model"], month=parts["month"], variable=column,
                        path=relative.as_posix(), present=good, rows=count,
                    ))
            if directory != "normalized" or table != "observations":
                continue
            cols = [c for c in sorted(set(OBS_AUDIT + ["observed_at", "record_id", "station"]))
                    if c in pq_file.schema_arrow.names]
            frame = pq_file.read(columns=cols).to_pandas()
            minute = parts["source"] in MINUTE_SOURCES
            start = pd.Timestamp(parts["month"] + "-01", tz="UTC")
            stop = start + pd.offsets.MonthBegin()
            invalid = (
                ~frame["observed_at"].between(start, stop, inclusive="left")
                | frame["station"].ne(parts["station"])
                | frame.duplicated(["station", "observed_at", "record_id"])
            )
            if minute:
                invalid |= frame["observed_at"].ne(frame["observed_at"].dt.floor("min"))
            inventory[-1]["inconsistent_rows"] = int(invalid.sum())
            expected = int((stop - start).total_seconds() / 60) if minute else None
            flags = int(frame["qc_flags"].fillna(0).ne(0).sum()) if "qc_flags" in frame else None
            observed = pd.DatetimeIndex(frame.observed_at).as_unit("ns")
            timestamps = observed.asi8
            timestamp_unique = observed.is_unique
            observation_fields = sorted(set(OBS_AUDIT) - {"qc_flags"})
            available = frame.reindex(columns=observation_fields).notna().to_numpy()
            for index, variable in enumerate(observation_fields):
                selected = timestamps[available[:, index]]
                valid = selected[selected != np.iinfo(np.int64).min]
                earliest, latest = (pd.Timestamp(valid.min(), tz="UTC"), pd.Timestamp(valid.max(), tz="UTC")) if len(valid) else (pd.NaT, pd.NaT)
                obs_quality.append(dict(
                    source=parts["source"], station=parts["station"], month=parts["month"],
                    variable=variable, rows=count, nonnull_rows=len(selected),
                    valid_timestamps=len(valid) if timestamp_unique else len(np.unique(valid)),
                    expected_native_minutes=expected, locally_flagged_rows=flags,
                    first=earliest, last=latest, column_in_source=variable in frame,
                ))
            if minute:
                complete = frame.loc[frame["temp_f"].notna(), "observed_at"].drop_duplicates()
                local = complete.dt.tz_convert("America/New_York").dt.hour.value_counts()
                calendar = pd.date_range(start, stop, freq="min", inclusive="left").tz_convert("America/New_York")
                hours = pd.Series(calendar.hour).value_counts()
                for hour in range(24):
                    hourly_quality.append(dict(
                        source=parts["source"], station=parts["station"], month=parts["month"], hour=hour,
                        present_minutes=int(local.get(hour, 0)), calendar_minutes=int(hours.get(hour, 0)),
                    ))
    for table, data, keys in (
        ("inventory", inventory, ["path"]),
        ("observation_quality", obs_quality, ["source", "station", "month", "variable"]),
        ("hourly_quality", hourly_quality, ["source", "station", "month", "hour"]),
        ("nwp_variables", variable_counts, ["path", "variable"]),
    ):
        if data:
            lake.write(f"metadata/{table}.parquet", pd.DataFrame(data), keys, replace=True)
    return pd.DataFrame(inventory), pd.DataFrame(obs_quality)


def _markdown(frame):
    headings = list(frame.columns)
    def values(row):
        return "| " + " | ".join(str(item).replace("|", "\\|").replace("\n", " ") for item in row) + " |"
    return "\n".join([values(headings), values(["---"] * len(headings)),
                      *[values(row) for row in frame.itertuples(index=False, name=None)]])


def _span(inventory, keys):
    result = inventory.groupby(keys, dropna=False).agg(
        rows=("rows", "sum"), first=("first", lambda column: min(column.dropna(), default="")),
        last=("last", lambda column: max(column.dropna(), default="")), bytes=("bytes", "sum"),
    ).reset_index()
    result["MiB"] = (result.pop("bytes") / 2**20).round(2)
    for name in ("first", "last"):
        result[name] = result[name].fillna("").str[:19]
    return result


def report(lake, destination, config=None, *, full=False):
    inventory, quality = audit(lake, full=full)
    if inventory.empty:
        raise ValueError("The lake has no normalized or derived partitions to audit")
    observations = inventory.loc[inventory["layer"].eq("normalized") & inventory["table"].eq("observations")]
    native = quality.loc[quality["source"].eq("iem_minute") & quality["variable"].eq("temp_f")].copy()
    native["month_ok"] = native["valid_timestamps"].div(native["expected_native_minutes"]).ge(0.9)
    first_seen = native.groupby("station")["first"].min()
    last_seen = native.groupby("station")["last"].max()
    measured = native.groupby("station").agg(
        downloaded_months=("month", "nunique"), good_months=("month_ok", "sum"),
        sampled_minutes=("valid_timestamps", "sum"), calendar_minutes=("expected_native_minutes", "sum"),
    )
    measured["missing % in acquired UTC months"] = (
        100 * (1 - measured["sampled_minutes"] / measured["calendar_minutes"])
    ).round(2)
    measured["temp first"] = first_seen.astype(str).str[:16]
    measured["temp last"] = last_seen.astype(str).str[:16]
    if config:
        minute_config = config["observations"]["minute"]
        measured["configured months"] = [
            sum(1 for _ in months(*set_range(minute_config, station))) for station in measured.index
        ]
        measured["% of configured months with data"] = (
            100 * measured["downloaded_months"] / measured["configured months"]
        ).round(1)
    variable_summary = quality.groupby(["source", "variable"]).agg(
        present=("nonnull_rows", "sum"), rows=("rows", "sum"),
    ).reset_index()
    variable_summary["missing %"] = (100 * (1 - variable_summary["present"] / variable_summary["rows"])).round(2)
    issue_counts = Counter()
    issues = defaultdict(list)
    if lake.journal.exists():
        with lake.journal.open(encoding="utf-8") as records:
            for line in records:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                status, source = event["status"], event.get("source", "")
                if status in {"failed", "missing", "empty", "inconsistent"}:
                    message = event.get("error") or event.get("reason") or event.get("code") or status
                    phrase = str(message).split(" for url:", 1)[0][:155]
                    issue_counts[(source, status, phrase)] += 1
                    issues[source].append(event)
    issue_table = pd.DataFrame(
        [(source, status, message, count) for (source, status, message), count in issue_counts.most_common(25)],
        columns=["source", "status", "message", "logged records"],
    )
    if issues:
        destination_log = lake.root / "metadata" / "ingestion_issues.jsonl"
        atomic(destination_log, lambda p: p.write_text(
            "\n".join(json.dumps(entry) for entries in issues.values() for entry in entries) + "\n", encoding="utf-8",
        ))
    raw_bytes = sum(file.stat().st_size for file in (lake.root / "raw").rglob("*")
                    if file.is_file() and file.suffix not in {".tmp", ".lock"})
    products = inventory.loc[inventory["table"].isin({
        "daily", "nwp", "markets", "candles", "trades", "official_index", "settled_daily_max",
        "sampled_daily", "reconstructed", "trajectories",
    })]
    layer_totals = inventory.groupby("layer").agg(files=("path", "count"), rows=("rows", "sum"),
                                                 bytes=("bytes", "sum")).reset_index()
    layer_totals["MiB"] = (layer_totals.pop("bytes") / 2**20).round(2)
    checked = inventory.dropna(subset=["inconsistent_rows"]).groupby("table").agg(
        records_checked=("rows", "sum"), inconsistent_rows=("inconsistent_rows", "sum")
    ).reset_index().astype({"inconsistent_rows": int})
    event_coverage = []
    for series in inventory.loc[inventory["table"].eq("markets"), "series"].dropna().unique():
        market_inventory = lake.root / f"normalized/kalshi/markets/series={series}/rows.parquet"
        events = pd.read_parquet(market_inventory, columns=["event_ticker"]).event_ticker.nunique()
        detail = inventory.loc[inventory["series"].eq(series)].groupby("table")["path"].nunique()
        event_coverage.append((series, events, int(detail.get("candles", 0)), int(detail.get("trades", 0))))
    market_counts = pd.DataFrame(event_coverage, columns=["series", "events with markets", "events with candles",
                                                        "events with trades"])
    local_snapshot = utcnow().astimezone(ZoneInfo("America/New_York"))
    text = [
        "# Historical data availability and quality",
        f"Snapshot measured {local_snapshot:%Y-%m-%d %H:%M %Z}. "
        "Calendar timestamps are UTC unless a column is a contract or climate date.",
        f"Raw cache uses {raw_bytes / 2**20:,.1f} MiB, including request manifests. "
        "File-level coverage, sizes, and counts are in `data/metadata/inventory.parquet`.",
        _markdown(layer_totals),
        "Observation checks cover station identifiers, UTC partitions, native minute timestamps and keys. "
        "Forecast checks cover valid timestamps, initialization-to-lead arithmetic and run keys.",
        _markdown(checked),
        "## Acquired observation coverage",
        "First and last timestamps bound acquired records. Gaps can exist between the endpoints.",
        _markdown(_span(observations, ["source", "station"])),
        "## Native one-minute temperature completeness",
        "The denominator is the full UTC calendar for each month with a normalized file, including "
        "the partial edge of a download window. Months with no file are absent from this denominator. "
        "Good months have at least 90% of native temperature minutes.",
        _markdown(measured.reset_index()),
        "## Variable completeness by observation source",
        "The denominator is the number of reports. Monthly and hourly detail is in the audited Parquet tables.",
        _markdown(variable_summary),
        "## Forecast, market, and target products",
        "A forecast period is covered when archived points were acquired. Native-run samples can be sparse. "
        "Market-price coverage describes acquired candles and trades, while contract inventories can extend beyond it.",
        _markdown(_span(products, ["table", "source", "model", "series"]).fillna("")),
        _markdown(market_counts.sort_values("series")),
        "## Download issues and source limits",
        "The journal counts attempts, including failures recovered later. The separate issue log contains the affected URLs and partitions.",
        _markdown(issue_table),
        "The minute archive does not publish METAR ceilings or station receipt times. The METAR/SPECI archive provides cloud "
        "and visibility fields where reported. Hourly index settlement values come from Kalshi contract metadata. "
        "Historical order book snapshots and the continuous canonical NYC Weather Index were unavailable through the public routes used.",
        "The daily maximum from sampled temperatures, NWS CLI maximum, NOAA GHCN-Daily maximum, and "
        "Kalshi-reported expiration value each retain their own origin and availability.",
    ]
    atomic(Path(destination), lambda p: p.write_text("\n\n".join(text) + "\n", encoding="utf-8"))
