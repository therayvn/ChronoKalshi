"""Summaries for coverage, data quality, and measured archive costs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import archive
from .schema import FIRST_DAY, PRODUCTS, as_utc, version
from .storage import Storage, directory, read_month

SUCCESS = {"downloaded", "partial_stations"}


def inventory(root, start, end):
    paths = sorted((Path(root) / "nbm/inventory").glob("aws_days_*.parquet"))
    blocks = [pd.read_parquet(path) for path in paths]
    if not blocks:
        return pd.DataFrame(columns=["day", "prefix_available"])
    rows = pd.concat(blocks, ignore_index=True).drop_duplicates("day", keep="last")
    return rows.loc[rows.day.ge(start) & rows.day.lt(end)].sort_values("day")


def audit(root, start, end, products=PRODUCTS):
    """Read a month at a time, retaining aggregate coverage plus run/object statuses."""
    root, start, end = Path(root), as_utc(start), as_utc(end)
    cols = ["init_at", "available_at", "valid_at", "model_version", "station", "variable", "statistic",
            "grid_rank", "lead_minutes", "value", "unit", "window_start", "window_end"]
    tables = {key: [] for key in ("runs", "features", "stations", "horizons", "manifest", "quality", "cells")}
    manifest_cols = ["init_at", "product", "source", "source_object", "status", "lead_hours", "object_bytes",
                     "selected_bytes", "payload_bytes", "native_leads", "seconds", "rows", "checked_at",
                     "fields", "transfer", "detail", "signature"]
    if not root.is_dir():
        return {name: pd.DataFrame() for name in tables}
    with Storage(root).lock:
        for product in products:
            for month in archive.partition_months(root, product):
                first = max(start, month.tz_localize("UTC"))
                last = min(end, month.tz_localize("UTC") + pd.offsets.MonthBegin())
                if first >= last:
                    continue
                # Forecast rows are bounded to one UTC day, even for full-density QMD.
                for day in pd.date_range(first.floor("D"), last.ceil("D"), freq="D", inclusive="left"):
                    rows = read_month(root, product, month, start=max(first, day),
                                      end=min(last, day + pd.Timedelta(days=1)), columns=cols)
                    if rows.empty:
                        continue
                    invalid = (~np.isfinite(rows.value)
                               | rows.available_at.le(rows.init_at) | rows.available_at.isna()
                               | rows.valid_at.ne(rows.init_at + pd.to_timedelta(rows.lead_minutes.astype("int64"), unit="m"))
                               | rows.window_start.isna().ne(rows.window_end.isna())
                               | rows.window_start.gt(rows.window_end))
                    probability = rows.statistic.eq("probability") & rows.unit.eq("percent")
                    invalid |= probability & ~rows.value.between(0, 100)
                    tables["quality"].append(pd.DataFrame({"rows": [len(rows)], "invalid": [int(invalid.sum())],
                                                           "day": [day]}).assign(product=product))
                    rows = rows.loc[rows.grid_rank.eq(0)]
                    for name, keys in (
                            ("runs", ["model_version", "init_at"]),
                            ("features", ["model_version", "variable", "statistic", "unit"]),
                            ("stations", ["station"]),
                            ("horizons", ["model_version", "lead_minutes"])):
                        block = rows.groupby(keys, dropna=False).agg(
                            runs=("init_at", "nunique"), rows=("init_at", "size"),
                            first_init=("init_at", "min"), last_init=("init_at", "max")).reset_index()
                        tables[name].append(block.assign(product=product, day=day))
                    tables["cells"].append(pd.DataFrame({
                        "station_lead_runs": [len(rows[["init_at", "station", "lead_minutes"]].drop_duplicates())],
                        "series_lead_runs": [len(rows[["init_at", "variable", "statistic", "lead_minutes"]].drop_duplicates())],
                        "stations": [rows.station.nunique()],
                        "rows": [len(rows)], "day": [day], "product": [product],
                    }))
            for month in archive.partition_months(root, product, manifest=True):
                if month.tz_localize("UTC") >= end or month.tz_localize("UTC") + pd.offsets.MonthBegin() <= start:
                    continue
                rows = read_month(root, product, month, manifest=True, start=start, end=end, columns=manifest_cols)
                if not rows.empty:
                    tables["manifest"].append(rows)
    result = {name: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame() for name, parts in tables.items()}
    attempts = result["manifest"]
    if not attempts.empty:
        result["manifest"] = (attempts.sort_values("checked_at").drop_duplicates(
            ["init_at", "product", "source", "source_object"], keep="last"))
    return result


def totals(frame, keys):
    if frame.empty:
        return frame
    return frame.groupby(keys, dropna=False, as_index=False).agg(
        runs=("runs", "sum"), rows=("rows", "sum"), first_init=("first_init", "min"), last_init=("last_init", "max"))


def indexed_features(root, start, end):
    """Summarize actual GRIB index contents from exact dry runs."""
    blocks = []
    for path in sorted((Path(root) / "nbm/plans").glob("*.parquet")):
        plan = pd.read_parquet(path)
        if not {"transfer", "fields"} <= set(plan):
            continue
        plan = plan.loc[plan.init_at.ge(as_utc(start)) & plan.init_at.lt(as_utc(end))
                        & plan.transfer.eq("ranges") & plan.fields.notna() & plan.fields.ne("")]
        if not plan.empty:
            blocks.append(plan[["product", "init_at", "lead_hours", "fields"]])
    if not blocks:
        return pd.DataFrame()
    fields = pd.concat(blocks, ignore_index=True).drop_duplicates()
    fields["model_version"] = fields.init_at.map(lambda stamp: version(stamp)[0])
    fields["field"] = fields.fields.str.split(",")
    fields = fields.explode("field", ignore_index=True)
    return fields.groupby(["product", "model_version", "field"], as_index=False).agg(
        initializations=("init_at", "nunique"), sampled_leads=("lead_hours", "nunique"))


def product_storage(root, start=None, end=None):
    rows = []
    for product in PRODUCTS:
        forecast_bytes = manifest_bytes = files = 0
        for manifest in (False, True):
            for month in archive.partition_months(Path(root), product, manifest=manifest):
                paths = {p for legacy in (False, True)
                         for p in directory(root, product, month, manifest=manifest, legacy=legacy).glob("*.parquet")}
                for path in paths:
                    day = path.stem.removeprefix("compact-")[:8]
                    if start is not None and day < as_utc(start).strftime("%Y%m%d"):
                        continue
                    if end is not None and day >= as_utc(end).ceil("D").strftime("%Y%m%d"):
                        continue
                    if manifest:
                        manifest_bytes += path.stat().st_size
                    else:
                        forecast_bytes += path.stat().st_size
                        files += 1
        if files or manifest_bytes:
            rows.append({"product": product, "forecast_bytes": forecast_bytes, "manifest_bytes": manifest_bytes,
                         "files": files})
    return pd.DataFrame(rows, columns=["product", "forecast_bytes", "manifest_bytes", "files"])


def cost_projection(root, tables, start, end, *, mb_per_second=10.0, workers=6):
    """Scale measured station files and payloads using each sampled run's listed native lead count."""
    runs, manifest, cells = (tables[name] for name in ("runs", "manifest", "cells"))
    if runs.empty or manifest.empty or cells.empty:
        return pd.DataFrame()
    measured = product_storage(root, start, end)
    archive_days = inventory(root, as_utc(FIRST_DAY), as_utc(end))
    listed_days = set(archive_days.loc[archive_days.prefix_available.eq(True), "day"])
    sampled = manifest.loc[manifest.status.isin(SUCCESS)].copy()
    sampled = sampled.sort_values(["rows", "checked_at"]).drop_duplicates(
        ["product", "init_at", "source_object"], keep="last")
    if sampled.empty:
        return pd.DataFrame()
    listed = manifest.groupby(["product", "init_at", "source"], dropna=False).native_leads.transform("max")
    sampled["native_leads"] = sampled.native_leads.fillna(listed)
    samples = sampled.groupby(["product", "init_at"], as_index=False).agg(
        raw_bytes=("object_bytes", "sum"), selected_bytes=("selected_bytes", "sum"),
        payload_bytes=("payload_bytes", lambda x: x.sum(min_count=1)),
        worker_seconds=("seconds", "sum"), native_leads=("native_leads", "max"),
        measured_leads=("lead_hours", "nunique"))
    samples["lead_multiplier"] = (samples.native_leads / samples.measured_leads.replace(0, np.nan)).clip(lower=1)
    samples["model_version"] = samples.init_at.map(lambda stamp: version(stamp)[0])
    versions = pd.Series([version(day + pd.Timedelta(hours=hour))[0]
                          for day in sorted(listed_days) for hour in range(24)]).value_counts()
    output = []
    for product, group in samples.groupby("product"):
        station_runs = cells.loc[cells["product"].eq(product)]
        stations = tables["stations"].loc[tables["stations"]["product"].eq(product), "station"].nunique()
        usage = measured.loc[measured["product"].eq(product)]
        if usage.empty:
            continue
        point_bytes = int(usage.forecast_bytes.iat[0])
        meta_bytes = int(usage.manifest_bytes.iat[0])
        storage_bytes = point_bytes + meta_bytes
        counts = runs.loc[runs["product"].eq(product)].init_at.nunique()
        factor = group.lead_multiplier.fillna(1)
        native_run_equivalents = group.assign(factor=factor).groupby("model_version").factor.mean()
        projected = sum(versions.get(v, 0) * native_run_equivalents.get(v, factor.mean()) for v in versions.index)
        raw_est = group.assign(raw=group.raw_bytes * factor).groupby("model_version").raw.mean()
        down = group.payload_bytes.fillna(group.selected_bytes)
        download_est = group.assign(down=down * factor).groupby("model_version").down.mean()
        decode = group.assign(seconds=group.worker_seconds * factor).groupby("model_version").seconds.mean()
        raw_archive = sum(versions[v] * raw_est.get(v, (group.raw_bytes * factor).mean()) for v in versions.index)
        transfer = sum(versions[v] * download_est.get(v, (down * factor).mean()) for v in versions.index)
        worker_seconds = sum(versions[v] * decode.get(v, (group.worker_seconds * factor).mean()) for v in versions.index)
        output.append(dict(
            product=product, sampled_runs=counts, sampled_archive_versions=group.model_version.nunique(),
            observed_daily_prefixes=len(listed_days), sampled_raw_bytes=int(group.raw_bytes.sum()),
            sampled_download_bytes=int(down.sum()), sampled_station_bytes=point_bytes, sampled_manifest_bytes=meta_bytes,
            bytes_per_initialization=storage_bytes / max(1, counts),
            bytes_per_station=point_bytes / max(1, stations),
            bytes_per_station_lead_run=point_bytes / max(1, station_runs.station_lead_runs.sum()),
            bytes_per_feature_lead_run=point_bytes / max(1, station_runs.series_lead_runs.sum()),
            bytes_per_scalar=point_bytes / max(1, station_runs.rows.sum()),
            projected_raw_bytes=int(raw_archive), projected_download_bytes=int(transfer),
            projected_persistent_bytes=int(storage_bytes / max(1, counts) * projected),
            transfer_hours=transfer / (mb_per_second * 3_600_000_000),
            parallel_worker_hours=worker_seconds / (3600 * workers),
        ))
    return pd.DataFrame(output)


def probability_formats(rows):
    """Compare Zstd sizes of the same probability value/provenance panel."""
    rows = rows.loc[rows.statistic.isin(["probability", "quantile", "mean", "stddev"])]
    if rows.empty:
        return pd.DataFrame()
    base = ["product", "model_version", "source_object", "source_etag", "init_at", "available_at", "station",
            "valid_at", "window_start", "window_end", "grid_rank"]
    series = ["variable", "statistic", "quantile", "threshold", "threshold_unit", "comparison", "unit", "native_field"]
    long = rows[base + series + ["value"]].copy()
    long["value"] = long.value.astype("float32")
    # Make an explicit row key without losing null windows or source ETags.
    long["window"] = long.groupby(base, sort=False, dropna=False).ngroup()
    long["field"] = long.groupby(series, sort=False, dropna=False).ngroup()
    if long.duplicated(["window", "field"]).any():
        raise ValueError("Probability benchmark requires one value per native series and window")
    catalog = long[["field", *series]].drop_duplicates("field")
    wide = long.pivot(index="window", columns="field", values="value").add_prefix("value_").reset_index()
    wide = long[["window", *base]].drop_duplicates("window").merge(wide, on="window", validate="one_to_one")

    def compressed(frame):
        buffer = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), buffer, compression="zstd")
        return buffer.getvalue().size

    return pd.DataFrame({"format": ["Long", "Wide with field catalog"],
                         "zstd_bytes": [compressed(long[base + series + ["value"]]), compressed(wide) + compressed(catalog)],
                         "values": [len(rows)] * 2})


def monitor(storage, start, end, products, *, min_hourly_completeness=0.0):
    data = audit(storage.root, start, end, products)
    with storage.lock:
        usage = storage.usage()
    print(f"NBM storage {usage:,}/{storage.limit:,} bytes including derived files. "
          f"Forecast reserve {storage.reserve:,} bytes.")
    for name in ("quality", "manifest"):
        records = data[name]
        if not records.empty:
            summary = (records.groupby("product")[["rows", "invalid"]].sum() if name == "quality" else
                       records.groupby(["product", "status"]).init_at.nunique().rename("runs"))
            print(summary.to_string())
    bad = data["manifest"]
    failed = not bad.empty and bad.status.isin(["download_failed", "inventory_failed", "storage_deferred"]).any()
    invalid = not data["quality"].empty and data["quality"].invalid.sum() > 0
    mature = min(end, pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=3))
    expected = len(pd.date_range(start, mature, freq="h", inclusive="left")) if mature > start else 0
    incomplete = False
    if expected:
        runs = data["runs"]
        for product in sorted(set(products) & {"core", "NBH", "NBS"}):
            observed = 0 if runs.empty else runs.loc[runs["product"].eq(product) & runs.init_at.lt(mature)].init_at.nunique()
            print(f"{product} mature UTC initialization coverage {observed:,}/{expected:,}")
            incomplete |= observed / expected < min_hourly_completeness
    return int(usage >= storage.limit or failed or invalid or incomplete)
