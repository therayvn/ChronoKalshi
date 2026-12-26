"""Backfill the NYC station network with initialized NOAA HRRR CONUS runs."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import hrrr_zarr
from .nwp import GRIB_FIELDS, grib_points, grib_url, indexed_ranges, nwp_partitions, station_points
from .store import utcnow

LOG = logging.getLogger(__name__)
GRIB_SOURCE = "noaa_hrrr_grib"
EXTENDED_CYCLES = (0, 6, 12, 18)
PRESSURE_FIELDS = {"temperature_850hPa", "wind_u_850hPa", "wind_v_850hPa"}
FIELDS = tuple(dict.fromkeys([
    *hrrr_zarr.NATIVE_FIELDS, *GRIB_FIELDS.values(), "snowfall_run_accumulation",
]))
DEFAULT_FIELDS = (
    "temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_u_10m", "wind_v_10m",
    "wind_gusts_10m", "surface_pressure", "shortwave_radiation", "longwave_radiation",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "boundary_layer_height", "surface_temperature", "soil_moisture_availability",
    "precipitation", "snow_depth", "snowfall_run_accumulation",
)
KEYS = ["init_at", "lead_minutes", "station"]


def forecast_hours(init):
    """Operational CONUS schedule in the Crazy 8 training period (HRRR v4)."""
    return range(49 if init.hour in EXTENDED_CYCLES else 19)


def archive_bytes(lake, url, byte_range=None):
    """Keep only extracted points on disk. A selected GRIB message is read in memory."""
    headers = {}
    if byte_range is not None:
        first, last = byte_range
        headers["Range"] = f"bytes={first}-" + (str(last) if last is not None else "")
    with lake.session.get(url, headers=headers, timeout=(12, 60), stream=True) as response:
        if response.status_code == 404:
            return None
        response.raise_for_status()
        if byte_range is not None:
            content_range = response.headers.get("Content-Range", "")
            received, _, size = content_range.partition("/")
            if last is None and size.isdigit():
                last = int(size) - 1
            if response.status_code != 206 or last is None or received != f"bytes {first}-{last}":
                raise ValueError(f"Invalid GRIB byte range {content_range!r} at {url}")
        data = response.content
        if byte_range is not None and len(data) != last - first + 1:
            raise ValueError(f"Truncated GRIB message at {url}")
        return data


def noaa_points(lake, points, init, lead, fields, grid_cache):
    values, units, steps = {}, {}, {}
    for family in ("sfc", "prs"):
        remaining = fields.difference(values)
        if not remaining or (family == "prs" and not remaining.intersection(PRESSURE_FIELDS)):
            break
        url = grib_url("hrrr", init, init.hour, lead, "deterministic", family)
        index = archive_bytes(lake, url + ".idx")
        if index is None:
            continue
        for name, (first, last, step) in indexed_ranges(
                index.decode("ascii").splitlines(), remaining, hrrr_lead=lead).items():
            message = archive_bytes(lake, url, (first, last))
            if message is None:
                continue
            data, coords, unit = grib_points(message, points, grid_cache)
            if not np.isfinite(data).any():
                continue
            values[name], nearest = data, coords
            # NOAA GRIB2 table 4.2-0-1 defines ASNOW in meters.
            units[name] = "m" if name == "snowfall_run_accumulation" else unit
            steps[name] = step
    if not values:
        return pd.DataFrame()
    if "temperature_2m" in values:
        values["temp_f"] = (values["temperature_2m"] - 273.15) * 1.8 + 32
        units["temp_f"] = "degF"
    return pd.DataFrame(values).assign(
        station=points.station, model_latitude=[p["lat"] for p in nearest],
        model_longitude=[(p["lon"] + 180) % 360 - 180 for p in nearest],
        init_at=init, valid_at=init + pd.Timedelta(hours=lead), lead_minutes=lead * 60,
        run_key=init.isoformat(), member="deterministic", model="hrrr", provider_model="hrrr",
        source=GRIB_SOURCE, product="native_forecast", ingested_at=utcnow(),
        units_json=json.dumps(units, sort_keys=True), grib_steps_json=json.dumps(steps, sort_keys=True),
    ).dropna(subset=list(values), how="all")


def existing_points(root, month, fields, stations):
    parts = []
    for source in (hrrr_zarr.SOURCE, GRIB_SOURCE):
        path = root / "normalized/nwp" / f"source={source}/model=hrrr/month={month}/rows.parquet"
        if not path.exists():
            continue
        schema = set(pq.read_schema(path).names)
        columns = [name for name in fields if name in schema]
        if not columns:
            continue
        provenance = "grib_steps_json" if source == GRIB_SOURCE else "zarr_arrays_json"
        extra = [provenance] if "precipitation" in columns and provenance in schema else []
        frame = pd.read_parquet(path, columns=[*KEYS, "member", "product", *columns, *extra])
        frame = frame.loc[frame.station.isin(stations) & frame.member.eq("deterministic")
                          & frame["product"].eq("native_forecast")]
        present = frame.set_index(KEYS)[columns].notna()
        if "precipitation" in columns:
            present["precipitation"] = False
            if extra:
                definitions = frame[provenance].dropna().unique()
                path_or_step = frame[provenance].map(
                    {value: json.loads(value).get("precipitation") for value in definitions}).astype("string")
                if source == GRIB_SOURCE:
                    hour = frame.lead_minutes // 60
                    valid = path_or_step.eq((hour - 1).astype(str) + "-" + hour.astype(str) + " hour acc fcst")
                    valid |= hour.eq(0) & path_or_step.isin(["0-0 day acc fcst", "0-0 hour acc fcst"])
                else:
                    valid = path_or_step.str.contains("/APCP_1hr_acc_fcst", regex=False, na=False)
                present["precipitation"] = frame.precipitation.notna().to_numpy() & valid.fillna(False).to_numpy(
                    dtype=bool)
        parts.append(present)
    if not parts:
        return pd.DataFrame(columns=fields)
    return pd.concat(parts).fillna(False).groupby(level=KEYS, sort=False).any()


def on_grid(frame, index, fields):
    return frame.reindex(index=index, columns=fields, fill_value=False).fillna(False).to_numpy(dtype=bool, copy=True)


def backfill(lake, stations, *, start, end, cycles=None, leads=None, field_names=None,
             stride=1, workers=12, refresh=False, coverage=False):
    fields = list(dict.fromkeys(field_names or DEFAULT_FIELDS))
    stations = list(dict.fromkeys(stations))
    cycles = sorted(set(cycles if cycles is not None else range(24)))
    if (set(fields).difference(FIELDS) or not set(cycles).issubset(range(24))
            or (leads is not None and not set(leads).issubset(range(49)))
            or stride < 1 or workers < 1):
        raise ValueError("Invalid HRRR fields, cycles, leads, stride or worker count")
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    if not pd.Timestamp("2020-12-02", tz="UTC") <= start < end:
        raise ValueError("Native backfill requires a valid interval in the HRRR v4 archive (since 2020-12-02)")
    days = pd.date_range(start, end, inclusive="left", freq=f"{stride}D")[::-1]
    points = station_points(lake, stations)
    grid = hrrr_zarr.grid_points(points)
    grid_cache = {}

    def download(init, required, filled):
        expected, missing = required.get_level_values("lead_minutes").unique().to_numpy(), ~filled
        if not missing.any() or coverage:
            return filled, [], []
        rows, errors = [], []
        positive = expected > 0
        remaining = missing.reshape(len(expected), len(stations), len(fields))
        zarr_fields = [name for name, needs in zip(fields, remaining[positive].any(axis=(0, 1)))
                       if needs and name in hrrr_zarr.NATIVE_FIELDS]
        if zarr_fields:
            try:
                zarr = hrrr_zarr.forecast_points(
                    init, points, grid, zarr_fields, lambda url, _: archive_bytes(lake, url),
                    leads=expected[positive & remaining.any(axis=(1, 2))],
                    field_paths=hrrr_zarr.NATIVE_FIELDS,
                )
                if len(zarr):
                    rows.append(zarr.assign(ingested_at=utcnow()))
                    filled |= on_grid(zarr.set_index(KEYS).reindex(columns=zarr_fields).notna(), required, fields)
            except Exception as error:
                errors.append(f"Zarr: {error}")
        for pos, needs in enumerate((~filled).reshape(len(expected), len(stations), len(fields)).any(axis=1)):
            needed = {name for name, absent in zip(fields, needs) if absent}
            if not needed:
                continue
            lead = int(expected[pos]) // 60
            try:
                grib = noaa_points(lake, points, init, lead, needed, grid_cache)
                if not grib.empty:
                    rows.append(grib)
                    values = grib.set_index("station").drop(columns=KEYS[:2]).reindex(columns=fields).notna()
                    filled[pos * len(stations):(pos + 1) * len(stations)] |= values.reindex(
                        stations, fill_value=False).to_numpy()
            except Exception as error:
                errors.append(f"GRIB f{lead:02}: {error}")
                if len(errors) >= 3:
                    break
        return filled, rows, errors

    expected_total = 0
    covered_total = np.zeros(len(fields), dtype=np.int64)
    runs = present_runs = complete_runs = 0
    temp_index = fields.index("temperature_2m") if "temperature_2m" in fields else None
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for month in days.strftime("%Y-%m").unique():
            existing = existing_points(lake.root, month, fields, stations)
            if refresh and not coverage:
                existing = existing.iloc[:0]
            dates = days[days.strftime("%Y-%m") == month]
            for first in range(0, len(dates), 3):
                jobs = []
                for day in dates[first:first + 3]:
                    for cycle in cycles:
                        init = day + pd.Timedelta(hours=cycle)
                        hours = [hour for hour in forecast_hours(init) if leads is None or hour in leads]
                        if hours:
                            index = pd.MultiIndex.from_product(
                                [[init], [h * 60 for h in hours], stations], names=KEYS)
                            jobs.append((init, index, on_grid(existing, index, fields)))
                batch = {}
                for (init, index, _), (filled, frames, errors) in zip(
                        jobs, pool.map(lambda job: download(*job), jobs), strict=True):
                    expected_total += len(index)
                    covered_total += filled.sum(axis=0)
                    if temp_index is not None:
                        runs += 1
                        present_runs += filled[:, temp_index].any()
                        complete_runs += filled[:, temp_index].all()
                    if errors:
                        failures += 1
                        lake.log("failed", source="hrrr_native", init=init, errors=errors)
                    for frame in frames:
                        batch.setdefault(str(frame.source.iat[0]), []).append(frame)
                for source, frames in batch.items():
                    nwp_partitions(lake, pd.concat(frames, ignore_index=True), source, "hrrr")
                if batch:
                    LOG.info("HRRR through %s UTC: %s rows written in this batch",
                             dates[min(first + 2, len(dates) - 1)].date(),
                             f"{sum(len(frame) for frames in batch.values() for frame in frames):,}")
            LOG.info("HRRR %s checked (%s cumulative station-leads)", month, f"{expected_total:,}")
    for field, count in zip(fields, covered_total, strict=True):
        LOG.info("%s: %s / %s native station-leads", field, f"{count:,}", f"{expected_total:,}")
    if temp_index is not None:
        LOG.info("Temperature runs: %s complete, %s partial, %s missing",
                 f"{complete_runs:,}", f"{present_runs - complete_runs:,}", f"{runs - present_runs:,}")
    return failures
