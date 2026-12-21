"""Storage and availability conventions for ECMWF IFS HRES Single Runs."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .store import atomic

MODEL = "ifs"
API_MODEL = "ecmwf_ifs"
TARGET = "KNYC"
ARCHIVE_START = pd.Timestamp("2024-03-14", tz="UTC")
ARCHIVED_OPERATIONAL_START = pd.Timestamp("2026-04-02", tz="UTC")
HOUR = pd.Timedelta(hours=1)
CYCLE_HOURS = (0, 6, 12, 18)
TEMP = "temperature_2m"
EXTRA = (
    "dew_point_2m", "shortwave_radiation", "cloud_cover", "wind_speed_10m",
    "wind_direction_10m", "relative_humidity_2m", "surface_pressure", "precipitation",
    "wind_gusts_10m", "boundary_layer_height", "direct_radiation", "terrestrial_radiation",
    "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "snow_depth", "snowfall",
    "soil_temperature_0cm", "soil_moisture_0_to_1cm",
)
UNITS = dict(zip((TEMP, *EXTRA), (
    "°C", "°C", "W/m²", "%", "km/h", "°", "%", "hPa", "mm", "km/h", "m",
    "W/m²", "W/m²", "%", "%", "%", "m", "cm", "°C", "m³/m³",
), strict=True))
KEY = ["initialization_time_utc", "station_id", "variable", "forecast_lead_hours"]
COLUMNS = [
    "station_id", "model", "initialization_time_utc", "available_time_utc", "valid_time_utc",
    "forecast_lead_hours", "variable", "value", "unit", "latitude", "longitude", "availability_basis",
]


def archive_root(root):
    return root / "normalized/nwp_single_runs"


def archive_paths(root, first, last):
    base = archive_root(root) / f"model={MODEL}"
    return tuple(p for p in sorted(base.glob("month=*/rows.parquet"))
                 if f"month={first:%Y-%m}" <= p.parent.name <= f"month={last:%Y-%m}")


def save_rows(root, rows):
    written = []
    for month, block in rows.groupby(rows.initialization_time_utc.dt.strftime("%Y-%m")):
        path = archive_root(root) / f"model={MODEL}" / f"month={month}" / "rows.parquet"
        if path.exists():
            old = pd.read_parquet(path)
            block = pd.concat([block, old], ignore_index=True)
        block = block.drop_duplicates(KEY).sort_values(KEY)
        atomic(path, lambda stage: block[COLUMNS].to_parquet(stage, index=False))
        written.append(block)
    return written


def available(init, lag_hours):
    if init < ARCHIVED_OPERATIONAL_START:
        return pd.NaT, "retrospective"
    return init + lag_hours * HOUR, "estimated"


def normalize_types(rows):
    rows["forecast_lead_hours"] = rows.forecast_lead_hours.astype("int16")
    rows["value"] = rows.value.astype("float32")
    for key in ("initialization_time_utc", "valid_time_utc", "available_time_utc"):
        rows[key] = pd.to_datetime(rows[key], utc=True)
    return rows[COLUMNS]


def response_rows(payload, job, points, lag_hours):
    """Validate a single run's response and retain only finite, on-grid values."""
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(job.stations):
        raise ValueError("Unexpected number of locations")
    ids = [location.get("location_id", i) for i, location in enumerate(locations)]
    if sorted(ids) != list(range(len(job.stations))):
        raise ValueError("Unexpected location identifiers")
    at, basis = available(job.init, lag_hours)
    blocks = []
    for location_id, location in zip(ids, locations, strict=True):
        station = job.stations[location_id]
        if location["utc_offset_seconds"] != 0:
            raise ValueError("Expected UTC hourly timestamps")
        hourly, units = location["hourly"], location["hourly_units"]
        times = pd.DatetimeIndex(pd.to_datetime(hourly["time"], utc=True))
        leads = (times - job.init) / HOUR
        if times.hasnans or times.has_duplicates or (leads % 1 != 0).any():
            raise ValueError("Invalid hourly timestamps")
        for var in job.fields:
            if var not in hourly:
                continue
            values = np.array(hourly[var], dtype="float32")
            mask = np.isfinite(values) & (leads >= 0) & (leads < job.hours)
            if not mask.any():
                continue
            if units.get(var) != UNITS[var]:
                raise ValueError(f"Unexpected unit for {var}")
            point = points.loc[station]
            blocks.append(pd.DataFrame(dict(
                station_id=station, model=MODEL, initialization_time_utc=job.init,
                available_time_utc=at, availability_basis=basis, valid_time_utc=times[mask],
                forecast_lead_hours=leads[mask], variable=var, value=values[mask], unit=units[var],
                latitude=point.latitude, longitude=point.longitude,
            )))
    return normalize_types(pd.concat(blocks, ignore_index=True)) if blocks else pd.DataFrame(columns=COLUMNS)


@lru_cache(maxsize=256)
def known_units(encoded):
    return json.loads(encoded) if isinstance(encoded, str) else {}


def legacy_rows(root, points, first, last, hours, lag_hours, *, variables=(TEMP, *EXTRA)):
    """Reuse the repository's matching, already-normalized initialized runs."""
    base = root / "normalized/nwp/source=open_meteo_single" / f"model={MODEL}"
    for path in sorted(base.glob("month=*/rows.parquet")):
        if not f"month={first:%Y-%m}" <= path.parent.name <= f"month={last:%Y-%m}":
            continue
        columns = set(pq.read_schema(path).names)
        names = [name for name in variables if name in columns]
        take = ["station", "init_at", "valid_at", "provider_model", "units_json", *names]
        if "available_at" in columns:
            take.append("available_at")
        rows = pd.read_parquet(path, columns=take)
        rows = rows.loc[rows.provider_model.eq(API_MODEL) & rows.station.isin(points.index) &
                        rows.init_at.between(first, last)].copy()
        leads = (rows.valid_at - rows.init_at) / HOUR
        rows = rows.loc[leads.between(0, hours - 1) & (leads % 1 == 0)].copy()
        if rows.empty:
            continue
        rows["forecast_lead_hours"] = leads[rows.index]
        estimated = rows.init_at.ge(ARCHIVED_OPERATIONAL_START)
        rows["available_time_utc"] = (rows.init_at + lag_hours * HOUR).where(estimated)
        rows["availability_basis"] = np.where(estimated, "estimated", "retrospective")
        if "available_at" in rows:
            reported = rows.available_at.notna() & rows.available_at.ge(rows.init_at)
            rows.loc[reported, "available_time_utc"] = rows.loc[reported, "available_at"]
            rows.loc[reported, "availability_basis"] = "reported"
        rows = rows.rename(columns={"station": "station_id", "init_at": "initialization_time_utc",
                                    "valid_at": "valid_time_utc"})
        rows = rows.join(points[["latitude", "longitude"]], on="station_id")
        rows["model"] = MODEL
        pieces = []
        for name in names:
            good = np.isfinite(rows[name]) & rows.units_json.map(lambda units: known_units(units).get(name) == UNITS[name])
            if good.any():
                pieces.append(rows.loc[good].assign(variable=name, value=rows.loc[good, name], unit=UNITS[name])[COLUMNS])
        if pieces:
            yield normalize_types(pd.concat(pieces, ignore_index=True).drop_duplicates(KEY))
