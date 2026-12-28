"""Shared NBM point schema, product definitions, and timestamp checks."""

import numpy as np
import pandas as pd

AWS = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/blend/prod"
COG = "https://noaa-nbm-pds.s3.amazonaws.com"
TEXT = ("NBP", "NBH", "NBS", "NBE", "NBX")
COG_PRODUCTS = ("cog_qmd", "cog_core")
PRODUCTS = (*TEXT, "qmd", "core", *COG_PRODUCTS)
FIRST_DAY = "2020-05-18"
COG_FIRST_DAY = "2020-05-08"
RELEASES = (
    ("2020-02-19T12:00Z", "3.2"), ("2020-09-29T12:00Z", "4.0"),
    ("2023-01-17T12:00Z", "4.1"), ("2024-05-15T12:00Z", "4.2"),
    ("2025-05-27T12:00Z", "4.3"), ("2026-05-05T12:00Z", "5.0"),
    ("2026-07-28T12:00Z", "5.0.14"), ("2026-08-21T19:00Z", "5.0.15"), ("2026-11-03T12:00Z", "5.1"),
)
RELEASE_TIMES = tuple((pd.Timestamp(stamp), release) for stamp, release in reversed(RELEASES))
ASSUMED_HOURS = dict.fromkeys(TEXT, 2) | {"core": 3, "qmd": 12, "cog_core": 3, "cog_qmd": 12}
KEY = ["source", "source_object", "station", "grid_rank", "lead_minutes", "message_offset", "native_field",
       "statistic", "quantile", "threshold", "comparison", "window_start", "window_end"]
TIMES = ("init_at", "available_at", "source_modified_at", "valid_at", "window_start", "window_end")
COLUMNS = ["source", "source_object", "source_etag", "product", "model", "model_version", "version_basis",
           *TIMES, "availability_basis", "lead_minutes", "station", "station_latitude", "station_longitude",
           "station_elevation_m", "grid_id", "grid_rank", "grid_index", "grid_latitude", "grid_longitude",
           "grid_elevation_m", "grid_distance_km", "grid_resolution_km", "grid_is_land", "grid_land_basis", "extraction",
           "message_offset", "native_field", "variable", "statistic", "quantile", "threshold", "threshold_unit", "comparison",
           "native_value", "native_unit", "value", "unit"]


def as_utc(value):
    return pd.Timestamp(value).tz_localize("UTC") if pd.Timestamp(value).tzinfo is None else pd.Timestamp(value).tz_convert("UTC")


def field_selected(selection, variable, statistic, quantile=None):
    if not selection:
        return True
    return (("variables" not in selection or variable in selection["variables"])
            and ("statistics" not in selection or statistic in selection["statistics"])
            and (statistic != "quantile" or "quantiles" not in selection or quantile in selection["quantiles"]))


def version(init, embedded=None):
    scheduled = next((v for date, v in RELEASE_TIMES if init >= date), "unknown")
    if embedded and not (scheduled.startswith("5.0.") and embedded == "5.0"):
        return embedded, "bulletin_header"
    return scheduled, "operational_change_calendar"


def provenance(init, product, url, modified=None, etag=None, *, fetched_at=None, embedded=None):
    observed = as_utc(modified) if modified else pd.NaT
    if pd.notna(observed) and observed > init:
        available, basis = observed, "archive_last_modified"
    else:
        available, basis = init + pd.Timedelta(hours=ASSUMED_HOURS[product]), "assumed_latency"
        if fetched_at is not None:
            available, basis = max(available, as_utc(fetched_at)), "first_seen_with_latency_floor"
    model_version, version_basis = version(init, embedded)
    return dict(init_at=init, available_at=available, source_modified_at=observed, availability_basis=basis,
                model="nbm", model_version=model_version, version_basis=version_basis, product=product,
                source=("noaa_nbm_aws" if url.startswith(AWS) else
                        "noaa_nbm_cog" if url.startswith(COG) else "noaa_nbm_nomads"),
                source_object=url, source_etag=etag)


def station_metadata(point):
    return dict(station=point.station, station_latitude=point.latitude, station_longitude=point.longitude,
                station_elevation_m=getattr(point, "elevation_m", np.nan))


def records(rows):
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for name in TIMES:
        frame[name] = pd.to_datetime(frame[name], utc=True).astype("datetime64[ns, UTC]")
    for name in ("quantile", "threshold", "native_value", "value", "station_latitude", "station_longitude",
                 "station_elevation_m", "grid_latitude", "grid_longitude", "grid_elevation_m",
                 "grid_distance_km", "grid_resolution_km"):
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype("float64")
    for name in ("grid_rank", "grid_index", "lead_minutes"):
        frame[name] = frame[name].astype("Int32")
    frame["message_offset"] = frame.message_offset.astype("Int64")
    frame["grid_is_land"] = frame.grid_is_land.astype("boolean")
    for name in set(COLUMNS) - set(TIMES) - set(frame.select_dtypes(include=["number", "boolean"]).columns):
        frame[name] = frame[name].astype("string")
    validate(frame)
    return frame


def validate(frame):
    required = ["source_object", "station", "native_field", "model_version", "product", "lead_minutes",
                "init_at", "available_at", "valid_at", "value"]
    if frame[required].isna().any().any() or not np.isfinite(frame.value).all() or frame.duplicated(KEY).any():
        raise ValueError("Missing required values, nonfinite forecast values, or duplicate NBM keys")
    if (frame.available_at.le(frame.init_at) | frame.lead_minutes.lt(0)
            | frame.valid_at.ne(frame.init_at + pd.to_timedelta(frame.lead_minutes.astype("int64"), unit="m"))
            | (frame.window_start.isna() != frame.window_end.isna())
            | frame.window_end.lt(frame.window_start)).any():
        raise ValueError("Invalid NBM availability, valid time, lead, or window")
    recorded = frame.availability_basis.eq("archive_last_modified")
    if (frame.loc[recorded, "source_modified_at"].isna().any()
            or frame.loc[recorded, "available_at"].ne(frame.loc[recorded, "source_modified_at"]).any()
            or not frame.availability_basis.isin(["archive_last_modified", "assumed_latency",
                                                 "first_seen_with_latency_floor"]).all()):
        raise ValueError("Invalid NBM issuance availability provenance")
    q = frame.loc[frame.statistic.eq("quantile"), "quantile"]
    p = frame.loc[frame.statistic.eq("probability") & frame.unit.eq("percent"), "value"]
    if not q.between(0, 1).all() or not p.between(0, 100).all():
        raise ValueError("Invalid NBM quantile level or probability")
