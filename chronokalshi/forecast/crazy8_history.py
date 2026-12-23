"""Cache the four Open-Meteo Historical Forecast products at Central Park."""

from pathlib import Path
from time import sleep

from filelock import FileLock
import numpy as np
import pandas as pd
import requests

from ..nwp import OPEN_METEO, open_meteo_frame
from ..store import atomic


HISTORICAL = "Historical API / Potential Look-Ahead Bias"
# Open-Meteo's documented start dates and native output cadence. The endpoint
# serves an hourly series even for AIFS. Inventory reports actual finite coverage.
MODELS = {
    "aifs": ("ECMWF AIFS Single", "ecmwf_aifs025_single", "2025-02-20", 360),
    "ifs": ("ECMWF IFS HRES", "ecmwf_ifs", "2017-01-01", 60),
    "hrrr": ("NOAA HRRR", "gfs_hrrr", "2018-01-01", 60),
    "gfs": ("NOAA GFS", "gfs_global", "2021-03-23", 60),
}
FIELDS = ["valid_at", "temp_f", "model_latitude", "model_longitude"]
HOUR = pd.Timedelta(hours=1)


def historical_name(model):
    return f"{MODELS[model][0]} · {HISTORICAL}"


def cached_history(lake, model):
    base = lake / f"normalized/nwp/source=open_meteo_history/model={model}"
    provider = MODELS[model][1]
    parts = [pd.read_parquet(path, columns=FIELDS, filters=[("station", "==", "KNYC"),
             ("provider_model", "==", provider)]) for path in sorted(base.glob("month=*/rows.parquet"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FIELDS)


def missing_windows(expected, present):
    """Return only contiguous UTC dates with missing hours, in bounded requests."""
    gaps = expected.difference(present).normalize().unique()
    if gaps.empty:
        return
    groups = np.split(gaps, np.flatnonzero(gaps[1:] - gaps[:-1] != pd.Timedelta(days=1)) + 1)
    for group in groups:
        for first in range(0, len(group), 90):
            yield group[first], group[min(first + 89, len(group) - 1)]


def request_history(session, point, model, first, last):
    _, provider, _, cadence = MODELS[model]
    params = dict(latitude=point.latitude, longitude=point.longitude, elevation="nan", cell_selection="nearest",
                  models=provider, hourly="temperature_2m", timezone="GMT", temperature_unit="celsius",
                  start_date=first.date().isoformat(), end_date=last.date().isoformat())
    for attempt in range(3):
        response = session.get(OPEN_METEO, params=params, timeout=20)
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
            break
        sleep(2 ** attempt)
    if not response.ok:
        raise ValueError(f"HTTP {response.status_code}: {response.text[:250]}")
    payload = response.json()
    expected = pd.date_range(first, last + pd.Timedelta(days=1), freq="h", inclusive="left")
    actual = pd.DatetimeIndex(pd.to_datetime(payload["hourly"]["time"], utc=True))
    if payload["utc_offset_seconds"] != 0 or not actual.equals(expected):
        raise ValueError("Open-Meteo returned a different time grid")
    if not payload["hourly_units"]["temperature_2m"].endswith("C"):
        raise ValueError("Open-Meteo returned a different temperature unit")
    parsed = open_meteo_frame(payload, point.to_frame().T, "open_meteo_history", model, provider,
                              pd.Timestamp.now(tz="UTC"), native_minutes=cadence)
    return parsed[FIELDS].set_index("valid_at").reindex(expected).rename_axis("valid_at").reset_index()


def trajectories(lake, through, *, download=True):
    """Load normalized data first, then fill uncovered dates in a KNYC-only cache."""
    lake = Path(lake)
    point = pd.read_parquet(lake / "metadata/stations.parquet").set_index("station", drop=False).loc["KNYC"]
    cache_dir = lake / "forecast/cache/crazy8_history"
    if download:
        cache_dir.mkdir(parents=True, exist_ok=True)
    stop = pd.Timestamp(through, tz="UTC") + pd.Timedelta(days=1)
    paths, coverage, errors = {}, [], []
    with requests.Session() as session:
        for model, (name, provider, start, cadence) in MODELS.items():
            expected = pd.date_range(pd.Timestamp(start, tz="UTC"), stop, freq="h", inclusive="left")
            existing = cached_history(lake, model)
            cache = cache_dir / f"{provider}_{point.latitude:g}_{point.longitude:g}.parquet"
            if download:
                with FileLock(f"{cache}.lock"):
                    downloaded = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=FIELDS)
                    present = pd.DatetimeIndex(pd.to_datetime(existing.loc[existing.temp_f.notna(), "valid_at"],
                                                              utc=True)).union(
                        pd.DatetimeIndex(pd.to_datetime(downloaded.valid_at, utc=True)))
                    for first, last in missing_windows(expected, present):
                        try:
                            block = request_history(session, point, model, first, last)
                        except (requests.RequestException, ValueError, KeyError) as problem:
                            errors.append(dict(model=historical_name(model), start=first.date(), end=last.date(),
                                               error=str(problem)))
                            if isinstance(problem, requests.RequestException):
                                break
                            continue
                        downloaded = pd.concat([p for p in (downloaded, block) if not p.empty], ignore_index=True)
                        atomic(cache, lambda path: downloaded.to_parquet(path, index=False))
            else:
                downloaded = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=FIELDS)
            tables = [p.dropna(subset=["temp_f"]) for p in (existing, downloaded) if not p.empty]
            finite = (pd.concat(tables).drop_duplicates("valid_at").set_index("valid_at").sort_index()
                      if tables else pd.DataFrame(columns=FIELDS[1:], index=pd.DatetimeIndex([], tz="UTC")))
            finite = finite.loc[finite.index.intersection(expected)]
            paths[model] = finite.temp_f.reindex(expected).astype(float)
            coverage.append(dict(model=historical_name(model), provider=provider, documented_start=start,
                                 through=through, first_valid=finite.index.min(), last_valid=finite.index.max(),
                                 expected_hours=len(expected), finite_hours=len(finite),
                                 missing_hours=len(expected) - len(finite),
                                 complete_utc_days=int(paths[model].notna().resample("D").sum().eq(24).sum()),
                                 native_minutes=cadence, station_latitude=point.latitude,
                                 station_longitude=point.longitude, product_grid="; ".join(
                                     f"{lat:.4f}, {lon:.4f}" for lat, lon in finite[
                                         ["model_latitude", "model_longitude"]].drop_duplicates().itertuples(index=False))))
    return paths, pd.DataFrame(coverage), pd.DataFrame(errors, columns=["model", "start", "end", "error"])
