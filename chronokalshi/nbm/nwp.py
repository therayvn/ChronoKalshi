"""Publish NBH in the initialized station NWP layout used by model consumers."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import as_utc
from .storage import Storage, read_month, write_frame

MODEL = "nbh"
SOURCE = "noaa_nbm_nbh"
PRODUCT = "NBH"
BASE = Path(f"normalized/nwp/source={SOURCE}/model={MODEL}")
HOUR = pd.Timedelta(hours=1)
KEY = ["init_at", "valid_at", "station"]
UNITS = {
    "temperature_2m": "°C", "dew_point_2m": "°C", "relative_humidity_2m": "%",
    "cloud_cover": "%", "wind_speed_10m": "km/h", "wind_direction_10m": "°",
    "wind_gusts_10m": "km/h", "wind_u_10m": "m s-1", "wind_v_10m": "m s-1",
    "shortwave_radiation": "W/m²", "precipitation": "mm", "temp_f": "degF",
}


def paths(root, start, end):
    return tuple(path for path in sorted((Path(root) / BASE).glob("month=*/rows.parquet"))
                 if f"month={start:%Y-%m}" <= path.parent.name <= f"month={end:%Y-%m}")


def station_rows(native):
    if native.empty:
        return pd.DataFrame()
    native = native.loc[native.grid_rank.eq(0) & native.statistic.eq("deterministic")]
    native = native.loc[native.variable.isin(UNITS) & (native.variable.ne("precipitation") | native.native_field.eq("Q01"))]
    if native.empty:
        return pd.DataFrame()
    # Select one complete source object per cycle. A mirrored publication can
    # have a different release timestamp, even if the values are identical.
    objects = (native.groupby(["init_at", "source_object"], as_index=False)
               .agg(available_at=("available_at", "max"), stations=("station", "nunique")))
    chosen = (objects.sort_values(["stations", "available_at", "source_object"],
                                  ascending=[False, True, True], kind="stable")
              .drop_duplicates("init_at").set_index("init_at").source_object)
    native = native.loc[native.source_object.eq(native.init_at.map(chosen))].copy()
    metrics = native.loc[native.variable.eq("temperature_2m")].drop_duplicates(KEY)
    native = native.sort_values("native_field", kind="stable").drop_duplicates([*KEY, "variable"])
    values = native.pivot(index=KEY, columns="variable", values="value")
    for name in ("temperature_2m", "dew_point_2m"):
        if name in values:
            values[name] = (values[name] - 32) / 1.8
    for name in ("wind_speed_10m", "wind_gusts_10m"):
        if name in values:
            values[name] = values[name] * 1.852
    if "precipitation" in values:
        values["precipitation"] = values.precipitation * 25.4
    if {"wind_speed_10m", "wind_direction_10m"} <= set(values):
        speed, bearing = values.wind_speed_10m / 3.6, np.deg2rad(values.wind_direction_10m)
        values["wind_u_10m"] = -speed * np.sin(bearing)
        values["wind_v_10m"] = -speed * np.cos(bearing)
    values["temp_f"] = metrics.set_index(KEY).value
    values.columns.name = None
    fields = list(values)
    wide = values.astype("float32").reset_index()
    metadata = native.drop_duplicates("init_at").set_index("init_at")
    clocks = objects.set_index(["init_at", "source_object"]).available_at
    for name in ("availability_basis", "source_object", "source_etag", "model_version"):
        wide[name] = wide.init_at.map(metadata[name])
    wide["available_at"] = clocks.reindex(pd.MultiIndex.from_frame(wide[["init_at", "source_object"]])).array
    lead = (wide.valid_at - wide.init_at) / pd.Timedelta(minutes=1)
    if (wide.available_at.isna().any() or wide.available_at.le(wide.init_at).any()
            or not lead.mod(60).eq(0).all() or not lead.between(0, np.iinfo("int16").max).all()):
        raise ValueError("Invalid NBH publication time or hourly forecast projection")
    wide["lead_minutes"] = lead.astype("int16")
    return wide.assign(source=SOURCE, model=MODEL, product=PRODUCT, member="deterministic",
                       provider_model="nbm", run_key=wide.init_at.map(lambda stamp: stamp.isoformat()),
                       units_json=json.dumps({name: UNITS[name] for name in fields}, sort_keys=True))


def publish_month(storage, month):
    month = as_utc(month).normalize().replace(day=1)
    stop = month + pd.offsets.MonthBegin()
    columns = [*KEY, "available_at", "availability_basis", "source_object", "source_etag", "model_version",
               "native_field", "variable", "statistic", "value", "grid_rank"]
    target = storage.root / BASE / f"month={month:%Y-%m}" / "rows.parquet"
    with storage.lock:
        blocks = []
        for day in pd.date_range(month, stop, freq="D", inclusive="left"):
            native = read_month(storage.root, PRODUCT, month, start=day,
                                end=day + pd.Timedelta(days=1), columns=columns)
            if not (rows := station_rows(native)).empty:
                blocks.append(rows)
        if not blocks:
            return 0
        wide = pd.concat(blocks, ignore_index=True).sort_values(KEY, kind="stable")
        storage.commit({target: lambda stage: write_frame(stage, wide)}, forecast=True)
    return wide.init_at.nunique()


def publish(root, start, end, *, storage=None):
    from .archive import partition_months

    storage = storage or Storage(root)
    first = as_utc(start).normalize().replace(day=1).tz_localize(None)
    stop = as_utc(end).tz_localize(None)
    return sum(publish_month(storage, month) for month in partition_months(Path(root), PRODUCT)
               if first <= month < stop)


def read_temperatures(root, start, end, stations=("KNYC",)):
    """Read hourly Fahrenheit temperatures and their original publication clock."""
    blocks = [pd.read_parquet(path, columns=[*KEY, "temp_f", "available_at"], filters=[
        ("init_at", ">=", start), ("init_at", "<=", end), ("station", "in", list(stations))])
        for path in paths(root, start, end)]
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(
        columns=[*KEY, "temp_f", "available_at"])
