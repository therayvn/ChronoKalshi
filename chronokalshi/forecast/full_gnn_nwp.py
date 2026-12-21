"""Common station/model/variable trajectories from the normalized Open-Meteo lake."""

from dataclasses import dataclass
import json
from typing import Protocol

from filelock import FileLock
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..store import atomic
from .data import EASTERN
from .gnn_explainability import signature

STITCHING_BIAS = ("Historical Open-Meteo stitches successive model runs. Forward valid hours can use "
                  "runs initialized after issuance. These exploratory results can overstate live skill.")
FIELDS = {
    "temperature_2m": "°C", "dew_point_2m": "°C", "relative_humidity_2m": "%",
    "cloud_cover": "%", "cloud_cover_low": "%", "cloud_cover_mid": "%", "cloud_cover_high": "%",
    "shortwave_radiation": "W/m²", "direct_radiation": "W/m²", "terrestrial_radiation": "W/m²",
    "wind_speed_10m": "km/h", "wind_direction_10m": "°", "wind_gusts_10m": "km/h",
    "wind_u_10m": "m s-1", "wind_v_10m": "m s-1", "surface_pressure": "hPa",
    "precipitation": "mm", "boundary_layer_height": "m", "soil_temperature_0cm": "°C",
    "soil_moisture_0_to_1cm": "m³/m³", "snow_depth": "m", "snowfall": "cm",
    "temperature_850hPa": "°C", "wind_speed_850hPa": "km/h", "wind_direction_850hPa": "°",
    "wind_u_850hPa": "m s-1", "wind_v_850hPa": "m s-1", "relative_humidity_850hPa": "%",
    "geopotential_height_850hPa": "m", "surface_temperature": "°C", "skin_temperature": "°C",
}
HOUR = pd.Timedelta(hours=1)
GRID_VERSION = "hourly-v1"


@dataclass(frozen=True)
class Schema:
    stations: tuple[str, ...]
    models: tuple[str, ...]
    fields: tuple[str, ...] = tuple(FIELDS)

    def __post_init__(self):
        for axis in (self.stations, self.models, self.fields):
            if not axis or len(set(axis)) != len(axis):
                raise ValueError("NWP axes must be nonempty and unique")
        if set(self.fields).difference(FIELDS):
            raise ValueError("Unknown NWP variables")

    @property
    def units(self):
        return tuple(FIELDS[name] for name in self.fields)


@dataclass(frozen=True)
class Trajectory:
    # values and mask: [issue, station, forward hour, model, variable].
    values: np.ndarray
    valid_at: np.ndarray
    relative_hours: np.ndarray
    local_hours: np.ndarray
    settlement_day: np.ndarray
    # [issue, model], identical across the trajectory from a single run.
    initialization_age: np.ndarray

    @property
    def mask(self):
        return np.isfinite(self.values)


class Provider(Protocol):
    schema: Schema
    source: str
    bias: str | None

    def get(self, frame: pd.DataFrame, hours: int = 24) -> Trajectory: ...


def clock_features(frame, hours):
    if not 1 <= hours <= 24:
        raise ValueError("Trajectory length must be between 1 and 24 hours")
    issue = pd.DatetimeIndex(frame.issue_at)
    valid = issue.floor("h").as_unit("ns").asi8[:, None] + HOUR.value * np.arange(1, hours + 1)
    local = pd.to_datetime(valid.ravel(), utc=True).tz_convert(EASTERN).hour.to_numpy().reshape(valid.shape)
    relative = (valid - issue.as_unit("ns").asi8[:, None]) / HOUR.value
    inside = ((valid >= pd.DatetimeIndex(frame.start_at).as_unit("ns").asi8[:, None]) &
              (valid < pd.DatetimeIndex(frame.end_at).as_unit("ns").asi8[:, None]))
    return valid, relative.astype("float32"), local, inside


def partitions(lake, source, model, first, last):
    base = lake / "normalized/nwp" / f"source={source}" / f"model={model}"
    return tuple(p for p in sorted(base.glob("month=*/rows.parquet"))
                 if f"month={first:%Y-%m}" <= p.parent.name <= f"month={last:%Y-%m}")


def read_rows(paths, schema):
    parts = []
    for path in paths:
        columns = set(pq.read_schema(path).names)
        take = columns.intersection(("valid_at", "station", "init_at", "available_at", "units_json", *schema.fields))
        part = pd.read_parquet(path, columns=sorted(take))
        part = part.loc[part.station.isin(schema.stations)]
        for name in schema.fields:
            if name not in part:
                continue
            for definition, rows in part.groupby("units_json", dropna=False).groups.items():
                if not part.loc[rows, name].notna().any():
                    continue
                unit = json.loads(definition).get(name) if pd.notna(definition) else None
                if unit != FIELDS[name]:
                    raise ValueError(f"{path}: expected {FIELDS[name]} for {name}, found {unit}")
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["valid_at", "station", "init_at", *schema.fields])
    return pd.concat(parts, ignore_index=True).reindex(columns=[
        "valid_at", "station", "init_at", "available_at", *schema.fields])


def fill_grid(rows, clock, schema):
    if rows.empty:
        return np.full((len(clock), len(schema.stations), len(schema.fields)), np.nan, dtype="float32")
    key = ["valid_at", "station"]
    if rows.duplicated(key).any():
        raise ValueError("Expected a single normalized NWP row per valid hour and station")
    columns = pd.MultiIndex.from_product([schema.fields, schema.stations])
    values = rows.set_index(key)[list(schema.fields)].unstack().reindex(index=clock, columns=columns)
    return values.to_numpy(dtype="float32").reshape(len(clock), len(schema.fields), -1).transpose(0, 2, 1)


class HistoricalForecast:
    source = "open_meteo_history"
    bias = STITCHING_BIAS

    def __init__(self, lake, cache, schema, first, last):
        self.schema = schema
        self.clock = pd.date_range(first.floor("h"), last.ceil("h") + 24 * HOUR, freq="h")
        paths = {m: partitions(lake, self.source, m, self.clock[0], self.clock[-1]) for m in schema.models}
        if not any(paths.values()):
            raise ValueError("No normalized Open-Meteo Historical Forecast partitions in this interval")
        inputs = signature([p for files in paths.values() for p in files])
        from hashlib import sha256

        key = sha256(repr((GRID_VERSION, inputs, schema, self.clock[0], self.clock[-1])).encode()).hexdigest()[:20]
        path = cache / f"historical_{key}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(path.with_suffix(".lock")):
            if not path.exists():
                atomic(path, lambda stage: self._write_grid(stage, paths))
        self.grid = np.load(path, mmap_mode="r")
        self.cache_key = key

    def _write_grid(self, path, paths):
        shape = (len(self.clock), len(self.schema.stations), len(self.schema.models), len(self.schema.fields))
        grid = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=shape)
        for i, model in enumerate(self.schema.models):
            rows = read_rows(paths[model], self.schema)
            if rows.init_at.notna().any():
                raise ValueError(f"Initialized {model} rows in a stitched partition")
            grid[:, :, i] = fill_grid(rows, self.clock, self.schema)
        grid.flush()
        del grid

    def positions(self, valid):
        positions = self.clock.get_indexer(pd.to_datetime(valid.ravel(), utc=True))
        if (positions < 0).any():
            raise ValueError("Issue outside the cached historical NWP clock")
        return positions.reshape(valid.shape)

    def get(self, frame, hours=24):
        times = clock_features(frame, hours)
        values = self.grid[self.positions(times[0])].transpose(0, 2, 1, 3, 4)
        return Trajectory(values, *times, np.full((len(frame), len(self.schema.models)), np.nan, dtype="float32"))


class SingleRuns:
    source = "open_meteo_single"
    bias = None

    def __init__(self, lake, schema, *, publication_lags=None, max_age_hours=36):
        self.lake, self.schema = lake, schema
        self.publication_lags = dict(publication_lags or {})
        self.max_age_hours = max_age_hours
        if (not np.isfinite(max_age_hours) or max_age_hours <= 0 or
                any(not np.isfinite(lag) or lag < 0 for lag in self.publication_lags.values())):
            raise ValueError("Expected a positive maximum run age and nonnegative publication lags")
        self._months = {}

    def get(self, frame, hours=24):
        times = clock_features(frame, hours)
        issue = pd.DatetimeIndex(frame.issue_at)
        issued = issue.as_unit("ns").asi8
        values = np.full((len(frame), len(self.schema.stations), hours, len(self.schema.models),
                          len(self.schema.fields)), np.nan, dtype="float32")
        ages = np.full((len(frame), len(self.schema.models)), np.nan, dtype="float32")
        for month in issue.strftime("%Y-%m").unique():
            batch = np.flatnonzero(issue.strftime("%Y-%m") == month)
            first = pd.Timestamp(month, tz="UTC")
            last = first + pd.offsets.MonthBegin()
            for m, model in enumerate(self.schema.models):
                key = (month, model)
                if key not in self._months:
                    paths = partitions(self.lake, self.source, model, first - self.max_age_hours * HOUR, last)
                    self._months[key] = self._index_runs(read_rows(paths, self.schema), model)
                self._get_runs(self._months[key], batch, issued, times[0], values[:, :, :, m], ages[:, m])
        return Trajectory(values, *times, ages)

    def _index_runs(self, rows, model):
        runs = []
        for init, run in rows.groupby("init_at"):
            received = pd.to_datetime(run["available_at"], utc=True)
            lag = self.publication_lags.get(model)
            if received.isna().any() and lag is None:
                continue
            if received.isna().any():
                received = received.fillna(init + lag * HOUR)
            available = max(init, received.max())
            clock = pd.DatetimeIndex(run.valid_at.unique()).sort_values()
            runs.append((init, available, clock, fill_grid(run, clock, self.schema)))
        return runs

    def _get_runs(self, runs, batch, issued, valid, values, ages):
        # Rows are grouped in ascending initialization order. Later eligible cycles replace
        # the entire model path, including missing leads.
        for init, available, clock, grid in runs:
            ids = batch[(issued[batch] >= available.value) &
                        (issued[batch] < init.value + self.max_age_hours * HOUR.value)]
            if not len(ids):
                continue
            take = clock.get_indexer(pd.to_datetime(valid[ids].ravel(), utc=True)).reshape(valid[ids].shape)
            values[ids] = np.where((take >= 0)[:, None, :, None],
                                   grid[take].transpose(0, 2, 1, 3), np.nan)
            ages[ids] = (issued[ids] - init.value) / HOUR.value
