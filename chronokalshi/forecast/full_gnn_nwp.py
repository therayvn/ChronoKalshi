"""Common station/model/variable trajectories from the normalized Open-Meteo lake."""

from dataclasses import dataclass
import json
from typing import Protocol

from filelock import FileLock
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..store import atomic
from ..ifs_archive import MODEL as IFS_MODEL, archive_paths
from ..nbm.nwp import MODEL as NBH_MODEL, SOURCE as NBH_SOURCE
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
NATIVE_EXTRA_FIELDS = {"longwave_radiation": "W/m²", "soil_moisture_availability": "%",
                       "snowfall_run_accumulation": "m"}
GRID_VERSION = "hourly-v1"
IFS_TIMING_BIAS = "Archived IFS HRES release times are estimated where contemporaneous timestamps are unavailable."
IFS_HINDCAST_BIAS = "Retrospective IFS HRES runs use simulated release times and may differ from operational forecasts."


@dataclass(frozen=True)
class Schema:
    stations: tuple[str, ...]
    models: tuple[str, ...]
    fields: tuple[str, ...] = tuple(FIELDS)

    def __post_init__(self):
        for axis in (self.stations, self.models, self.fields):
            if not axis or len(set(axis)) != len(axis):
                raise ValueError("NWP axes must be nonempty and unique")
        if set(self.fields).difference(FIELDS, NATIVE_EXTRA_FIELDS):
            raise ValueError("Unknown NWP variables")

    @property
    def units(self):
        units = FIELDS | NATIVE_EXTRA_FIELDS
        return tuple(units[name] for name in self.fields)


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
    initialization_at: np.ndarray | None = None
    available_at: np.ndarray | None = None
    availability_basis: np.ndarray | None = None

    @property
    def lead_hours(self):
        return self.relative_hours[..., None] + self.initialization_age[:, None, :]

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

    def __init__(self, lake, schema, *, publication_lags=None, max_age_hours=36, ifs_retrospective_lag_hours=None):
        self.lake, self.schema = lake, schema
        self.publication_lags = dict(publication_lags or {})
        self.max_age_hours = max_age_hours
        self.ifs_retrospective_lag_hours = ifs_retrospective_lag_hours
        lags = list(self.publication_lags.values())
        if ifs_retrospective_lag_hours is not None:
            lags.append(ifs_retrospective_lag_hours)
        if (not np.isfinite(max_age_hours) or max_age_hours <= 0 or
                any(not np.isfinite(lag) or lag < 0 for lag in lags)):
            raise ValueError("Expected a positive maximum run age and nonnegative publication lags")
        self._months = {}

    def fingerprint(self, first, last):
        paths = [p for model in self.schema.models for p in self._paths(model, first, last)]
        if IFS_MODEL in self.schema.models:
            archive = archive_paths(self.lake, first, last)
            if archive:
                self.bias = IFS_TIMING_BIAS
                if self.ifs_retrospective_lag_hours is not None:
                    self.bias += " " + IFS_HINDCAST_BIAS
                paths.extend(archive)
        return signature(paths)

    def _paths(self, model, first, last):
        return partitions(self.lake, NBH_SOURCE if model == NBH_MODEL else self.source, model, first, last)

    def _read_month(self, model, first, last):
        paths = self._paths(model, first, last)
        rows = read_rows(paths, self.schema)
        if model != IFS_MODEL:
            return rows
        archive = archive_paths(self.lake, first, last)
        if not archive:
            return rows
        fields = set(self.schema.fields)
        wind_components = fields.intersection({"wind_u_10m", "wind_v_10m"})
        if wind_components:
            fields.update(("wind_speed_10m", "wind_direction_10m"))
        parts = [pd.read_parquet(p, columns=[
            "station_id", "initialization_time_utc", "valid_time_utc", "available_time_utc",
            "availability_basis", "variable", "value", "unit",
        ], filters=[("station_id", "in", self.schema.stations), ("variable", "in", sorted(fields))]) for p in archive]
        long = pd.concat(parts, ignore_index=True).rename(columns={
            "station_id": "station", "initialization_time_utc": "init_at",
            "valid_time_utc": "valid_at", "available_time_utc": "available_at",
        })
        if long.empty:
            return rows
        # One archive product per initialization. Even an ineligible archive run must
        # not fall through to an older local copy with an inferred publication timestamp.
        rows = rows.loc[~rows.init_at.isin(long.init_at)]
        retrospective = long.availability_basis.eq("retrospective")
        if self.ifs_retrospective_lag_hours is None:
            long = long.loc[~retrospective]
        else:
            long.loc[retrospective, "available_at"] = (
                long.loc[retrospective, "init_at"] + self.ifs_retrospective_lag_hours * HOUR
            )
        long = long.dropna(subset=["available_at"])
        if long.empty:
            return rows
        wrong_unit = long.unit.ne(long.variable.map(FIELDS))
        if wrong_unit.any():
            raise ValueError("Unexpected unit in IFS HRES single-run archive")
        grouped = long.groupby("init_at").available_at.max()
        wide = long.pivot(index=["init_at", "valid_at", "station"], columns="variable", values="value")
        if wind_components and {"wind_speed_10m", "wind_direction_10m"} <= set(wide.columns):
            speed, direction = wide.wind_speed_10m / 3.6, np.deg2rad(wide.wind_direction_10m)
            wide["wind_u_10m"] = -speed * np.sin(direction)
            wide["wind_v_10m"] = -speed * np.cos(direction)
        wide = wide.reindex(columns=self.schema.fields).reset_index()
        wide["available_at"] = wide.init_at.map(grouped)
        return pd.concat([rows, wide], ignore_index=True) if not rows.empty else wide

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
                    rows = self._read_month(model, first - self.max_age_hours * HOUR, last)
                    self._months[key] = self._index_runs(rows, model)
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
