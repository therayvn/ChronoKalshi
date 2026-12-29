"""Initialized deterministic NWP readers and release-gated run trajectories."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..ifs_archive import EXTRA, TEMP, archive_paths
from ..nbm import nwp as nbh
from ..store import atomic
from .full_gnn_nwp import FIELDS, HOUR, NATIVE_EXTRA_FIELDS, Schema, Trajectory, clock_features, partitions
from .gnn_explainability import signature

SOURCES = ("ifs", "hrrr", "nbm")
KEY = ["init_at", "valid_at", "station"]
NAT = np.iinfo("int64").min
HRRR_ARCHIVES = ("noaa_hrrr_zarr", "noaa_hrrr_grib")
SOURCE_FIELDS = {
    "ifs": set((TEMP, *EXTRA, "wind_u_10m", "wind_v_10m")),
    "hrrr": set(FIELDS) | set(NATIVE_EXTRA_FIELDS),
    "nbm": set(nbh.UNITS) - {"temp_f"},
}
STANDARD_FIELDS = tuple(FIELDS | NATIVE_EXTRA_FIELDS)


def archives(lake, source, first, last):
    if source == "ifs":
        return [(path, "ifs_hres") for path in archive_paths(lake, first, last)]
    if source == "nbm":
        return [(path, nbh.SOURCE) for path in nbh.paths(lake, first, last)]
    return [(path, archive) for archive in HRRR_ARCHIVES
            for path in partitions(lake, archive, "hrrr", first, last)]


def read_ifs(path, first, stop, options):
    rows = pd.read_parquet(path, filters=[
        ("initialization_time_utc", ">=", first), ("initialization_time_utc", "<", stop),
        ("model", "==", "ifs"),
    ]).rename(columns={"initialization_time_utc": "init_at", "valid_time_utc": "valid_at",
                       "station_id": "station", "available_time_utc": "available_at"})
    rows = rows.loc[rows.init_at.dt.hour.isin([0, 12])]
    basis = rows.availability_basis
    if not basis.isin(["recorded", "estimated", "retrospective"]).all():
        raise ValueError(f"Unknown IFS release basis in {path}")
    if not options["allow_hindcasts"]:
        rows = rows.loc[~rows.init_at.isin(rows.loc[basis.eq("retrospective"), "init_at"])]
    assumed = rows.init_at + options["lag_hours"] * HOUR
    recorded = rows.availability_basis.eq("recorded")
    if (recorded & (rows.available_at.isna() | rows.available_at.lt(rows.init_at))).any():
        raise ValueError(f"Invalid recorded IFS release in {path}")
    rows["available_at"] = rows.available_at.where(recorded, rows.available_at.where(
        rows.available_at.ge(assumed), assumed))
    release = rows.groupby("init_at").available_at.max()
    basis_rank = rows.availability_basis.map({"recorded": 0, "estimated": 1, "retrospective": 2})
    basis = basis_rank.groupby(rows.init_at).max().map({0: "recorded", 1: "estimated", 2: "retrospective"})
    if not rows.unit.eq(rows.variable.map(FIELDS)).all():
        raise ValueError(f"Unexpected IFS units in {path}")
    wide = rows.pivot(index=KEY, columns="variable", values="value").reset_index()
    return add_wind(wide.assign(available_at=wide.init_at.map(release), basis=wide.init_at.map(basis)))


def add_wind(rows):
    if {"wind_speed_10m", "wind_direction_10m"} <= set(rows):
        speed = rows.wind_speed_10m / 3.6
        bearing = np.deg2rad(rows.wind_direction_10m)
        for field, component in (("wind_u_10m", np.sin), ("wind_v_10m", np.cos)):
            derived = -speed * component(bearing)
            rows[field] = rows[field].fillna(derived) if field in rows else derived
    elif {"wind_u_10m", "wind_v_10m"} <= set(rows):
        rows["wind_speed_10m"] = 3.6 * np.hypot(rows.wind_u_10m, rows.wind_v_10m)
        rows["wind_direction_10m"] = np.degrees(np.arctan2(-rows.wind_u_10m, -rows.wind_v_10m)) % 360
    return rows


def read_native(path, archive, first, stop, options):
    nbm = archive == nbh.SOURCE
    product = nbh.PRODUCT if nbm else "native_forecast"
    schema = set(pq.read_schema(path).names)
    fields = SOURCE_FIELDS["nbm" if nbm else "hrrr"]
    columns = [*KEY, *sorted(fields & schema),
               *sorted(schema & {"available_at", "availability_basis", "grib_steps_json", "zarr_arrays_json"})]
    rows = pd.read_parquet(path, columns=columns, filters=[
        ("init_at", ">=", first), ("init_at", "<", stop),
        ("member", "==", "deterministic"), ("product", "==", product),
    ])
    if "available_at" not in rows:
        if nbm:
            raise ValueError(f"NBH partition lacks a publication clock: {path}")
        rows["available_at"] = rows.init_at + options["lag_hours"] * HOUR
        rows["basis"] = "estimated"
    else:
        basis = rows.get("availability_basis", pd.Series("recorded", index=rows.index))
        if not nbm:
            basis = basis.where(rows.available_at.notna(), "estimated")
            rows["available_at"] = rows.available_at.fillna(rows.init_at + options["lag_hours"] * HOUR)
        rows["basis"] = basis
    if "available_at" in rows and nbm and rows.available_at.isna().any():
        raise ValueError(f"Missing NBH publication clock in {path}")
    if not nbm:
        for name in ("temperature_2m", "dew_point_2m", "surface_temperature", "temperature_850hPa"):
            if name in rows:
                rows[name] -= 273.15
        if "surface_pressure" in rows:
            rows["surface_pressure"] /= 100
        if "wind_gusts_10m" in rows:
            rows["wind_gusts_10m"] *= 3.6
        if "precipitation" in rows:
            # Native archives can contain run accumulations. Keep verified one-hour amounts.
            if archive == "noaa_hrrr_grib" and "grib_steps_json" in rows:
                attr = rows.grib_steps_json
                steps = attr.map({value: json.loads(value).get("precipitation") for value in attr.dropna().unique()})
                hour = (rows.valid_at - rows.init_at) // HOUR
                usable = steps.eq((hour - 1).astype(str) + "-" + hour.astype(str) + " hour acc fcst")
            elif "zarr_arrays_json" in rows:
                attr = rows.zarr_arrays_json
                names = attr.map({value: json.loads(value).get("precipitation") for value in attr.dropna().unique()})
                usable = names.astype("string").str.contains("/APCP_1hr_acc_fcst", regex=False, na=False)
            else:
                usable = False
            rows["precipitation"] = rows.precipitation.where(usable) if not isinstance(usable, bool) else np.nan
    return add_wind(rows[[*KEY, "available_at", "basis", *sorted(fields & set(rows))]].copy())


def month_runs(files, source, first, stop, stations, fields, options):
    parts = [(read_ifs(path, first, stop, options) if source == "ifs"
              else read_native(path, archive, first, stop, options)) for path, archive in files]
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.loc[rows.station.isin(stations)].copy()
    if rows[KEY + ["available_at", "basis"]].isna().any().any() or (
            rows.available_at.lt(rows.init_at) | rows.valid_at.lt(rows.init_at) |
            rows.valid_at.ne(rows.valid_at.dt.floor("h"))).any():
        raise ValueError(f"Invalid {source} run clocks in {first:%Y-%m}")
    rows["lead"] = (rows.valid_at - rows.init_at.dt.floor("h")) // HOUR
    # Merge extracts of the same physical HRRR run. Use the latest contributing release.
    if rows.duplicated(KEY).any():
        if source != "hrrr":
            raise ValueError(f"Duplicate {source} deterministic station/run/valid keys")
        rows = rows.sort_values("available_at", kind="stable").groupby(KEY, sort=False).last().reset_index()
    columns = pd.MultiIndex.from_product([fields, stations])
    records, grids = [], []
    offset = 0
    for init, run in rows.groupby("init_at", sort=True):
        length = int(run.lead.max()) + 1
        dense = (run.reindex(columns=["lead", "station", *fields])
                 .set_index(["lead", "station"]).unstack("station")
                 .reindex(index=range(length), columns=columns))
        grid = dense.to_numpy(dtype="float32").reshape(length, len(fields), len(stations)).transpose(0, 2, 1)
        grids.append(grid)
        basis = next((tag for tag in ("retrospective", "estimated", "assumed_latency")
                      if run.basis.eq(tag).any()), run.loc[run.available_at.idxmax(), "basis"])
        records.append((init, run.available_at.max(), basis, offset, length))
        offset += length
    index = pd.DataFrame(records, columns=["init_at", "available_at", "basis", "offset", "length"])
    grids = np.concatenate(grids) if grids else np.empty((0, len(stations), len(fields)), dtype="float32")
    return index, grids


def save_array(path, values):
    def save(stage):
        with stage.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)

    atomic(path, save)


@lru_cache(maxsize=120)
def mapped_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


class Runs:
    """Index releases once. Fetch exact same-run leads from disk-backed monthly arrays."""

    def __init__(self, source, index, stations, fields, max_age_hours):
        self.source = source
        self.stations, self.fields = tuple(stations), tuple(fields)
        index = index.sort_values("init_at", ignore_index=True)
        self.index = index
        self.inits = pd.DatetimeIndex(index.init_at).as_unit("ns").asi8
        self.releases = pd.DatetimeIndex(index.available_at).as_unit("ns").asi8
        self.basis = index.basis.to_numpy(dtype=str)
        self.offsets, self.lengths = index.offset.to_numpy(dtype=int), index.length.to_numpy(dtype=int)
        self.files = index.file.to_numpy()
        self.max_age = max_age_hours * HOUR.value
        order = np.argsort(self.releases, kind="stable")
        newest = previous = -1
        previous_by_release = []
        for run in order:
            if run > newest:
                newest, previous = run, newest
            elif run > previous:
                previous = run
            previous_by_release.append(previous)
        self.release_clock = self.releases[order]
        self.current = np.maximum.accumulate(order)
        self.previous = np.asarray(previous_by_release, dtype=int)

    def select(self, issues, *, previous=False):
        issue = pd.DatetimeIndex(issues).as_unit("ns").asi8
        pos = self.release_clock.searchsorted(issue, side="right") - 1
        selected = np.full(len(issue), -1, dtype=int)
        known = pos >= 0
        choices = self.previous if previous else self.current
        selected[known] = choices[pos[known]]
        known = selected >= 0
        selected[known] = np.where(issue[known] - self.inits[selected[known]] < self.max_age,
                                   selected[known], -1)
        return selected

    def select_target_runs(self, frame):
        """Use an older released NBH cycle if the newest misses the target CLI window."""
        current = self.select(frame.issue_at)
        previous = self.select(frame.issue_at, previous=True)
        if self.source != "nbm" or not (current >= 0).any():
            return current, previous

        issued = pd.DatetimeIndex(frame.issue_at).as_unit("ns").asi8
        starts = pd.DatetimeIndex(frame.start_at).as_unit("ns").asi8
        ends = pd.DatetimeIndex(frame.end_at).as_unit("ns").asi8
        station, field = self.stations.index("KNYC"), self.fields.index(TEMP)

        def covers(cycle, rows):
            init = self.inits[cycle] // HOUR.value * HOUR.value
            start = np.clip((starts[rows] - init) // HOUR.value, 0, self.lengths[cycle])
            end = np.clip((ends[rows] - init) // HOUR.value, 0, self.lengths[cycle])
            first, last = self.offsets[cycle], self.offsets[cycle] + self.lengths[cycle]
            finite = np.isfinite(mapped_array(self.files[cycle])[first:last, station, field])
            count = np.r_[0, np.cumsum(finite)]
            return count[end] > count[start]

        for cycle in np.unique(current[current >= 0]):
            rows = np.flatnonzero(current == cycle)
            for row in rows[~covers(cycle, rows)]:
                oldest = self.inits.searchsorted(issued[row] - self.max_age, side="right")
                candidates = np.arange(cycle - 1, oldest - 1, -1)
                candidates = candidates[self.releases[candidates] <= issued[row]]
                for i, older in enumerate(candidates):
                    if covers(older, row):
                        current[row] = older
                        previous[row] = candidates[i + 1] if i + 1 < len(candidates) else -1
                        break
        return current, previous

    def clocks(self, selected):
        present = selected >= 0
        init, release = (np.full(len(selected), NAT, dtype="int64") for _ in range(2))
        basis = np.full(len(selected), "missing", dtype="U32")
        init[present], release[present] = self.inits[selected[present]], self.releases[selected[present]]
        basis[present] = self.basis[selected[present]]
        return init, release, basis

    def values(self, selected, valid):
        out = np.full((*valid.shape, len(self.stations), len(self.fields)), np.nan, dtype="float32")
        for run in np.unique(selected[selected >= 0]):
            ids = np.flatnonzero(selected == run)
            lead = (valid[ids] - self.inits[run] // HOUR.value * HOUR.value) // HOUR.value
            usable = (lead >= 0) & (lead < self.lengths[run])
            array = mapped_array(self.files[run])
            out[ids] = np.where(usable[..., None, None],
                                array[self.offsets[run] + lead.clip(0, self.lengths[run] - 1)], np.nan)
        return out


def prepare_runs(lake, cache, source, first, stop, stations, options):
    start = first - options["max_age_hours"] * HOUR
    paths = archives(lake, source, start, stop)
    months = sorted({path.parent.name for path, _ in paths})
    indices = []
    fields = tuple(field for field in STANDARD_FIELDS if field in SOURCE_FIELDS[source])
    for month in months:
        files = [(path, archive) for path, archive in paths if path.parent.name == month]
        left = max(start, pd.Timestamp(month.split("=")[1], tz="UTC"))
        right = min(stop, left.normalize().replace(day=1) + pd.offsets.MonthBegin())
        stamp = signature([*(path for path, _ in files), Path(__file__)])
        key = hashlib.sha256(repr((left, right, tuple(stations), fields, options, stamp)).encode()).hexdigest()[:16]
        base = cache / source / month / key
        index_path, array_path = base.with_suffix(".parquet"), base.with_suffix(".npy")
        if not index_path.exists() or not array_path.exists():
            index, values = month_runs(files, source, left, right, stations, fields, options)
            save_array(array_path, values)
            atomic(index_path, lambda stage: index.to_parquet(stage, index=False))
        indices.append(pd.read_parquet(index_path).assign(file=str(array_path)))
    index = (pd.concat(indices, ignore_index=True) if indices else
             pd.DataFrame(columns=["init_at", "available_at", "basis", "offset", "length", "file"]))
    return Runs(source, index, stations, fields, options["max_age_hours"])


class Provider:
    source = "deterministic_initialized_runs"
    bias = "Release proxies are labeled. Retrospective IFS releases are simulated."

    def __init__(self, runs, sources):
        self.runs = [runs[source] for source in sources]
        fields = tuple(key for key in STANDARD_FIELDS if any(key in run.fields for run in self.runs))
        self.schema = Schema(self.runs[0].stations, tuple(sources), fields)
        self.positions = [[fields.index(field) for field in run.fields] for run in self.runs]

    def select_runs(self, frame):
        return {run.source: run.select_target_runs(frame) for run in self.runs}

    def get(self, frame, hours=24, *, selections=None):
        if selections is None:
            selections = self.select_runs(frame)
        times = clock_features(frame, hours)
        values = np.full((len(frame), len(self.schema.stations), hours, len(self.runs),
                          len(self.schema.fields)), np.nan, dtype="float32")
        clocks = []
        for model, (run, positions) in enumerate(zip(self.runs, self.positions, strict=True)):
            selected, _ = selections[run.source]
            values[..., model, :][..., positions] = run.values(selected, times[0]).transpose(0, 2, 1, 3)
            clocks.append(run.clocks(selected))
        init, released, basis = (np.stack(axis, axis=1) for axis in zip(*clocks, strict=True))
        issued = pd.DatetimeIndex(frame.issue_at).as_unit("ns").asi8[:, None]
        age = np.where(init != NAT, (issued - np.where(init != NAT, init, issued)) / HOUR.value, np.nan)
        return Trajectory(values, *times, age.astype("float32"), init.view("datetime64[ns]"),
                          released.view("datetime64[ns]"), basis)
