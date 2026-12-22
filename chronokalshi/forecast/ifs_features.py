"""One IFS HRES initialization per issuance, shared by training and replay."""

from functools import lru_cache

import numpy as np
import pandas as pd

from ..ifs_archive import ARCHIVE_START, MODEL, TEMP, archive_paths
from .full_gnn_nwp import HOUR, IFS_HINDCAST_BIAS, IFS_TIMING_BIAS, Trajectory, clock_features
from .gnn_explainability import signature
from .nwp import extreme

CYCLES = (0, 12)
KEY = ["initialization_time_utc", "station_id", "variable", "forecast_lead_hours"]
NAT = np.iinfo("int64").min


def read_archive(lake, first, last):
    files = archive_paths(lake, first, last)
    if not files:
        raise ValueError("No normalized IFS HRES Single Runs in this period")
    rows = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    rows = rows.loc[rows.model.eq(MODEL) & rows.initialization_time_utc.dt.hour.isin(CYCLES)]
    if rows[KEY].isna().any().any() or rows.duplicated(KEY).any():
        raise ValueError("Missing or duplicate IFS HRES archive keys")
    if (rows.forecast_lead_hours.lt(0) | rows.valid_time_utc.ne(
            rows.initialization_time_utc + pd.to_timedelta(rows.forecast_lead_hours, unit="h"))).any():
        raise ValueError("Invalid IFS HRES valid times or lead hours")
    return rows.loc[np.isfinite(rows.value)].copy()


def audit(rows, stations, fields):
    cycle = pd.date_range(ARCHIVE_START, rows.initialization_time_utc.max(), freq="12h")
    leads = range(max(48, int(rows.forecast_lead_hours.max()) + 1))
    keys = ["initialization_time_utc", "station_id", "variable"]
    inventory = rows.groupby(keys, observed=True).forecast_lead_hours.agg(
        available_leads="size", first_lead="min", last_lead="max")
    expected = pd.MultiIndex.from_product([cycle, stations, fields], names=keys)
    by_run = inventory.reindex(expected).reset_index()
    by_run["available_leads"] = by_run.available_leads.fillna(0).astype(int)
    by_run["missing_leads_for_48h"] = 48 - (
        rows.loc[rows.forecast_lead_hours.lt(48)].groupby(keys).size().reindex(expected, fill_value=0).to_numpy())
    coverage = rows.assign(cycle=rows.initialization_time_utc.dt.hour).groupby(
        ["cycle", "station_id", "variable", "forecast_lead_hours"]).size()
    expected = pd.MultiIndex.from_product([CYCLES, stations, fields, leads], names=coverage.index.names)
    by_lead = coverage.reindex(expected, fill_value=0).rename("runs").reset_index()
    missing = pd.DataFrame({"initialization_time_utc": cycle.difference(rows.initialization_time_utc)})
    return by_run, by_lead, missing


class IFSRuns:
    source = "ifs_hres_single_runs"

    def __init__(self, rows, schema, settings):
        if schema.models != (MODEL,):
            raise ValueError("The IFS HRES benchmark requires a single IFS model axis")
        self.schema = schema
        self.lag = pd.Timedelta(hours=settings["publication_lag_hours"])
        self.max_age = pd.Timedelta(hours=settings["max_run_age_hours"])
        self.retrospective = settings["allow_hindcasts"]
        if not pd.Timedelta(0) < self.lag < self.max_age:
            raise ValueError("IFS publication lag must be positive and less than maximum run age")
        self.bias = IFS_TIMING_BIAS + (" " + IFS_HINDCAST_BIAS if self.retrospective else "")
        groups = rows.groupby("initialization_time_utc", sort=True)
        self.retained = groups
        self.inits = pd.DatetimeIndex(list(groups.indices), tz="UTC")
        self.starts = self.inits.as_unit("ns").asi8
        self.releases = np.full(len(self.inits), NAT, dtype="int64")
        self.bases = np.full(len(self.inits), "missing", dtype="U16")
        recorded = rows.availability_basis.eq("recorded")
        if (recorded & rows.available_time_utc.isna()).any():
            raise ValueError("Recorded IFS availability is missing")
        for i, (init, run) in enumerate(groups):
            hindcast = run.availability_basis.eq("retrospective").any()
            if hindcast and not self.retrospective:
                continue
            if not run.availability_basis.isin(["recorded", "estimated", "retrospective"]).all():
                raise ValueError(f"Unknown IFS availability basis at {init}")
            actual = pd.to_datetime(run.loc[run.availability_basis.eq("recorded"), "available_time_utc"], utc=True)
            if actual.lt(init).any():
                raise ValueError(f"IFS availability precedes initialization at {init}")
            assumed = init + self.lag
            published = actual.max()
            if run.availability_basis.eq("recorded").all():
                self.releases[i], self.bases[i] = published.value, "recorded"
            else:
                self.releases[i] = max(assumed, published).value if pd.notna(published) else assumed.value
                self.bases[i] = "retrospective" if hindcast else "estimated"
        eligible = np.flatnonzero(self.releases != NAT)
        order = eligible[self.releases[eligible].argsort(kind="stable")]
        self.release_clock = self.releases[order]
        self.latest = np.maximum.accumulate(order)
        self.columns = pd.MultiIndex.from_product([schema.stations, schema.fields])
        self.grid = lru_cache(maxsize=None)(self._grid)

    @classmethod
    def from_lake(cls, lake, schema, settings, first, last):
        paths = archive_paths(lake, first - pd.Timedelta(hours=settings["max_run_age_hours"]), last)
        provider = cls(read_archive(lake, first - pd.Timedelta(hours=settings["max_run_age_hours"]), last),
                       schema, settings)
        provider.cache_key = signature(paths)
        return provider

    def select(self, issues):
        issued = pd.DatetimeIndex(issues).as_unit("ns").asi8
        pos = np.searchsorted(self.release_clock, issued, side="right") - 1
        selected = np.full(len(issued), -1)
        known = pos >= 0
        selected[known] = self.latest[pos[known]]
        chosen = selected[known]
        selected[known] = np.where(issued[known] - self.starts[chosen] < self.max_age.value, chosen, -1)
        return selected

    def _grid(self, run_id):
        run = self.retained.get_group(self.inits[run_id])
        data = run.set_index(["forecast_lead_hours", "station_id", "variable"]).value.unstack(["station_id", "variable"])
        values = data.reindex(columns=self.columns, index=range(int(data.index.max()) + 1)).to_numpy(dtype="float32")
        return values.reshape(len(values), len(self.schema.stations), len(self.schema.fields))

    def values(self, selected, valid):
        values = np.full((*valid.shape, len(self.schema.stations), len(self.schema.fields)), np.nan, dtype="float32")
        for run_id in np.unique(selected[selected >= 0]):
            ids = np.flatnonzero(selected == run_id)
            leads = (valid[ids] - self.starts[run_id]) // HOUR.value
            grid = self.grid(run_id)
            usable = (leads >= 0) & (leads < len(grid))
            values[ids] = np.where(usable[..., None, None], grid[leads.clip(0, len(grid) - 1)], np.nan)
        return values

    def get(self, frame, hours=24):
        times = clock_features(frame, hours)
        selected = self.select(frame.issue_at)
        known = selected >= 0
        init, release = (np.full(len(frame), NAT, dtype="int64") for _ in range(2))
        age = np.full(len(frame), np.nan, dtype="float32")
        basis = np.full(len(frame), "missing", dtype="U16")
        init[known], release[known] = self.starts[selected[known]], self.releases[selected[known]]
        basis[known] = self.bases[selected[known]]
        age[known] = (pd.DatetimeIndex(frame.issue_at).as_unit("ns").asi8[known] - init[known]) / HOUR.value
        values = self.values(selected, times[0]).transpose(0, 2, 1, 3)
        return Trajectory(values[..., None, :], *times, age[:, None],
                          init.view("datetime64[ns]")[:, None], release.view("datetime64[ns]")[:, None], basis[:, None])


def issue_features(frame, provider, *, batch_size=256):
    """Align tabular and node features without replacing absent leads with a newer run."""
    nodes, metadata = [], []
    station_count = len(provider.schema.stations)
    temperature = provider.schema.fields.index(TEMP)
    for first in range(0, len(frame), batch_size):
        batch = frame.iloc[first:first + batch_size]
        issued = pd.DatetimeIndex(batch.issue_at).as_unit("ns").asi8
        start = pd.DatetimeIndex(batch.start_at).as_unit("ns").asi8
        end = pd.DatetimeIndex(batch.end_at).as_unit("ns").asi8
        at = issued // HOUR.value * HOUR.value
        selected = provider.select(batch.issue_at)
        current = provider.values(selected, at[:, None] - HOUR.value * np.array([0, 3, 24]))
        point = current[:, 0]
        current = current[..., temperature] * 1.8 + 32.
        day_grid = start[:, None] + HOUR.value * np.arange(24)
        daily = provider.values(selected, day_grid)[..., temperature] * 1.8 + 32.
        remaining = day_grid > issued[:, None]
        finite = np.isfinite(daily[:, :, 0])
        peak = np.where(finite, daily[:, :, 0], -np.inf).argmax(axis=1)
        past = extreme(np.where((~remaining)[..., None], daily, np.nan), "max", axis=1)
        path = provider.get(batch)
        age = path.initialization_age[:, 0]
        ages = np.broadcast_to(age[:, None], (len(batch), station_count))
        tendency = current[:, :1] - current[:, 1:]
        nodes.append(np.concatenate([point, tendency.transpose(0, 2, 1), ages[..., None]], axis=-1))
        info = pd.DataFrame({
            "initialization_time_utc": pd.to_datetime(path.initialization_at[:, 0], utc=True),
            "available_time_utc": pd.to_datetime(path.available_at[:, 0], utc=True),
            "availability_basis": path.availability_basis[:, 0], "run_age_hours": age,
            "time_since_release_hours": (issued - pd.DatetimeIndex(path.available_at[:, 0]).asi8) / HOUR.value,
            "first_forward_lead_hours": path.lead_hours[:, 0, 0], "last_forward_lead_hours": path.lead_hours[:, -1, 0],
            "complete_forward_temperature": np.isfinite(path.values[..., 0, temperature]).all(axis=(1, 2)),
            "forward_knyc_leads": np.isfinite(path.values[:, 0, :, 0, temperature]).sum(axis=1),
            "raw_day_leads": finite.sum(axis=1),
            "raw_remaining_leads": (finite & remaining).sum(axis=1),
            "remaining_hours": remaining.sum(axis=1),
            "hours_to_ifs_peak": np.where(finite.all(axis=1), (day_grid[np.arange(len(batch)), peak] - issued) / HOUR.value, np.nan),
            "raw_ifs_daily": np.where(finite.all(axis=1), extreme(daily[:, :, 0], "max"), np.nan),
            "raw_ifs_archived_hours": extreme(daily[:, :, 0], "max"),
        }, index=batch.index)
        info.loc[info.initialization_time_utc.isna(), "time_since_release_hours"] = np.nan
        info["cycle"] = info.initialization_time_utc.dt.hour
        for j, field in enumerate(provider.schema.fields):
            info[f"nwp__ifs_{field}"] = point[:, 0, j]
        for j, station in enumerate(provider.schema.stations):
            info[f"nwp__ifs_{station}_temp"] = current[:, 0, j]
        info["nwp__ifs_run_age"] = age
        info["nwp__ifs_tendency_3h"] = tendency[:, 0, 0]
        info["nwp__ifs_recent_residual"] = batch.KNYC__temp_f.to_numpy() - current[:, 0, 0]
        info["nwp__ifs_archived_max"] = info.raw_ifs_archived_hours
        info["nwp__ifs_past_max"] = past[:, 0]
        info["nwp__ifs_day_leads"] = info.raw_day_leads
        metadata.append(info)
    return pd.concat(metadata), np.concatenate(nodes)
