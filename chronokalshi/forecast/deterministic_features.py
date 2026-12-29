"""Features shared by the deterministic NWP comparison and source ablations."""

from itertools import combinations
import warnings

import numpy as np
import pandas as pd

from ..ifs_archive import TEMP
from .deterministic_nwp import NAT, SOURCES, Provider
from .full_gnn_nwp import HOUR, Schema, Trajectory
from .nwp import extreme

PAIRS = tuple(combinations(SOURCES, 2))
COMPARABLE = (TEMP, "dew_point_2m", "relative_humidity_2m", "cloud_cover", "cloud_cover_low",
              "cloud_cover_mid", "cloud_cover_high", "shortwave_radiation", "wind_speed_10m",
              "wind_u_10m", "wind_v_10m", "wind_gusts_10m", "surface_pressure")
STATS = ("mean", "median", "std", "range")


def mean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    return np.nansum(values, axis=axis) / np.where(count, count, np.nan)


def spread(values):
    count = np.isfinite(values).sum(axis=-1)
    return np.where(count >= 2, extreme(values, "max") - extreme(values, "min"), np.nan)


def pair_name(pair):
    return "_minus_".join(pair)


def disagreements(path, prior, schema):
    """Hourly differences use identical station, valid time, variable, and units."""
    fields = [schema.fields.index(field) for field in COMPARABLE]
    values = path.values[..., fields].swapaxes(-1, -2)
    # Use Fahrenheit differences for temperature and its rates.
    values[..., :2, :] *= 1.8
    count = np.isfinite(values).sum(axis=-1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        median = np.nanmedian(values, axis=-1)
    average = mean(values, -1)
    std = np.sqrt(mean((values - average[..., None]) ** 2, -1))
    out = {key: np.where(count >= 2, stat, np.nan).astype("float32")
           for key, stat in zip(STATS, (average, median, std, spread(values)), strict=True)}
    for i, j in combinations(range(len(SOURCES)), 2):
        difference = values[..., i] - values[..., j]
        name = pair_name((SOURCES[i], SOURCES[j]))
        out[name] = difference
        # Disagreement about the local-to-Central Park gradient at each network node.
        out["spatial_" + name] = (difference - difference[:, :1])[..., :1]
        temp = difference[..., :1]
        out["rate_" + name] = np.diff(temp, axis=2, prepend=np.nan)
    before = prior[..., fields].swapaxes(-1, -2)
    before[..., :2, :] *= 1.8
    # Fix the source membership for comparisons across runs.
    all_present = (count == 3) & np.isfinite(before).all(axis=-1)
    out["spread_revision"] = np.where(all_present, out["range"] - spread(before), np.nan).astype("float32")
    return out


def antecedent(runs, selections, valid, stations, fields):
    previous = np.full((len(valid), len(stations), valid.shape[1], len(SOURCES), len(fields)),
                       np.nan, dtype="float32")
    for model, source in enumerate(SOURCES):
        run = runs[source]
        positions = [fields.index(field) for field in run.fields]
        values = run.values(selections[source][1], valid).transpose(0, 2, 1, 3)
        previous[..., model, :][..., positions] = values
    return previous


def day_summary(temperatures):
    finite = np.isfinite(temperatures)
    maximum = extreme(temperatures, "max", axis=1)
    peak = np.where(finite, temperatures, -np.inf).argmax(axis=1)
    return maximum, np.where(finite.any(axis=1), peak, np.nan)


def weather_regime(frame):
    return np.select([
        frame.KNYC__temp_change_180.abs().ge(8),
        frame.KNYC__wind_from_deg.between(60, 170) & frame.KNYC__wind_kt.ge(7),
        frame.KNYC__cloud.ge(.75), frame.KNYC__cloud.le(.25) & frame.solar_elevation.gt(10),
        frame.KNYC__wind_kt.ge(14),
    ], ["rapid temperature change", "onshore flow", "cloudy", "clear daylight", "windy"], default="other")


def sources_batch(frame, runs, provider):
    selections = provider.select_runs(frame)
    forward = provider.get(frame, selections=selections)
    day = pd.DatetimeIndex(frame.start_at).as_unit("ns").asi8[:, None] + np.arange(24) * HOUR.value
    columns, daily = {}, {}
    clocks = {}
    for i, source in enumerate(SOURCES):
        run = runs[source]
        chose, prior = selections[source]
        init, release, basis = run.clocks(chose)
        previous, previous_release, _ = run.clocks(prior)
        raw = run.values(chose, day)[..., run.fields.index(TEMP)] * 1.8 + 32
        daily[source] = raw
        high, peak = day_summary(raw)
        count = np.isfinite(raw).sum(axis=1)
        path = forward.values[..., i, :]
        temp = path[..., provider.schema.fields.index(TEMP)] * 1.8 + 32
        support = np.isfinite(high[:, 0]) & (init != NAT)
        clocks.update({
            f"{source}_init": pd.to_datetime(init, utc=True), f"{source}_release": pd.to_datetime(release, utc=True),
            f"{source}_previous_init": pd.to_datetime(previous, utc=True),
            f"{source}_previous_release": pd.to_datetime(previous_release, utc=True),
            f"{source}_basis": basis, f"{source}_available": support, f"{source}_day_hours": count[:, 0],
            f"{source}_future_hours": np.isfinite(temp[:, 0]).sum(axis=1),
            f"raw_{source}": high[:, 0], f"complete_{source}": np.where(count[:, 0] == 24, high[:, 0], np.nan),
        })
        prefix = f"nwp__{source}__"
        parts = [high, peak, count, extreme(temp, "max"), extreme(temp, "min")]
        names = ["daily_high_f", "peak_climate_hour", "daily_hours", "forward_high_f", "forward_low_f"]
        for f, field in enumerate(provider.schema.fields):
            if field in run.fields and field != "wind_direction_10m":
                parts.append(mean(path[..., f], 2))
                names.append(f"forward_mean_{field}")
        node = np.stack(parts, axis=-1).astype("float32")
        for station, j in zip(run.stations, range(len(run.stations)), strict=True):
            for k, name in enumerate(names):
                columns[f"{prefix}{station}_{name}"] = node[:, j, k]
        columns[prefix + "run_age"] = forward.initialization_age[:, i]
        for hour in range(temp.shape[-1]):
            columns[f"{prefix}KNYC_temp_f_h{hour + 1:02}"] = temp[:, 0, hour]

    common_day = np.isfinite(np.stack(list(daily.values()), axis=-1)).all(axis=-1)
    matched = {name: day_summary(np.where(common_day, raw, np.nan)) for name, raw in daily.items()}
    past = antecedent(runs, selections, forward.valid_at, provider.schema.stations, provider.schema.fields)
    enhanced = disagreements(forward, past, provider.schema)
    spatial = {}
    for pair in PAIRS:
        i, j = pair
        # Match each pair separately to retain data when the third source is incomplete.
        valid = np.isfinite(daily[i]) & np.isfinite(daily[j])
        max_i, peak_i = day_summary(np.where(valid, daily[i], np.nan))
        max_j, peak_j = day_summary(np.where(valid, daily[j], np.nan))
        name = pair_name(pair)
        spatial[f"daily_high_{name}"] = max_i - max_j
        spatial[f"daily_peak_{name}"] = peak_i - peak_j
        raw_i, _ = day_summary(daily[i])
        raw_j, _ = day_summary(daily[j])
        spatial[f"archived_high_{name}"] = raw_i - raw_j
        for key in (name, "rate_" + name, "spatial_" + name):
            value = enhanced[key]
            spatial[f"mean_abs_{key}"] = mean(abs(value[..., 0]), 2)
    for tag in ("mean", "median", "std", "range"):
        spatial[f"temp_{tag}"] = mean(enhanced[tag][..., 0], 2)
    for tag, cube in enhanced.items():
        channel_names = COMPARABLE if cube.shape[-1] > 1 else (TEMP,)
        for k, field in enumerate(channel_names):
            columns[f"nwp__dis__{tag}_{field}"] = mean(cube[:, 0, :, k], 1)
        for h in range(cube.shape[2]):
            columns[f"nwp__dis__{tag}_temp_h{h + 1:02}"] = cube[:, 0, h, 0]
    for tag, value in spatial.items():
        for j, station in enumerate(provider.schema.stations):
            columns[f"nwp__dis__{station}_{tag}"] = value[:, j]
    clocks["disagreement_f"] = mean(np.where(np.isfinite(forward.values[:, 0, :, :, 0]).all(axis=-1),
                                             enhanced["range"][:, 0, :, 0], np.nan), 1)
    highs = np.stack([matched[source][0][:, 0] for source in SOURCES], axis=1)
    clocks["common_day_high_range_f"] = spread(highs)
    return (pd.DataFrame(clocks, index=frame.index),
            pd.DataFrame(columns, index=frame.index, dtype="float32"))


def conditional_history(frame, source):
    """One error per target day and issue stage; update only after official publication."""
    columns = ["day", "issue_at", "label_at", "actual", "stage", "season", "regime", f"raw_{source}"]
    records = frame.loc[frame[f"raw_{source}"].notna() & frame.actual.notna()
                        & frame.label_at.gt(frame.issue_at), columns]
    records = records.sort_values("issue_at").drop_duplicates(["day", "stage"]).copy()
    records["error"] = records[f"raw_{source}"] - records.actual
    records["absolute_error"] = records.error.abs()
    result = np.full((len(frame), 3), np.nan, dtype="float32")
    for keys, minimum in ((["stage"], 5), (["stage", "season"], 10), (["stage", "season", "regime"], 20)):
        history = records.groupby(keys, observed=True).indices
        for key, ids in frame.groupby(keys, observed=True).indices.items():
            archive = records.iloc[history.get(key, [])].sort_values("label_at")
            starts = pd.DatetimeIndex(archive.label_at).as_unit("ns").asi8
            issue = pd.DatetimeIndex(frame.issue_at.iloc[ids]).as_unit("ns").asi8
            count = starts.searchsorted(issue, side="left")
            use = count >= minimum
            data = archive[["error", "absolute_error"]].to_numpy().cumsum(axis=0)
            result[ids[use], :2] = data[count[use] - 1] / count[use, None]
            result[ids[use], 2] = count[use]
    return result


def prepare_features(frame, runs, batch_size):
    provider = Provider(runs, SOURCES)
    metadata, columns = [], []
    for first in range(0, len(frame), batch_size):
        audit, features = sources_batch(frame.iloc[first:first + batch_size], runs, provider)
        metadata.append(audit)
        columns.append(features)
    frame = pd.concat([frame, pd.concat(metadata), pd.concat(columns)], axis=1)
    histories, means = {}, {}
    for source in SOURCES:
        history = conditional_history(frame, source)
        for i, field in enumerate(("bias", "mae", "sample_days")):
            histories[f"nwp__dis__history_{source}_{field}"] = history[:, i]
        means[source] = history[:, 1]
    for i, j in PAIRS:
        histories[f"nwp__dis__history_mae_{pair_name((i, j))}"] = means[i] - means[j]
    return pd.concat([frame, pd.DataFrame(histories, index=frame.index)], axis=1)


def static_nodes(frame, sources, stations, enhanced):
    """The existing static GNN consumes station-level summaries."""
    nodes = []
    for source in sources:
        prefix = f"nwp__{source}__{stations[0]}_"
        hourly = f"{prefix}temp_f_h"
        suffixes = [name.removeprefix(prefix) for name in frame
                    if name.startswith(prefix) and not name.startswith(hourly)]
        nodes.append(np.stack([frame[[f"nwp__{source}__{station}_{field}" for field in suffixes]]
                               .to_numpy(dtype="float32") for station in stations], axis=1))
    if enhanced:
        nodes.append(context_nodes(frame, stations))
    return np.concatenate(nodes, axis=-1)


CONTEXT = tuple(f"{kind}_{pair_name(pair)}" for pair in PAIRS
                for kind in ("daily_high", "daily_peak", "mean_abs_spatial"))
HISTORY = tuple(f"history_{source}_{field}" for source in SOURCES for field in ("bias", "mae"))
HOURLY = (*STATS, *(f"{prefix}{pair_name(pair)}" for pair in PAIRS for prefix in ("", "spatial_", "rate_")),
          "spread_revision")


def context_nodes(frame, stations):
    spatial = [frame[[f"nwp__dis__{station}_{tag}" for tag in CONTEXT]].to_numpy(dtype="float32")
               for station in stations]
    history = frame[[f"nwp__dis__{tag}" for tag in HISTORY]].to_numpy(dtype="float32")
    return np.concatenate([np.stack(spatial, axis=1),
                           np.broadcast_to(history[:, None], (len(frame), len(stations), len(HISTORY)))], axis=-1)


class TrioDisagreement(Provider):
    """Expose engineered channels to the existing temporal encoder and graph."""

    def __init__(self, runs):
        super().__init__(runs, SOURCES)
        self.base_schema = self.schema
        self.schema = Schema(self.schema.stations, (*SOURCES, *HOURLY, *CONTEXT, *HISTORY), self.schema.fields)
        self.by_source = runs

    def get(self, frame, hours=24):
        # The base provider uses the same station and field axes.
        selections = self.select_runs(frame)
        path = super().get(frame, hours, selections=selections)
        prior = antecedent(self.by_source, selections, path.valid_at, self.schema.stations, self.schema.fields)
        extra = disagreements(path, prior, self.base_schema)
        additional = len(self.schema.models) - len(SOURCES)
        out = np.full((*path.values.shape[:3], additional, len(self.schema.fields)), np.nan, dtype="float32")
        for j, name in enumerate(HOURLY):
            cube = extra[name]
            names = COMPARABLE if cube.shape[-1] > 1 else (TEMP,)
            indices = [self.schema.fields.index(field) for field in names]
            out[..., j, :][..., indices] = cube
        context = context_nodes(frame, self.schema.stations)
        out[..., len(HOURLY):, self.schema.fields.index(TEMP)] = context[:, :, None, :]
        age = np.pad(path.initialization_age, ((0, 0), (0, additional)), constant_values=np.nan)
        return Trajectory(np.concatenate([path.values, out], axis=3), path.valid_at, path.relative_hours,
                          path.local_hours, path.settlement_day, age)
