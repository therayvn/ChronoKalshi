"""Causal initialized NWP selection and explicitly marked partial coverage."""

import numpy as np
import pandas as pd

from ..features import read_files
from ..store import utc

MODELS = ("hrrr", "gfs", "ifs", "rrfs", "gefs", "gefs_mean")
FIELDS = ("temp_f", "dewpoint_f", "cloud_cover", "wind_speed_10m", "wind_direction_10m",
          "shortwave_radiation", "boundary_layer_height", "snow_depth", "precipitation",
          "temperature_850hPa")


def initialized_rows(root, models=None, start=None, end=None):
    paths = sorted(root.glob("normalized/nwp/source=*/model=*/month=*/rows.parquet"))
    if models is not None:
        paths = [p for p in paths if p.parts[-3].removeprefix("model=") in models
                 and p.parts[-4] != "source=open_meteo_history"
                 and start[:7] <= p.parts[-2].removeprefix("month=") <= end[:7]]
    rows = read_files(paths, ["station", "init_at", "valid_at", "source", "model", "member", *FIELDS])
    for key in ("init_at", "valid_at"):
        rows[key] = utc(rows[key]).astype("datetime64[ns, UTC]")
    return rows.dropna(subset=["init_at", "valid_at", "temp_f"]).loc[
        lambda x: x.valid_at.ge(x.init_at)].copy()


def extreme(values, target, axis=-1):
    finite = np.isfinite(values)
    fill = -np.inf if target == "max" else np.inf
    op = np.max if target == "max" else np.min
    result = op(np.where(finite, values, fill), axis=axis)
    return np.where(np.isfinite(result), result, np.nan)


def future_grid(frame, minutes):
    return (utc(frame.start_at).array.as_unit("ns").asi8[:, None] +
            np.arange(0, 1440, minutes)[None, :] * pd.Timedelta(minutes=1).value)


def _trajectory(block, valid, stations, members, interval):
    keys = pd.MultiIndex.from_product([pd.to_datetime(valid, utc=True), stations, members],
                                      names=["valid_at", "station", "member"])
    indexed = block.drop_duplicates(["valid_at", "station", "member"]).set_index(keys.names)[list(FIELDS)]
    # Native hourly points remain the benchmark grid. Finer inference can use linear interpolation
    # between adjacent hourly forecast points from the same run.
    if interval < 60:
        times = keys.levels[0]
        wide = (indexed.unstack(["station", "member"]).sort_index()
                .reindex(indexed.index.levels[0].union(times)))
        clock = np.asarray(wide.index.as_unit("ns").asi8 / pd.Timedelta(minutes=1).value, dtype=float)
        native = pd.DataFrame(np.where(wide.notna(), clock[:, None], np.nan),
                              index=wide.index, columns=wide.columns)
        bracketed = native.bfill().sub(native.ffill()).le(60)
        indexed = (wide.interpolate(method="time", limit_area="inside").where(bracketed)
                   .stack(["station", "member"], future_stack=True))
    return indexed.reindex(keys).to_numpy(dtype=np.float32).reshape(
        len(valid), len(stations), len(members), len(FIELDS))


def select(frame, rows, stations, settings, target):
    """Prefer the newest complete run, falling back to the newest partial run."""
    interval = settings["trajectory_minutes"]
    if interval not in (1, 5, 15, 60):
        raise ValueError("Trajectory cadence must be 1, 5, 15 or 60 minutes")
    valid = future_grid(frame, interval)
    issues = utc(frame.issue_at).array.as_unit("ns").asi8
    future = valid >= issues[:, None]
    # An observation at issue time is eligible. A model value at issue time is useful
    # for bridging the trajectory and is inside the half-open climate window.
    expected = future.sum(axis=1)
    age = pd.Timedelta(hours=settings["max_run_age_hours"]).value
    publication = pd.Timedelta(hours=settings.get("raw_publication_lag_hours", 0)).value
    cohorts = frame.groupby("day").indices
    climate = frame.groupby("day", sort=False).start_at.first()
    days = climate.index.to_numpy()
    starts = climate.array.as_unit("ns").asi8
    products = {}
    for name in MODELS:
        subset = rows.loc[rows.model.eq(name)]
        members = sorted(subset.member.dropna().unique())
        ensembles = name == "gefs"
        ranked = {}
        for (init, source), block in subset.groupby(["init_at", "source"], sort=True):
            iv = init.value
            max_valid = block.valid_at.max().value
            if max_valid < iv:
                continue
            for day in days[(starts <= max_valid) & (starts + pd.Timedelta(days=1).value > iv)
                            & (starts <= iv + age + pd.Timedelta(hours=16).value)]:
                ids = cohorts[day]
                ids = ids[(issues[ids] >= iv + publication) & (issues[ids] - iv <= age) & (expected[ids] > 0)]
                if not len(ids):
                    continue
                cube = _trajectory(block, valid[ids[0]], stations, members, interval)
                local = cube[:, 0, :, 0]
                eligible_here = future[ids, :, None] & np.isfinite(local)
                count = eligible_here.sum(axis=1)
                for i, index in enumerate(ids):
                    full_members = count[i] == expected[index]
                    coverage = bool(full_members.any())
                    if not count[i].any():
                        continue
                    rank = (coverage, iv, int(count[i].max()), source.startswith("noaa"))
                    if index not in ranked or rank > ranked[index][0]:
                        mask = full_members if coverage else count[i] > 0
                        ranked[index] = (rank, cube, count[i], mask, source)
        products[name] = _materialize(ranked, future, expected, valid, issues, stations, members, target, ensembles)
    products["stitched"] = _stitch(products, settings["stitch_order"], valid, future, expected, target)
    return products


def _materialize(ranked, future, expected, valid, issues, stations, members, target, ensembles):
    n, steps = future.shape
    trajectories = {}
    provenance = {}
    deterministic = {}
    summaries = []
    for index, (rank, cube, counts, mask, source) in ranked.items():
        full, init, *_ = rank
        points = cube[:, 0, :, 0][:, mask].T.copy()
        available = points.copy()
        available[:, ~future[index]] = np.nan
        drawn = extreme(available, target)
        trajectories[index] = (list(np.asarray(members)[mask]), points)
        stamp = pd.Timestamp(init, tz="UTC")
        provenance[index] = [(source, stamp)]
        if not ensembles:
            deterministic[index] = cube[:, :, 0].copy()
        prior_slots = (valid[index] <= issues[index]) & np.isfinite(points).any(axis=0)
        near = float(np.mean(points[:, np.flatnonzero(prior_slots)[-1]])) if prior_slots.any() else np.nan
        if prior_slots.any() and issues[index] - valid[index, np.flatnonzero(prior_slots)[-1]] > pd.Timedelta(hours=1).value:
            near = np.nan
        summaries.append((index, full, int(counts.max()), np.median(drawn), np.std(drawn),
                          len(drawn), near, (issues[index] - init) / pd.Timedelta(hours=1).value))
    table = pd.DataFrame(summaries, columns=["index", "complete", "covered", "point", "spread", "members",
                                             "nwp_at_issue", "run_age_h"]).set_index("index").reindex(range(n))
    table["complete"] = table.complete.eq(True)
    table["covered"] = table.covered.fillna(0).astype(int)
    table["expected"] = expected
    return dict(table=table, deterministic=deterministic, trajectories=trajectories, provenance=provenance)


def _stitch(products, order, valid, future, expected, target):
    n, steps = valid.shape
    ids = sorted(set().union(*(products[model]["deterministic"] for model in order)))
    summaries, trajectories, provenance, deterministic = [], {}, {}, {}
    for index in ids:
        sources, hourly, chosen = [], [], None
        for model in order:
            array = products[model]["deterministic"].get(index)
            if array is None:
                continue
            if chosen is None:
                chosen = np.full_like(array, np.nan)
            take = np.isnan(chosen[:, 0, 0]) & np.isfinite(array[:, 0, 0])
            if not take.any():
                continue
            chosen[take] = array[take]
            source, init = products[model]["provenance"][index][0]
            sources.append((f"{model}/{source}", init))
            hourly.extend((int(pos), model, source, init) for pos in np.flatnonzero(take))
        point = chosen[:, 0, 0]
        remaining = np.where(future[index], point, np.nan)
        count = np.isfinite(remaining).sum()
        if not count:
            continue
        summaries.append((index, count == expected[index], count, float(extreme(remaining, target))))
        deterministic[index] = chosen
        trajectories[index] = (["stitched"], point[None, :])
        provenance[index] = sources
        # Keep the per-slot model assignment even when adjacent cycles come from different models.
        products.setdefault("stitched_slots", {})[index] = sorted(hourly)
    table = pd.DataFrame(summaries, columns=["index", "complete", "covered", "point"]).set_index("index").reindex(range(n))
    table["complete"] = table.complete.eq(True)
    table["covered"] = table.covered.fillna(0).astype(int)
    table["expected"] = expected
    return dict(table=table, deterministic=deterministic, trajectories=trajectories, provenance=provenance)


def features(frame, products, settings, target):
    columns = {}
    for model in (*MODELS, "stitched"):
        product = products[model]
        table = product["table"]
        for key in ("point", "complete", "covered", "spread", "members", "run_age_h"):
            if key in table:
                columns[f"nwp__{model}_{key}"] = table[key].astype("float32")
        if "nwp_at_issue" in table:
            residual = frame["KNYC__temp_f"] - table.nwp_at_issue
            revision = table.point.groupby(frame.day).diff()
            columns[f"nwp__{model}_recent_residual"] = residual.astype("float32")
            columns[f"nwp__{model}_revision"] = revision.astype("float32")
    positions = frame.minutes_left.to_numpy()
    hours = (positions + settings["trajectory_minutes"] - 1) // settings["trajectory_minutes"]
    for index, values in products["stitched"]["deterministic"].items():
        if not hours[index]:
            continue
        remaining = values[-hours[index]:]
        for station_i, station in enumerate(settings["station_ids"]):
            key = f"nwp__{station}_remaining_extreme"
            columns.setdefault(key, np.full(len(frame), np.nan, dtype=np.float32))[index] = extreme(
                remaining[:, station_i, 0], target)
        for field_i, field in enumerate(FIELDS[1:], 1):
            column = remaining[:, 0, field_i]
            if np.isfinite(column).any():
                columns.setdefault(f"nwp__future_{field}", np.full(len(frame), np.nan, dtype=np.float32))[index] = np.nanmean(column)
    frame = pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
    deterministic = frame[[f"nwp__{m}_point" for m in MODELS[:4]]]
    frame["nwp__disagreement"] = deterministic.max(axis=1) - deterministic.min(axis=1)
    frame["nwp__disagreement"] = frame["nwp__disagreement"].where(deterministic.notna().sum(axis=1) >= 2)
    return frame
