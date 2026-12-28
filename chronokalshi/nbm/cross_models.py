"""Time-matched comparisons with initialized archives already in the lake."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..ifs_archive import ARCHIVE_START, ARCHIVED_OPERATIONAL_START, archive_paths
from ..features import weather_day
from .features import HOUR, KEY, TEMP

# Conservative replay assumptions for initialized runs missing provider receipt stamps.
MODEL_LAGS = {"hrrr": 3, "rrfs": 6, "gfs": 6}
PATHS = {"hrrr": ("noaa_hrrr_zarr", "noaa_hrrr_grib"),
         "rrfs": ("open_meteo_single",), "gfs": ("open_meteo_single",)}


def read_range(paths, columns, time, first, last):
    frames = []
    for path in paths:
        schema = pq.ParquetFile(path).schema_arrow.names
        filters = [(time, ">=", first), (time, "<", last)]
        frame = pq.read_table(path, columns=[name for name in columns if name in schema],
                              filters=filters, partitioning=None).to_pandas()
        if not frame.empty:
            frames.append(frame.reindex(columns=columns))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def read_models(root, first, last):
    months = pd.period_range(first.tz_localize(None), last.tz_localize(None), freq="M")
    out = []
    paths = archive_paths(root, max(first, ARCHIVE_START), last)
    if paths:
        ifs = read_range(paths, ["station_id", "initialization_time_utc", "available_time_utc",
                                "valid_time_utc", "variable", "value", "availability_basis"],
                         "initialization_time_utc", max(first, ARCHIVED_OPERATIONAL_START), last)
        ifs = ifs.loc[ifs.variable.eq(TEMP) & ifs.availability_basis.isin(["recorded", "reported", "estimated"])
                      & ifs.initialization_time_utc.ge(ARCHIVED_OPERATIONAL_START)].copy()
        ifs["value"] = ifs.value * 1.8 + 32
        ifs = ifs.rename(columns={"station_id": "station", "initialization_time_utc": "init_at",
                                  "available_time_utc": "available_at", "valid_time_utc": "valid_at"})
        # The existing IFS replay enforces an eight-hour floor for estimated availability.
        estimated = ifs.availability_basis.eq("estimated")
        floor = ifs.init_at + 8 * HOUR
        ifs.loc[estimated, "available_at"] = ifs.available_at.where(ifs.available_at.ge(floor), floor).loc[estimated]
        out.append(ifs.assign(model="ifs", source="ifs_hres_single_runs", temperature_std_f=np.nan))
    for model, sources in PATHS.items():
        frames = []
        for source in sources:
            paths = [root / f"normalized/nwp/source={source}/model={model}/month={month}/rows.parquet" for month in months]
            values = read_range((path for path in paths if path.exists()), [
                "station", "valid_at", "init_at", "available_at", "temp_f", "member", "native_grid_aligned",
                "temperature_std_f"], "init_at", first, last)
            if values.empty:
                continue
            values = values.loc[values.init_at.notna() & values.temp_f.notna() & values.member.eq("deterministic")
                                & ~values.native_grid_aligned.eq(False)].copy()
            values["init_at"] = pd.to_datetime(values.init_at, utc=True)
            logged = pd.to_datetime(values.available_at, utc=True)
            assumed = values.init_at + MODEL_LAGS[model] * HOUR
            values["available_at"] = logged.fillna(assumed)
            values["availability_basis"] = np.where(logged.notna(), "reported", "assumed_latency")
            frames.append(values.rename(columns={"temp_f": "value"}).assign(
                model=model, source=source, variable=TEMP))
        if frames:
            by_priority = pd.concat(frames, ignore_index=True)
            # Native HRRR Zarr and GRIB are mirrors of the same cycle. Keep per-lead provenance.
            out.append(by_priority.drop_duplicates(["station", "init_at", "valid_at"], keep="first")
                       .assign(source=f"{model}_initialized"))
    if not out:
        return pd.DataFrame()
    result = pd.concat(out, ignore_index=True)
    good = (result.init_at.between(first, last, inclusive="left") & result.available_at.gt(result.init_at)
            & result.valid_at.ge(result.init_at))
    return result.loc[good]


def track_stats(track):
    ordered = track.sort_index()
    values = ordered.to_numpy()
    times = ordered.index
    elapsed = (times[-1] - times[0]) / HOUR
    return values.max(), times[values.argmax()], (values[-1] - values[0]) / elapsed if elapsed else np.nan


def latest_track(cycles, issue):
    for init, frame in cycles:
        if issue - 48 * HOUR <= init <= issue:
            rows = frame.loc[frame.available_at.le(issue) & (frame.index >= issue)]
            if not rows.empty:
                return init, rows
    return None, None


def compare(trajectories, models):
    if trajectories.empty or models.empty:
        return pd.DataFrame(), pd.DataFrame()
    temp = trajectories.loc[trajectories.variable.eq(TEMP) & trajectories.statistic.isin(["deterministic", "mean"])]
    spreads = trajectories.loc[trajectories.variable.eq(TEMP) & trajectories.statistic.eq("stddev")]
    spreads = spreads.drop_duplicates([*KEY, "station", "product", "valid_at"]).set_index(
        [*KEY, "station", "product", "valid_at"]).value
    models = models.assign(day=weather_day(pd.DatetimeIndex(models.valid_at)))
    by_station = {}
    for (day, station, model), rows in models.groupby(["day", "station", "model"], sort=False):
        cycles = [(init, block.drop_duplicates("valid_at").set_index("valid_at").sort_index())
                  for init, block in rows.groupby("init_at", sort=True)]
        by_station.setdefault((day, station), {})[model] = cycles[::-1]
    features, details = [], []
    for (day, issue, station), comparable in temp.groupby([*KEY, "station"], sort=False):
        if (day, station) not in by_station:
            continue
        nbm_products = {product: rows.drop_duplicates("valid_at").set_index("valid_at")
                        for product, rows in comparable.loc[comparable.valid_at.ge(issue)].groupby("product", sort=False)}
        nbm_stats = {product: track_stats(frame.value) for product, frame in nbm_products.items()}
        for model, cycles in by_station[(day, station)].items():
            init, latest = latest_track(cycles, issue)
            if latest is None:
                continue
            peak, time, ramp = track_stats(latest.value)
            for product, nbm in nbm_products.items():
                common = nbm.index.intersection(latest.index, sort=True)
                if not len(common):
                    continue
                weather, comparison = nbm.loc[common], latest.loc[common]
                nbm_values = weather.value.to_numpy(dtype="float64", na_value=np.nan)
                comparison_values = comparison.value.to_numpy(dtype="float64", na_value=np.nan)
                delta = nbm_values - comparison_values
                nbm_peak, nbm_time, nbm_ramp = nbm_stats[product]
                spread_keys = pd.MultiIndex.from_arrays([[day] * len(common), [issue] * len(common),
                                                         [station] * len(common), [product] * len(common), common])
                spread_difference = spreads.reindex(spread_keys).to_numpy() - comparison.temperature_std_f.to_numpy()
                metadata = dict(day=day, issue_at=issue, station=station, product=product, comparison_model=model,
                                comparison_init_at=init)
                features.append(dict(metadata, comparison_available_at=latest.available_at.max(),
                                     overlap_points=len(common), mean_temperature_difference_f=pd.Series(delta).mean(),
                                     max_temperature_difference_f=nbm_peak - peak,
                                     peak_timing_difference_hours=(nbm_time - time) / HOUR,
                                     warming_difference_f_per_hour=nbm_ramp - ramp,
                                     mean_uncertainty_difference_f=pd.Series(spread_difference, dtype="float64").mean()))
                details.append(pd.DataFrame(dict(metadata, valid_at=pd.DatetimeIndex(common).as_unit("ns"), value_nbm=nbm_values,
                                                 value_comparison=comparison_values,
                                                 available_at_nbm=weather.available_at.array,
                                                 available_at_comparison=comparison.available_at.array,
                                                 availability_basis_comparison=comparison.availability_basis.array,
                                                 temperature_std_f=comparison.temperature_std_f.to_numpy(),
                                                 difference_f=delta)))
    if not details:
        return pd.DataFrame(features), pd.DataFrame()
    long = pd.concat(details, ignore_index=True)
    keys = [*KEY, "station", "product", "valid_at"]
    stats = (long.assign(squared=long.value_comparison**2).groupby(keys)
             .agg(count=("value_comparison", "size"), total=("value_comparison", "sum"),
                  squared=("squared", "sum"), nbm=("value_nbm", "first")))
    variance = (stats.squared + stats.nbm**2 - (stats.total + stats.nbm)**2 / (stats["count"] + 1)) / stats["count"]
    dispersion = np.sqrt(variance.clip(lower=0)).rename("cross_model_dispersion_f")
    synoptic = long.merge(dispersion, on=keys, how="left")
    return pd.DataFrame(features), synoptic
