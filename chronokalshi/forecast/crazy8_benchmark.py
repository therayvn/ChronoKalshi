"""Paired Central Park verification for the frozen Crazy 8 settlement PMF."""

import json
from pathlib import Path

from joblib import load
import numpy as np
import pandas as pd
import torch

from ..features import CONTEXT_COLUMNS, OBS_COLUMNS, exact_observations, read_observations, station_reports
from ..ifs_archive import archive_paths
from ..nbm.nwp import read_temperatures
from .boosted_gnn import SMOOTH, STATIC, XGB, Encoder, benchmark_mass
from .boosted_gnn_run import DEFAULT_BENCHMARK, archive_mass
from .clock_blend import CRAZY8
from .crazy8_history import HOUR, MODELS, historical_name
from .data import EASTERN, cli_labels, running_extremes
from .distributions import settlement_bins
from .extended_metrics import block_indices, clock_slot
from .ifs_inference import point_in_time
from .ifs_run import validate_schedule


COMPONENTS = [XGB, STATIC]
HISTORY = [historical_name(model) for model in MODELS]
IFS_PIT = "ECMWF IFS HRES · Single run at issuance"
HRRR_PIT = "NOAA HRRR · Single run at issuance"
GFS_PIT = "NOAA GFS · Single run at issuance"
NBH_PIT = "NOAA NBM NBH · Single run at issuance"
PIT_CONTROLS = {"ifs": IFS_PIT, "hrrr": HRRR_PIT, "gfs": GFS_PIT}
LEVELS = (.5, .8, .9, .95)


def read_benchmark(lake):
    lake = Path(lake)
    benchmark = lake / DEFAULT_BENCHMARK
    settings = json.loads((benchmark / "configuration.json").read_text())["settings"]
    schedule = pd.read_parquet(benchmark / "schedule.parquet")
    audit = validate_schedule(schedule).set_index("check").violations.to_dict()
    held = schedule.split.eq("test") & schedule.actual.notna()
    end_of_fit = schedule.loc[schedule.split.isin(["train", "validation"]), "label_at"].max()
    first_test = schedule.loc[held, "issue_at"].min()
    cutoff = schedule.observation_cutoff_utc
    xgb = load(benchmark / "models/xgboost_residual_ifs.joblib")
    static_root = lake / "forecast/extended_probabilistic_max"
    static = torch.load(static_root / "models/stgnn_static.pt", map_location="cpu", weights_only=False)
    static_splits = pd.read_parquet(static_root / "splits.parquet")
    last_static_fit = static_splits.loc[static_splits.split.isin(["train", "validation"]), "last_day"].max()
    features = xgb["features"]
    allowed_features = ("nwp__ifs_", "spatial__", *(s + "__" for s in settings["station_ids"]))
    shared = {"season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme", "previous_cli"}
    audit.update({
        "unexpected_station_cutoff": int(cutoff.ne(schedule.issue_at - pd.Timedelta(
            minutes=settings["observation_delay_minutes"])).sum()),
        "fit_or_calibration_labels_overlap_test": int(not end_of_fit < first_test),
        "legacy_gnn_fit_dates_overlap_test": int(not last_static_fit < settings["test_start"]),
        "legacy_gnn_has_future_inputs": int(static["architecture"]["future_fields"] != 0),
        "xgboost_missing_saved_residual_calibration": int(not len(xgb["calibration"][0])),
        "unexpected_xgboost_features": sum(not (name in shared or name.startswith(allowed_features)) for name in features),
        "unexpected_xgboost_residual_source": int(xgb["residual_base"] != "raw_ifs_archived_hours"),
        "test_labels_already_published_at_issuance": int(schedule.loc[held, "label_at"].le(
            schedule.loc[held, "issue_at"]).sum()),
    })
    if any(audit.values()):
        raise ValueError(f"Frozen forecast audit failed: {audit}")
    classes = range(settings["outcome_min"] - 1, settings["outcome_max"] + 2)
    mass = {name: values[held] for name, values in archive_mass(benchmark, schedule, settings).items()}
    frame = schedule.loc[held].reset_index(drop=True)
    frame["slot"] = clock_slot(frame)
    frame["gnn_weight"] = np.where(mass[STATIC].any(axis=1), np.where(
        mass[XGB].any(axis=1), SMOOTH.gnn_weight(frame.slot), 1.), 0.)
    frame["xgb_weight"] = np.where(mass[CRAZY8].any(axis=1), 1 - frame.gnn_weight, 0.)
    frame["operational"] = frame.availability_basis.isin(["recorded", "estimated"])
    frame["both_components"] = mass[XGB].any(axis=1) & mass[STATIC].any(axis=1)
    return frame, mass, np.array(classes), settings, pd.Series(audit, name="violations")


def civil_bounds(days):
    dates = pd.DatetimeIndex(pd.to_datetime(days))
    return dates.tz_localize(EASTERN).tz_convert("UTC"), (dates + pd.Timedelta(days=1)).tz_localize(
        EASTERN).tz_convert("UTC")


def replay_audit(lake, rows, mass, settings):
    """Compare the archived PMFs with checkpoint inference before, during and after the handoff."""
    lake = Path(lake)
    selected = rows.loc[rows.operational & rows.both_components & rows.slot.isin([6, 12, 18])]
    dates = selected.groupby("day").slot.nunique().loc[lambda n: n.eq(3)].index
    if dates.empty:
        return pd.DataFrame()
    torch.set_num_threads(settings["threads"])
    xgb = load(lake / DEFAULT_BENCHMARK / "models/xgboost_residual_ifs.joblib")
    static = Encoder(lake / "forecast/extended_probabilistic_max/models/stgnn_static.pt", settings)
    audit = []
    for row in selected.loc[selected.day.eq(dates[len(dates) // 2])].itertuples():
        frame, _, _ = point_in_time(lake, row.day, row.issue_at, settings, hindcast=False)
        forecasts = benchmark_mass(frame, xgb, static, settings)
        if (frame.initialization_time_utc.iat[0] != row.initialization_time_utc
                or frame.available_time_utc.iat[0] != row.available_time_utc
                or not np.isclose(frame.observed_extreme.iat[0], row.observed_extreme, equal_nan=True)):
            raise ValueError(f"Saved as-of inputs differ from fresh point-in-time replay at {row.issue_at}")
        for model, pmf in forecasts.items():
            audit.append(dict(day=row.day, slot=row.slot, model=model,
                              max_pmf_difference=np.abs(mass[model][row.Index] - pmf[0]).max()))
    result = pd.DataFrame(audit)
    if result.max_pmf_difference.gt(2e-6).any():
        raise ValueError("Frozen checkpoint replay differs from the saved PMFs")
    return result


def civil_running_high(reports, rows):
    data = reports.dropna(subset=["temp_f"]).copy()
    data["day"] = data.observed_at.dt.tz_convert(EASTERN).dt.strftime("%Y-%m-%d")
    data = data.sort_values("available_at")
    high = np.full(len(rows), np.nan)
    for day, available in data.groupby("day", sort=False):
        ids = rows.index[rows.day.eq(day)]
        pos = np.searchsorted(pd.DatetimeIndex(available.available_at).as_unit("ns").asi8,
                              pd.DatetimeIndex(rows.loc[ids, "observation_cutoff_utc"]).as_unit("ns").asi8,
                              side="right") - 1
        high[ids] = np.where(pos >= 0, np.maximum.accumulate(available.temp_f.to_numpy())[pos.clip(0)], np.nan)
    return high


def observation_diagnostics(lake, rows):
    civil_start, civil_end = civil_bounds(rows.day)
    weather = read_observations(lake, ["KNYC"], min(rows.start_at.min(), civil_start.min()),
                               max(rows.end_at.max(), civil_end.max()), [*OBS_COLUMNS, *CONTEXT_COLUMNS])
    reports = station_reports(weather, "KNYC")
    recomputed = running_extremes(reports, rows.assign(issue_at=rows.observation_cutoff_utc), "max")
    mismatch = int((~np.isclose(recomputed, rows.observed_extreme, equal_nan=True)).sum())
    measurements = exact_observations(weather, "KNYC", research_event_time=True)
    return measurements, civil_running_high(reports, rows), {
        "KNYC reports": len(reports), "receipt timestamps absent": int(reports.received_at.isna().sum()),
        "archived observed highs differing from current lake replay": mismatch}


def day_times(start, end):
    return pd.date_range(start, end, freq="h", inclusive="left")


def raw_high(issue, times, temperature, observed):
    """Require every valid hour used by a maximum. Missing past hours may be irrelevant."""
    future = temperature[times > issue]
    full = temperature.max() if len(temperature) and np.isfinite(temperature).all() else np.nan
    if not len(future):
        return observed, full
    remaining = np.fmax(observed, future.max()) if np.isfinite(future).all() else np.nan
    return remaining, full


def historical_highs(rows, paths, *, civil_observed=None):
    civil = civil_observed is not None
    if civil:
        start, end = civil_bounds(rows.day)
        windows = rows.assign(start_at=start, end_at=end, observed_extreme=civil_observed)
    else:
        windows = rows
    forecasts = {}
    for model, path in paths.items():
        high = np.full((len(windows), 2), np.nan)
        for _, day in windows.groupby("day", sort=False):
            times = day_times(day.start_at.iloc[0], day.end_at.iloc[0])
            values = path.reindex(times).to_numpy()
            if not np.isfinite(values).any():
                continue
            for issue in day.itertuples():
                high[issue.Index] = raw_high(issue.issue_at, times, values, issue.observed_extreme)
        forecasts[historical_name(model)] = high
    return forecasts


def archived_runs(lake, rows):
    first, last = rows.issue_at.agg(["min", "max"])
    archive = archive_paths(lake, first - 36 * HOUR, last)
    if archive:
        ifs = pd.concat([pd.read_parquet(p, columns=["initialization_time_utc", "valid_time_utc", "value"],
                         filters=[("station_id", "==", "KNYC"), ("variable", "==", "temperature_2m")])
                         for p in archive], ignore_index=True)
        yield IFS_PIT, ifs.rename(columns={"initialization_time_utc": "init_at", "valid_time_utc": "valid_at"}).assign(
            temp_f=ifs.value * 1.8 + 32), None, None
    for source, model, lag, age in [("noaa_hrrr_zarr", "hrrr", 3, 12), ("open_meteo_single", "gfs", 6, 36)]:
        directory = lake / f"normalized/nwp/source={source}/model={model}"
        files = sorted(directory.glob("month=*/rows.parquet"))
        parts = [pd.read_parquet(p, columns=["init_at", "valid_at", "temp_f"],
                 filters=[("station", "==", "KNYC"), ("init_at", ">=", first - age * HOUR),
                          ("init_at", "<=", last)]) for p in files
                 if f"month={first - age * HOUR:%Y-%m}" <= p.parent.name <= f"month={last:%Y-%m}"]
        if parts:
            yield PIT_CONTROLS[model], pd.concat(parts, ignore_index=True), lag, age
    nbh = read_temperatures(lake, first - 25 * HOUR, last)
    if not nbh.empty:
        yield NBH_PIT, nbh, None, 25


def released_initializations(archive, issues, max_age):
    releases = archive.groupby("init_at").available_at.max()
    inits = pd.DatetimeIndex(releases.index)
    issues = pd.DatetimeIndex(issues)
    starts = inits.searchsorted(issues - max_age * HOUR, side="right")
    stops = inits.searchsorted(issues, side="right")
    selected = []
    for lo, hi, issue in zip(starts, stops, issues):
        candidates = releases.iloc[lo:hi]
        eligible = candidates.index[candidates.le(issue)]
        selected.append(eligible[-1] if len(eligible) else pd.NaT)
    return selected


def single_run_highs(lake, rows):
    results = {}
    for name, archive, lag, max_age in archived_runs(Path(lake), rows):
        archive = archive.dropna(subset=["init_at", "valid_at"]).drop_duplicates(["init_at", "valid_at"])
        if archive.empty:
            continue
        runs = {init: run.set_index("valid_at").temp_f for init, run in archive.groupby("init_at")}
        if name == IFS_PIT:
            selected = rows.initialization_time_utc.where(rows.operational).to_list()
        elif lag is None:
            selected = released_initializations(archive, rows.issue_at, max_age)
        else:
            inits = pd.DatetimeIndex(list(runs))
            selected = inits.searchsorted(pd.DatetimeIndex(rows.issue_at) - lag * HOUR, side="right") - 1
            selected = [inits[i] if i >= 0 and issue - inits[i] < max_age * HOUR else pd.NaT
                        for i, issue in zip(selected, rows.issue_at)]
        forecast = np.full(len(rows), np.nan)
        for row, init in zip(rows.itertuples(), selected):
            if init in runs:
                times = day_times(row.start_at, row.end_at)
                path = runs[init].reindex(times).to_numpy()
                forecast[row.Index] = raw_high(row.issue_at, times, path, row.observed_extreme)[0]
        results[name] = forecast
    return results


def errors(point, actual):
    signed = point - actual
    absolute = np.abs(signed)
    return pd.DataFrame(dict(point=point, error=signed, absolute=absolute, squared=signed ** 2,
                             exact=np.where(np.isfinite(point), absolute == 0, np.nan),
                             within1=np.where(np.isfinite(point), absolute <= 1, np.nan),
                             within2=np.where(np.isfinite(point), absolute <= 2, np.nan)))


def score(rows, mass, grid, forecasts):
    truth = rows.actual.to_numpy()
    result = {}
    for name, probability in mass.items():
        available = probability.any(axis=1)
        cdf = probability.cumsum(axis=1, dtype=float).clip(0, 1)
        target = truth[:, None] <= grid[:-1]
        rps = np.square(cdf[:, :-1] - target).sum(axis=1)
        quantile = lambda q: grid[(cdf < q).sum(axis=1).clip(max=len(grid) - 1)]
        table = errors(np.where(available, quantile(.5), np.nan), truth)
        table["rps"] = table["crps"] = np.where(available, rps, np.nan)
        left_index = np.searchsorted(grid, truth, side="left") - 1
        right_index = np.searchsorted(grid, truth, side="right") - 1
        left = np.where(left_index >= 0, cdf[np.arange(len(rows)), left_index], 0.)
        right = np.where(right_index >= 0, cdf[np.arange(len(rows)), right_index], 0.)
        table["pit"] = np.where(available, left + np.random.default_rng(23).random(len(rows)) * (right - left), np.nan)
        for level in LEVELS:
            lo, hi = quantile((1 - level) / 2), quantile((1 + level) / 2)
            tag = f"{level:.0%}"
            table[f"lo {tag}"] = np.where(available, lo, np.nan)
            table[f"hi {tag}"] = np.where(available, hi, np.nan)
            table[f"coverage {tag}"] = np.where(available, (lo <= truth) & (truth <= hi), np.nan)
            table[f"width {tag}"] = np.where(available, hi - lo, np.nan)
        result[name] = table
    for name, values in forecasts.items():
        available = np.isfinite(values)
        point = np.full(len(rows), np.nan)
        point[available] = settlement_bins(values[available], grid[1], grid[-2])
        table = errors(point, truth)
        table["crps"] = table.absolute
        result[name] = table
    return result


def weighted_quantile(values, weights, fractions):
    order = np.argsort(values)
    clock = np.cumsum(weights[order]) / weights.sum()
    return values[order][np.searchsorted(clock, fractions).clip(max=len(clock) - 1)]


def aggregate(scores, rows, ids):
    values = scores.loc[ids].assign(day=rows.loc[ids, "day"]).dropna(subset=["crps"])
    if values.empty:
        return dict(days=0, issues=0)
    daily = values.groupby("day")
    means = daily.mean(numeric_only=True).mean()
    weighted = 1. / daily.crps.transform("size").to_numpy()
    quantiles = weighted_quantile(values.absolute.to_numpy(), weighted, [.5, .9, .95])
    return dict(days=len(daily), issues=len(values), first=values.day.min(), last=values.day.max(),
                mae=means.absolute, rmse=np.sqrt(means.squared), bias=means.error, median_ae=quantiles[0],
                p90_ae=quantiles[1], p95_ae=quantiles[2], exact=means.exact, within1=means.within1,
                within2=means.within2, crps=means.crps, rps=means.get("rps", np.nan))


def paired(a, b, rows, ids, settings, *, intervals=True):
    """Positive gain and skill favor a. Average issues within a date, then weight dates equally."""
    joint = pd.DataFrame(dict(day=rows.loc[ids, "day"], a=a.loc[ids, "crps"], b=b.loc[ids, "crps"],
                              mae_a=a.loc[ids, "absolute"], mae_b=b.loc[ids, "absolute"])).dropna()
    if joint.empty:
        return dict(days=0, issues=0, crazy_crps=np.nan, reference_crps=np.nan, gain=np.nan,
                    skill=np.nan, win=np.nan, tie=np.nan, mae_gain=np.nan, mae_skill=np.nan)
    joint["win"] = joint.a.lt(joint.b)
    joint["tie"] = joint.a.eq(joint.b)
    daily = joint.groupby("day").mean()
    mean = daily.mean()
    result = dict(days=len(daily), issues=len(joint), first=daily.index.min(), last=daily.index.max(),
                  crazy_crps=mean.a, reference_crps=mean.b, gain=mean.b - mean.a,
                  skill=1 - mean.a / mean.b if mean.b else np.nan, win=mean.win, tie=mean.tie,
                  mae_gain=mean.mae_b - mean.mae_a,
                  mae_skill=1 - mean.mae_a / mean.mae_b if mean.mae_b else np.nan)
    if intervals and len(daily) >= 8:
        days = pd.date_range(daily.index.min(), daily.index.max(), freq="D").strftime("%Y-%m-%d")
        draws = block_indices(days, settings)
        samples = daily.reindex(days).to_numpy()[draws]
        count = np.isfinite(samples[:, :, 0]).sum(axis=1)
        estimates = np.nansum(samples[count > 0], axis=1) / count[count > 0, None]
        ca, cb, ma, mb, win, _ = estimates.T
        for key, values in {"gain": cb - ca, "skill": 1 - ca / np.where(cb > 0, cb, np.nan),
                            "win": win, "mae_gain": mb - ma,
                            "mae_skill": 1 - ma / np.where(mb > 0, mb, np.nan)}.items():
            if np.isfinite(values).any():
                result[f"{key}_lo"], result[f"{key}_hi"] = np.nanquantile(values, [.025, .975])
    return result


def pair_table(scores, rows, ids, settings, *, names=HISTORY, by=None, intervals=True):
    groups = [("Overall", ids)] if by is None else rows.loc[ids].groupby(by, observed=True).groups.items()
    return pd.DataFrame([dict(group=label, model=name, **paired(scores[CRAZY8], scores[name], rows, subset,
                        settings, intervals=intervals)) for label, subset in groups for name in names])


def daily_weather(lake, rows, measurements):
    """Retrospective attribution only. All weather summaries use the official target window."""
    lake = Path(lake)
    start, end = rows.start_at.min(), rows.end_at.max()
    source = lake / "normalized/nwp/source=open_meteo_history/model=ifs"
    radiation = [pd.read_parquet(p, columns=["valid_at", "shortwave_radiation"], filters=[("station", "==", "KNYC")])
                 for p in sorted(source.glob("month=*/rows.parquet"))
                 if f"month={start:%Y-%m}" <= p.parent.name <= f"month={end:%Y-%m}"]
    solar = (pd.concat(radiation).drop_duplicates("valid_at").set_index("valid_at").shortwave_radiation.sort_index()
             if radiation else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
    clouds = measurements.reindex(columns=["skyc1", "skyc2", "skyc3", "skyc4"]).apply(
        lambda layer: layer.map({"CLR": 0, "SKC": 0, "FEW": .2, "SCT": .45, "BKN": .75, "OVC": 1, "VV": 1})).max(axis=1)
    weather = measurements.assign(cloud=clouds, pressure=measurements.pressure_hpa.fillna(measurements.slp_hpa))
    angle = np.deg2rad(weather.wind_from_deg)
    weather["wind_north"] = np.cos(angle).where(weather.wind_kt.gt(0))
    weather["wind_east"] = np.sin(angle).where(weather.wind_kt.gt(0))
    hourly = weather[["temp_f", "cloud", "pressure", "wind_kt", "wind_north", "wind_east"]].resample("h").mean()
    climatology = cli_labels(lake, "max")
    climatology = climatology.loc[climatology.day.str[:4].between("2002", "2020")].assign(
        doy=lambda x: pd.to_datetime("2000" + x.day.str[4:]).dt.dayofyear)
    conditions = []
    for row in rows.drop_duplicates("day").itertuples():
        path = measurements.temp_f.loc[row.start_at:row.end_at - pd.Timedelta(nanoseconds=1)].dropna()
        obs = hourly.reindex(day_times(row.start_at, row.end_at))
        rad = solar.reindex(obs.index)
        reference_day = pd.Timestamp("2000" + row.day[4:]).day_of_year
        distance = (climatology.doy - reference_day).abs()
        normals = climatology.loc[np.minimum(distance, 366 - distance).le(15), "actual"]
        wind = np.rad2deg(np.arctan2(obs.wind_east.mean(), obs.wind_north.mean())) % 360
        # At least a 45-degree wind shift plus a pressure change marks a frontal proxy.
        directions = np.rad2deg(np.arctan2(obs.wind_east, obs.wind_north)) % 360
        change = ((directions.diff(3) + 180) % 360 - 180).abs()
        warming = obs.temp_f.diff(3)
        pressure = obs.pressure.diff(3)
        front_evidence = warming.notna() & pressure.notna() & change.notna()
        front = ((warming.abs().ge(6) & pressure.abs().ge(2) & change.ge(45)) & front_evidence).any()
        conditions.append(dict(day=row.day, peak_at=path.idxmax() if len(path) else pd.NaT,
                               peak_sample=path.max(), anomaly=row.actual - normals.mean(),
                               volatility=obs.temp_f.std() if obs.temp_f.count() >= 12 else np.nan,
                               cloud=obs.cloud.mean() if obs.cloud.count() >= 8 else np.nan,
                               solar=rad.mean() if rad.count() >= 20 else np.nan,
                               wind_speed=obs.wind_kt.mean() if obs.wind_kt.count() >= 8 else np.nan,
                               wind_direction=wind if obs.wind_north.count() >= 8 else np.nan,
                               transition=warming.abs().max(),
                               frontal=("Frontal proxy" if front else "No proxy detected") if front_evidence.any()
                               else "Missing"))
    return pd.DataFrame(conditions).set_index("day")


def regimes(rows, scores, daily):
    result = rows.join(daily, on="day")
    result["hours_to_peak"] = ((result.peak_at - result.issue_at) / HOUR).where(
        np.abs(result.peak_sample - result.actual).le(2))
    calendar = pd.to_datetime(result.day)
    result["month"] = calendar.dt.strftime("%Y-%m")
    result["season"] = calendar.dt.month.map(dict.fromkeys([12, 1, 2], "DJF") | dict.fromkeys([3, 4, 5], "MAM")
                                             | dict.fromkeys([6, 7, 8], "JJA") | dict.fromkeys([9, 10, 11], "SON"))
    outcome = pd.concat([scores[name].point.rename(name) for name in HISTORY], axis=1)
    result["spread"] = (outcome.max(axis=1) - outcome.min(axis=1)).where(outcome.notna().all(axis=1))
    result["gnn_share"] = result.gnn_weight.where(result.both_components)
    result["blend_window"] = pd.cut(result.slot, [-np.inf, 8, 16, np.inf], right=False,
                                    labels=["Before 08 ET", "08–15 ET", "16 ET onward"])
    result["wind_sector"] = pd.cut((result.wind_direction + 45) % 360, [0, 90, 180, 270, 360], right=False,
                                   labels=["North", "East", "South", "West"]).cat.add_categories("Missing").fillna("Missing")
    result["extreme"] = np.select([result.anomaly.le(-10), result.anomaly.ge(10), result.anomaly.notna()],
                                  ["Cold anomaly ≤ −10°F", "Warm anomaly ≥ +10°F", "Within 10°F"], default="Missing")
    edges = {"hours_to_peak": [-np.inf, 0, 3, 6, 12, 24, np.inf],
             "actual": [-np.inf, 32, 50, 70, 85, 95, np.inf], "anomaly": [-np.inf, -10, -5, 5, 10, np.inf],
             "volatility": [0, 3, 6, 9, np.inf], "cloud": [0, .25, .65, 1.001],
             "solar": [0, 75, 150, 225, np.inf], "wind_speed": [0, 5, 10, 15, np.inf],
             "transition": [0, 4, 8, 12, np.inf], "spread": [0, 2, 4, 6, np.inf],
             "gnn_share": [0, .26, .5, .74, 1.001]}
    for name, bins in edges.items():
        result[f"{name}_band"] = pd.cut(result[name], bins, right=False).astype(str).replace("nan", "Missing")
    return result
