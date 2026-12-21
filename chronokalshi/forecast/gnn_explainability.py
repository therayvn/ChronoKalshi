"""Reconstruct point-in-time GNN inputs and score counterfactual settlement PMFs."""

from dataclasses import dataclass
import json
from pathlib import Path

from joblib import load
import numpy as np
import pandas as pd
import torch

from . import blending, data, regimes, stitched
from .distributions import constrain, quantile_samples, settlement_bins
from .extended import cached
from .extended_metrics import KEY, block_indices, clock_slot, interval
from .neural import TemporalModel


ARCHIVE_MODELS = ("tcn_knyc", "tcn_network", "stgnn_static", "stgnn_dynamic",
                  "stgnn_stitched", "mos_stgnn_stitched")
AUX = ("season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme")
MOS = ("mos_temperature", "mos_correction", "past_running_nwp_extreme")
EXTRA_NWP = ("relative_humidity_2m", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
             "terrestrial_radiation", "soil_temperature_0cm", "soil_moisture_0_to_1cm",
             "surface_temperature", "skin_temperature", "snow_depth", "wind_u_850hPa",
             "wind_v_850hPa", "relative_humidity_850hPa", "geopotential_height_850hPa")


@dataclass
class Inputs:
    frame: pd.DataFrame
    history: np.ndarray
    state: np.ndarray
    aux: np.ndarray
    nwp: np.ndarray
    mos: np.ndarray
    expanded: np.ndarray
    extra_fields: tuple
    nwp_fields: tuple
    geo: pd.DataFrame
    edges: pd.DataFrame
    events: pd.DataFrame
    fit: np.ndarray
    calibration: np.ndarray


def signature(paths):
    """Fingerprint local inputs and source revisions without rehashing the data lake."""
    from hashlib import sha256

    digest = sha256()
    for path in sorted(set(paths)):
        stat = path.stat()
        digest.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()[:16]


def workspace(lake, run, cache):
    settings = json.loads((run / "manifest.json").read_text())["settings"]
    if not settings.get("settlement_crps"):
        raise ValueError("Select a full-year extended probabilistic benchmark for this target.")
    input_paths = [run / "manifest.json", run / "schedule.parquet", *run.glob("models/*.pt"),
                   *lake.glob("metadata/*.parquet"), *lake.glob("normalized/daily/source=nws_cli/year=*/*.parquet"),
                   *lake.glob("normalized/nwp/source=open_meteo_history/model=*/month=*/rows.parquet")]
    version = (f"obs5_{settings['issue_minutes']}_{settings['context_minutes']}_"
               f"{settings['context_steps']}_{settings['trajectory_minutes']}")
    input_paths.extend((lake / "forecast/cache" / version).glob("*.parquet"))
    sources = [Path(__file__).parent / name for name in
               ("gnn_explainability.py", "neural.py", "data.py", "stitched.py", "regimes.py")]
    directory = cache / signature([*input_paths, *sources])
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(settings["threads"])
    return directory, settings


def prepare(lake, run, directory, settings):
    return cached(directory, "inputs", lambda: _prepare(lake, run, settings), True)


def _prepare(lake, run, settings):
    start, end, target = (settings[k] for k in ("start", "end", "target"))
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, start, end, target)
    stations = geo.station.tolist()
    if stations != settings["station_ids"]:
        raise ValueError("Station ordering differs from the archived checkpoints.")
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = data.add_labels(data.shared_features(frame, geo, edges), data.cli_labels(lake, target))
    frame["split"] = data.split_days(frame, settings, start)
    fit, validation = (frame.split.eq(name).to_numpy() for name in ("train", "validation"))
    held = ~fit & frame.split.ne("excluded").to_numpy()
    embargo = frame.loc[frame.day.ge(settings["blend_start"]), "issue_at"].min()
    calibration = (validation & frame.day.lt(settings["blend_start"]) & frame.label_at.lt(embargo)).to_numpy()
    frame["stage"] = blending.stage(frame)
    frame, weather = stitched.load(lake, frame, stations, settings, attribution_fields=EXTRA_NWP)
    frame["nwp__stitched_point"] = np.nan
    frame, events = regimes.regimes(frame, target)
    mos, _, _ = stitched.station_mos(frame, weather, fit, held, stations)
    history = np.stack(frame.pop("history")).reshape(len(frame), settings["context_steps"], len(stations), -1)
    latest = history[:, -1]
    state = latest[:, :, [0, 3, 4]].copy()
    state[:, :, 0] = (state[:, :, 0] - 60.) / 20.
    state = np.concatenate([np.nan_to_num(state), np.isfinite(latest[:, :, :1])], axis=-1)
    for model, series in weather.observations.items():
        last = (pd.DatetimeIndex(frame.issue_at) - pd.Timedelta(hours=settings["stitched_lag_hours"])).floor("h")
        errors = []
        # Verify against observations already available at the issue, at the same valid hour.
        for station in stations:
            verified = (frame[["issue_at", f"{station}__temp_f"]].drop_duplicates("issue_at")
                        .set_index("issue_at")[f"{station}__temp_f"])
            error = verified.reindex(last).to_numpy() - series[station].reindex(last).to_numpy()
            frame[f"past_error__{model}__{station}"] = error
            if station == "KNYC":
                frame[f"past_error__{model}"] = error
            errors.append(error)
        frame[f"past_error__{model}_network"] = pd.DataFrame(np.abs(np.array(errors)).T).mean(axis=1)
    error_columns = [f"past_error__{m}" for m in ("hrrr", "gfs", "ifs") if m in weather.observations]
    frame["recent_nwp_error"] = frame[error_columns].abs().mean(axis=1)
    names = tuple((model, field) for model in weather.observations
                  for field in (*stitched.NODE_WEATHER, "temp_tendency_3h", "temp_tendency_24h"))
    position = stitched.NODE_WEATHER.index("temperature_850hPa")
    lapse = weather.station_state[:, :, position::len(stitched.NODE_WEATHER) + 2]
    surface = weather.station_state[:, :, ::len(stitched.NODE_WEATHER) + 2]
    lapse = lapse - (surface - 32) * (5 / 9)
    frame["stability_proxy"] = pd.DataFrame(lapse[:, 0]).mean(axis=1)
    nwp_fields = tuple(dict.fromkeys(model for model, _ in names))
    features = [weather.station_state]
    if weather.attribution_state is not None:
        features.append(weather.attribution_state)
    features.extend([lapse, mos])
    extra_names = (*names, *weather.attribution_fields,
                   *((model, "850hPa_minus_2m_temperature") for model in nwp_fields),
                   *(("station_mos", field) for field in MOS))
    schedule = pd.read_parquet(run / "schedule.parquet")
    keys = [*KEY, "actual"]
    pd.testing.assert_frame_equal(frame.loc[frame.split.eq("test"), keys].reset_index(drop=True),
                                  schedule.loc[schedule.split.eq("test"), keys].reset_index(drop=True),
                                  check_dtype=False)
    frame["slot"] = clock_slot(frame)
    frame["period"] = pd.to_datetime(frame.day).dt.to_period("Q").astype(str)
    frame["wind"] = pd.cut((frame.KNYC__wind_from_deg + 45) % 360,
                          [0, 90, 180, 270, 360], labels=["Northerly", "Easterly", "Southerly", "Westerly"],
                          right=False).astype("string").mask(frame.KNYC__wind_kt.lt(3), "Calm")
    return Inputs(frame, history, state.astype("float32"), frame[list(AUX)].to_numpy(dtype="float32"),
                  weather.station_state, mos, np.concatenate(features, axis=-1), extra_names, names,
                  geo, edges, events, fit, calibration)


def normalize(values, center, scale, missing=True):
    scaled = np.nan_to_num(np.clip((values - center) / scale, -12, 12))
    if missing:
        scaled = np.concatenate([scaled, np.isfinite(values)], axis=-1)
    return torch.as_tensor(scaled, dtype=torch.float32)


def trained_model(run, inputs, name, ids):
    saved = torch.load(run / "models" / f"{name}.pt", weights_only=False, map_location="cpu")
    arch = saved["architecture"]
    model = TemporalModel(**arch)
    model.load_state_dict(saved["state"])
    model.eval()
    positions = inputs.geo.station.tolist()
    stations = [positions.index(s) for s in saved["station_ids"]]
    fields = inputs.mos if name == "mos_stgnn_stitched" else inputs.nwp
    if not arch["future_fields"]:
        fields = fields[:, :, :0]
    batch = (normalize(inputs.history[ids][:, :, stations], saved["means"], saved["scales"]),
             normalize(inputs.aux[ids], saved["aux_mean"], saved["aux_scale"], False),
             normalize(fields[ids][:, stations], saved["future_mean"], saved["future_scale"]),
             torch.from_numpy(inputs.state[ids][:, stations]))
    return model, saved, batch


def mass_from_quantiles(quantiles, frame, settings, levels, *, clip=True):
    samples = quantile_samples(quantiles, levels, settings["samples"])
    if clip:
        samples = constrain(samples, frame.observed_extreme, settings["target"], settings["measurement_slack_f"])
    return mass_from_samples(samples, settings)


def mass_from_samples(samples, settings):
    low, high = settings["outcome_min"], settings["outcome_max"]
    bins = settlement_bins(samples, low, high) - low + 1
    mass = np.zeros((len(samples), high - low + 3), dtype=np.float64)
    np.add.at(mass, (np.arange(len(samples))[:, None], bins), 1 / samples.shape[1])
    return mass


def score_mass(mass, frame, settings):
    support = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 2)
    actual = frame.actual.to_numpy()
    cdf = mass.cumsum(axis=1)
    quantile = lambda p: support[(cdf < p).sum(axis=1).clip(0, len(support) - 1)]
    median, lower, upper = (quantile(p) for p in (.5, .05, .95))
    mean = (mass * support).sum(axis=1)
    tail = 5  # Common thresholds centered on each target date's climate normal.
    normal = frame.get("climate_normal", pd.Series(np.nan, index=frame.index)).to_numpy()
    truth_bin = settlement_bins(actual, support[1], support[-2])
    truth = truth_bin[:, None] <= support[:-1]
    observed_mass = mass[np.arange(len(mass)), truth_bin - support[0]]
    below = (mass * (support < truth_bin[:, None])).sum(axis=1)
    return frame[KEY].assign(crps=((cdf[:, :-1] - truth)**2).sum(axis=1),
        mean=mean, median=median, variance=(mass * (support - mean[:, None])**2).sum(axis=1),
        entropy=-(mass * np.log(np.where(mass > 0, mass, 1.))).sum(axis=1),
        upper_tail=np.where(np.isfinite(normal), (mass * (support >= normal[:, None] + tail)).sum(axis=1), np.nan),
        lower_tail=np.where(np.isfinite(normal), (mass * (support <= normal[:, None] - tail)).sum(axis=1), np.nan),
        actual_mass=observed_mass, log_score=-np.log(np.maximum(observed_mass, 1e-12)),
        pit_mid=below + observed_mass / 2, covered_90=(actual >= lower) & (actual <= upper),
        width_90=upper-lower, lower_90=lower, upper_90=upper, absolute_error=abs(median-actual))


def with_normal(rows, inputs):
    daily = inputs.frame.loc[inputs.fit, ["day", "actual"]].drop_duplicates("day")
    month = pd.to_datetime(daily.day).dt.month
    normals = daily.groupby(month).actual.mean()
    return rows.assign(climate_normal=pd.to_datetime(rows.day).dt.month.map(normals))


def archive_mass(run, name, keys, settings):
    paths = [run / "archive" / name / month / "forecasts.parquet" for month in keys.day.str[:7].unique()]
    tables = [pd.read_parquet(p, columns=[*KEY, "available", "pmf_outcomes", "pmf_probabilities"])
              for p in paths if p.exists()]
    mass = np.zeros((len(keys), settings["outcome_max"] - settings["outcome_min"] + 3))
    if tables:
        ordered = keys[KEY].merge(pd.concat(tables, ignore_index=True), on=KEY, how="left", validate="one_to_one")
        for idx, row in enumerate(ordered.itertuples(index=False)):
            if pd.notna(row.available) and row.available:
                mass[idx, row.pmf_outcomes - settings["outcome_min"] + 1] = row.pmf_probabilities
    return mass


def summarize_delta(table, settings, groups, *, metric="delta", calendar=None):
    """Average the paired differences within each day before resampling calendar blocks."""
    if table.empty:
        return pd.DataFrame(columns=[*groups, "delta", "low", "high", "dates", "issues"])
    calendar = pd.Index(sorted(table.day.unique() if calendar is None else calendar))
    draws = block_indices(calendar, settings)
    output = []
    for key, subset in table.groupby(groups, sort=False, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        values = subset.dropna(subset=[metric]).groupby("day")[metric].mean()
        low, high = interval(values, calendar, draws)
        output.append(dict(zip(groups, key), delta=values.mean(), low=low, high=high,
                           dates=len(values), issues=subset[metric].count()))
    return pd.DataFrame(output)

