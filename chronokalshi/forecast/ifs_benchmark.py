"""Existing model families and training-only IFS HRES reference distributions."""

import json
import logging
from time import perf_counter

from joblib import dump, load
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch

from ..temperature import floor_argument
from ..store import atomic
from . import data
from .distributions import empirical_pool
from .full_gnn import settlement_mass, training_ids
from .ifs_run import CHRONOS3_BLEND, CHRONOS3_MODELS, save_mass, save_prediction
from .models import Prediction, statistical, tree_models
from .neural import neural_models

LOG = logging.getLogger(__name__)
ORIGINAL = "stgnn_ifs"
MOS = "mos_stgnn_ifs"
OBS_NEURAL = ("tcn_knyc", "tcn_network", "stgnn_static", "stgnn_dynamic", "tcn_asos_pretrained")
OBS_TREES = ("lightgbm_network_extended", "xgboost_network_extended")
POINT_PRODUCTS = ("raw_ifs_daily", "raw_ifs_archived_hours")


def done(output, name):
    return (output / "costs" / f"{name}.joblib").exists()


def baseline_groups(frame):
    season = pd.to_datetime(frame.day).dt.month.mod(12).floordiv(3)
    lead = frame.minutes_left.floordiv(180)
    age = (frame.run_age_hours // 4).fillna(-1).astype(int)
    return pd.DataFrame({"stage": frame.stage, "lead": lead, "age": age, "season": season,
                         "coverage": frame.raw_day_leads // 6}, index=frame.index)


def ifs_references(output, frame, train, held, settings):
    groups = baseline_groups(frame)
    levels = [tuple(groups.columns), ("lead", "age", "coverage"), ("stage", "lead"), ("stage",)]
    for field in POINT_PRODUCTS:
        stem = field.removeprefix("raw_ifs_")
        model_names = (field, f"bias_corrected_ifs_{stem}", f"calibrated_ifs_{stem}")
        if all(done(output, name) for name in model_names):
            continue
        started = perf_counter()
        base = frame[field].to_numpy()
        eligible = train & np.isfinite(base)
        ids = np.flatnonzero(held & np.isfinite(base))
        residuals = groups.loc[eligible].assign(error=frame.actual[eligible] - base[eligible],
                                                day=frame.day[eligible])
        density = {}
        if not residuals.empty:
            pooled = (residuals.error.mean(), empirical_pool(residuals.error, settings["samples"]))
            for keys in levels:
                density[keys] = {key if isinstance(key, tuple) else (key,):
                                 (chunk.error.mean(), empirical_pool(chunk.error, settings["samples"]))
                                 for key, chunk in residuals.groupby(list(keys), observed=True)
                                 if chunk.day.nunique() >= 20}
            atomic(output / "models" / f"ifs_reference_{stem}.joblib",
                   lambda path: dump({"density": density, "pooled": pooled, "field": field}, path))
        duration = perf_counter() - started
        started = perf_counter()
        samples = [{i: np.array([base[i]]) for i in ids}, {}, {}]
        if density:
            for i in ids:
                mean, errors = next((density[k][key] for k in levels
                                     if (key := tuple(groups.loc[i, list(k)])) in density[k]), pooled)
                samples[1][i] = np.array([base[i] + mean])
                samples[2][i] = base[i] + errors
        details = dict(train_days=residuals.day.nunique(), train_seconds=duration,
                       single_ms=1000 * (perf_counter() - started) / max(len(ids), 1))
        for name, values in zip(model_names, samples, strict=True):
            reason = {} if values else {"reason": "No usable training or held-out daily trajectories"}
            save_prediction(output, frame, Prediction(name, "ifs_baseline", "empirical", values, held),
                            settings, source="ifs_hres_single_runs", **details, **reason)


def apply_mos(frame, temperatures, models):
    season = frame[["season_sin", "season_cos"]].to_numpy()
    out = np.full(temperatures.shape, np.nan, dtype="float32")
    for j, model in enumerate(models):
        active = np.isfinite(temperatures[:, j])
        if model is not None and active.any():
            x = np.column_stack([temperatures[active, j], season[active]])
            out[active, j] = temperatures[active, j] + model.predict(x)
    return out


def station_mos(output, frame, train, temperatures, station_ids):
    observed = frame[[f"{station}__temp_f" for station in station_ids]].to_numpy()
    # The response time is the station feature cutoff. Compare to the IFS from the
    # same issuance at that valid hour only when that model lead exists.
    season = frame[["season_sin", "season_cos"]].to_numpy()
    quarters = pd.to_datetime(frame.day).dt.to_period("Q")
    corrected = np.full(temperatures.shape, np.nan, dtype="float32")
    folds = [(train & quarters.lt(q), train & quarters.eq(q)) for q in quarters[train].unique()]
    folds.append((train, ~train))
    for fit, use in folds:
        unique = fit & ~frame.issue_at.duplicated().to_numpy()
        models = []
        for j in range(len(station_ids)):
            valid = unique & np.isfinite(temperatures[:, j]) & np.isfinite(observed[:, j])
            x = np.column_stack([temperatures[valid, j], season[valid]])
            models.append(Ridge(alpha=100).fit(x, observed[valid, j] - temperatures[valid, j])
                          if valid.sum() >= 100 else None)
        corrected[use] = apply_mos(frame.loc[use], temperatures[use], models)
    atomic(output / "models" / "ifs_station_mos.joblib", lambda path: dump(models, path))
    return corrected


def neural_inputs(output, frame, nodes, provider, train):
    temperature = provider.schema.fields.index("temperature_2m")
    current = nodes[:, :, temperature] * 1.8 + 32.
    valid = pd.DatetimeIndex(frame.observation_cutoff_utc).floor("h").as_unit("ns").asi8
    selected = provider.select(frame.issue_at)
    matched = np.concatenate([provider.values(selected[i:i + 256], valid[i:i + 256, None])[:, 0, :, temperature]
                              for i in range(0, len(frame), 256)]) * 1.8 + 32.
    correction = station_mos(output, frame, train, matched, provider.schema.stations) - matched
    past = np.broadcast_to(frame.nwp__ifs_past_max.to_numpy()[:, None], current.shape)
    mos = np.stack([current + correction, correction, past], axis=-1).astype("float32")
    forecasts = np.broadcast_to(frame.raw_ifs_archived_hours.to_numpy()[:, None], current.shape)
    summary = np.concatenate([nodes, forecasts[..., None]], axis=-1)
    return mos, summary


def gnn_models(lake, output, frame, nodes, provider, geo, edges, train, calibration, held, settings, config):
    from .ifs_ablation import graph_inputs, refit

    legacy = lake / "forecast/extended_probabilistic_max/models/stgnn_dynamic.pt"
    mos, summary = neural_inputs(output, frame, nodes, provider, train)
    choices = [(ORIGINAL, len(geo), "dynamic", nodes, False), (MOS, len(geo), "dynamic", mos, False),
               ("stgnn_nwp", len(geo), "dynamic", summary, False),
               ("stgnn_nwp_pretrained", len(geo), "dynamic", summary, False),
               ("stgnn_residual", len(geo), "dynamic", summary, True),
               ("mos_stgnn", len(geo), "dynamic", np.concatenate([summary, mos], axis=-1), False)]
    subtrain = train.copy()
    subtrain[:] = False
    subtrain[training_ids(frame, np.flatnonzero(train), config["training_stride"])] = True
    fit_node_models(output, frame, geo, edges, choices, subtrain, calibration, held, settings, legacy)
    inputs = graph_inputs(frame, nodes, mos, geo, edges, settings, train, calibration)
    refit(output, inputs, held, settings, done)


def fit_node_models(output, frame, geo, edges, choices, train, calibration, held, settings, legacy):
    pending = {name for name, *_ in choices if not done(output, name)}
    if "stgnn_nwp_pretrained" in pending and (legacy is None or not legacy.is_file()):
        save_mass(output, "stgnn_nwp_pretrained", frame, [], [],
                  {"family": "gnn", "reason": "Observation-only encoder checkpoint unavailable"})
        pending.remove("stgnn_nwp_pretrained")
    if not pending:
        return
    models, *_ = neural_models(frame, {"stitched": {"deterministic": {}}}, geo, edges, train, calibration, held,
                              settings, output / "models", only=pending, ifs_inputs=choices, pretrain=legacy)
    for model in models:
        save_prediction(output, frame, model, settings, source="ifs_hres_single_runs")


def reuse_observation_models(lake, output, frame, train, calibration, held, settings):
    from types import SimpleNamespace

    from .inference import predict_neural_batch
    from .models import residual_samples

    archive = lake / "forecast/extended_probabilistic_max"
    old_settings = json.loads((archive / "manifest.json").read_text())["settings"]
    if old_settings["validation_start"] > settings["validation_start"]:
        raise ValueError("The archived observation checkpoints overlap this benchmark's holdout")
    ids = np.flatnonzero(held)
    for name in OBS_NEURAL:
        if done(output, name):
            continue
        path = archive / "models" / f"{name}.pt"
        saved = torch.load(path, weights_only=False, map_location="cpu")
        started = perf_counter()
        q = predict_neural_batch(saved, frame.iloc[ids], settings)
        _, mass = settlement_mass(q, floor_argument(frame.iloc[ids], settings["target"], settings["measurement_slack_f"]), settings)
        batch_seconds = perf_counter() - started
        started = perf_counter()
        predict_neural_batch(saved, frame.iloc[ids[:1]], settings)
        save_mass(output, name, frame, ids, mass,
                  {"family": "observation", "artifact": str(path), "train_seconds": 0.,
                   "batch_seconds": batch_seconds, "single_ms": (perf_counter() - started) * 1000,
                   "source": "reused_checkpoint"})
    legacy_trees = [(archive / "models" / f"{name}.joblib") for name in OBS_TREES]
    primary = lake / "forecast/primary_max/models"
    for pattern in ("*_knyc_matched.joblib", "*_hourly_only_matched.joblib", "*_omit_*_matched.joblib"):
        legacy_trees.extend(path for path in sorted(primary.glob(pattern)) if "_nwp_" not in path.stem)
    for path in legacy_trees:
        name = path.stem
        if done(output, name):
            continue
        saved = load(path)
        x = frame[saved["features"]].astype("float32")
        started = perf_counter()
        point = np.full(len(frame), np.nan)
        point[ids] = saved["point"].predict(x.iloc[ids])
        draws = residual_samples(frame, calibration, point, point, settings)
        batch_seconds = perf_counter() - started
        started = perf_counter()
        saved["point"].predict(x.iloc[ids[:1]])
        save_prediction(output, frame, Prediction(name, "observation", "empirical", draws, held), settings,
                        artifact=str(path), train_seconds=0., batch_seconds=batch_seconds,
                        single_ms=(perf_counter() - started) * 1000,
                        source="reused_checkpoint")
    name = "full_gnn_observation_only"
    if not done(output, name):
        from . import full_gnn
        from .full_gnn_nwp import Schema

        path = lake / "forecast/full_gnn_max/models/full_gnn_observation_only.pt"
        saved = torch.load(path, weights_only=False, map_location="cpu")
        provider = SimpleNamespace(schema=Schema(**saved["schema"]), source=None, bias=None)
        inputs = full_gnn.Inputs(frame, provider, settings)
        started = perf_counter()
        model, features, saved = full_gnn.load(path, inputs)
        _, _, mass, _ = full_gnn.predict(model, features, saved, ids)
        batch_seconds = perf_counter() - started
        started = perf_counter()
        for _ in range(15):
            full_gnn.predict(model, features, saved, ids[:1])
        save_mass(output, name, frame, ids, mass,
                  {"family": "observation", "artifact": str(path), "train_seconds": 0.,
                   "batch_seconds": batch_seconds, "single_ms": (perf_counter() - started) / .015,
                   "source": "reused_checkpoint"})
    prior = data.cli_labels(lake, "max")
    prior = prior.loc[prior.label_at.lt(frame.loc[calibration, "issue_at"].min())]
    for model in statistical(frame, train, calibration, held, settings | {"statistical_raw_models": []}, prior):
        if not done(output, model.name):
            save_prediction(output, frame, model, settings, source="causal_observation_replay")


def foundation_models(lake, output, frame, calibration, held, settings):
    from .chronos3 import boost_residual, run
    from .models import residual_samples

    checkpoint = lake / "forecast/chronos3_tiny"
    names = CHRONOS3_MODELS
    # Chronos 3 weights stay frozen. Covariates and residual calibration are rebuilt.
    if not checkpoint.is_dir():
        for name in names:
            save_mass(output, name, frame, [], [], {"family": "chronos", "reason": "Chronos 3 checkpoint unavailable"})
        return
    pending = {name for name in names if not done(output, name)}
    residual_name = CHRONOS3_BLEND
    if not pending and done(output, residual_name):
        return
    stations = settings["station_ids"]
    cycle = frame.drop_duplicates("issue_at").set_index("issue_at")[[f"nwp__ifs_{s}_temp" for s in stations]]
    cached = output / "chronos_cache"
    cached.mkdir(exist_ok=True)
    only = pending | ({"chronos3_network"} if not done(output, residual_name) else set())
    predictions = run(frame, None, held, calibration, [], settings, checkpoint, cache_directory=cached,
                      ifs_temperatures=cycle, only=only)
    for model in predictions:
        if not model.name.endswith("_point") and not done(output, model.name):
            save_prediction(output, frame, model, settings, source="single_run_replay")
    if not done(output, residual_name):
        lightgbm = load(output / "models/lightgbm_full_ifs.joblib")
        ids = np.flatnonzero(held)
        point = lightgbm["point"].predict(frame.iloc[ids][lightgbm["features"]].astype("float32"))
        whole = np.full(len(frame), np.nan)
        whole[ids] = point
        draws = residual_samples(frame, calibration, whole, whole, settings)
        booster = Prediction("lightgbm_full_ifs", "lightgbm", "empirical", draws, held, point=dict(zip(ids, point)))
        network = next(model for model in predictions if model.name == "chronos3_network")
        combined = boost_residual(frame, booster, network, calibration, held, settings)
        for model in combined:
            save_prediction(output, frame, model, settings, source="single_run_replay")
        if not combined:
            save_mass(output, residual_name, frame, [], [], {"family": "chronos", "reason": "Insufficient paired validation"})


def finish(lake, output, frame, nodes, provider, geo, edges, train, calibration, blend, held, settings, phase):
    from .ifs_report import report

    if phase in ("older", "all"):
        ifs_references(output, frame, train, held, settings)
        designs = ["full", "nwp", "nwp_knyc", "nwp_network", "residual"]
        pending = []
        for design in designs:
            variants = [f"{model}_{design}_ifs" for model in ("lightgbm", "xgboost")]
            if design != "full":
                variants.extend([f"{name}_residual_calibrated" for name in variants])
            if any(not done(output, name) for name in variants):
                pending.append(design)
        if pending:
            for design in pending:
                config = settings | {"tree_quantile_training": design != "full"}
                models, _ = tree_models(frame, train, calibration, held, config, output / "models", run="ifs",
                                        designs=[design], attribution=False)
                for model in models:
                    if not model.name.endswith("_point"):
                        save_prediction(output, frame, model, settings, source=provider.source)
        _, summary = neural_inputs(output, frame, nodes, provider, train)
        fit_node_models(output, frame, geo, edges, [("tcn_nwp", len(geo), None, summary, False)],
                        train, calibration, held, settings, None)
        reuse_observation_models(lake, output, frame, train, calibration, held, settings)
        from .ifs_ablation import replay_archived

        replay_archived(lake, output, frame, held, geo, settings, done)
        foundation_models(lake, output, frame, calibration, held, settings)
    report(lake, output, frame, blend, held, settings)
