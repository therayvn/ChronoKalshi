"""Chronos-2 trajectory forecasts and empirical joint trajectory calibration."""

import json
import logging
from time import perf_counter

import numpy as np
import pandas as pd
from ..temperature import floor_argument

from .data import NODE
from .models import Prediction, limited, residual_samples
from .nwp import extreme, future_grid

LOG = logging.getLogger(__name__)


def _path_library(frame, centers, spread, validation, settings, grid):
    actual = np.stack(frame.verification.to_numpy()).reshape(len(frame), -1, len(settings["station_ids"]))[:, :, 0]
    issue = frame.issue_at.array.as_unit("ns").asi8
    paths = {}
    for i in centers:
        if not validation[i]:
            continue
        usable = (grid[i] > issue[i]) & np.isfinite(actual[i]) & np.isfinite(centers[i])
        if not usable.any():
            continue
        residual = np.where(usable, (actual[i] - centers[i]) / spread[i], np.nan)
        # One path per target day and issuance checkpoint, including its shape and dependence.
        paths.setdefault(frame.checkpoint.iat[i], []).append((frame.day.iat[i], residual))
    return paths, actual


def coherent_samples(frame, centers, spread, validation, predict, settings, grid):
    library, actual = _path_library(frame, centers, spread, validation, settings, grid)
    draws, paths = {}, {}
    issue = frame.issue_at.array.as_unit("ns").asi8
    target = settings["target"]
    slack = settings["measurement_slack_f"]
    bound = floor_argument(frame, target, slack)
    for i, center in centers.items():
        if not predict[i]:
            continue
        remaining = (grid[i] > issue[i]) & np.isfinite(center)
        obs = frame.observed_extreme.iat[i]
        if not remaining.any():
            if frame.minutes_left.iat[i] <= settings["trajectory_minutes"] and np.isfinite(obs):
                draws[i] = np.array([obs])
            continue
        rows = library.get(frame.checkpoint.iat[i], [])
        # A validation date is excluded from its own residual calibration.
        errors = [r for day, r in rows if day != frame.day.iat[i] and np.isfinite(r[remaining]).all()]
        if not errors:
            continue
        paths_i = center[None, :] + np.stack(errors) * spread[i][None, :]
        paths_i[:, ~remaining] = np.nan
        values = extreme(paths_i, target)
        if np.isfinite(obs):
            values = np.maximum(values, obs) if target == "max" else np.minimum(values, obs)
        # Estimate the sampled-extreme to official-CLI offset from other validation dates.
        error = frame.actual.to_numpy() - extreme(actual, target)
        eligible = validation & np.isfinite(error) & (frame.day.to_numpy() != frame.day.iat[i])
        offsets = pd.Series(error[eligible], index=frame.day.to_numpy()[eligible]).groupby(level=0).first().to_numpy()
        if len(offsets):
            values = (values[:, None] + offsets).ravel()
        draws[i] = limited(values, bound[i], target, slack)
        paths[i] = ([f"validation_path_{j}" for j in range(len(paths_i))], paths_i)
    for i in np.flatnonzero(predict & frame.minutes_left.eq(0).to_numpy() & frame.observed_extreme.notna().to_numpy()):
        rows = validation & frame.minutes_left.eq(0).to_numpy() & frame.observed_extreme.notna().to_numpy()
        known = frame.loc[rows & frame.day.ne(frame.day.iat[i]).to_numpy(), "actual"] - frame.loc[
            rows & frame.day.ne(frame.day.iat[i]).to_numpy(), "observed_extreme"]
        offsets = known.dropna().to_numpy()
        if len(offsets):
            obs = frame.observed_extreme.iat[i]
            draws[i] = limited(obs + offsets, bound[i], target, slack)
    return draws, paths


def chronos_models(frame, products, train, validation, predict, settings, directory, checkpoint):
    names = ("chronos_knyc", "chronos_network", "chronos_nwp", "chronos_spatial_residual",
             "chronos_xgboost_residual", "chronos_knyc_12h")
    if not checkpoint or settings["context_minutes"] != settings["trajectory_minutes"]:
        reason = "checkpoint_unavailable" if not checkpoint else "context_and_trajectory_cadence_must_match"
        return [Prediction(name, "chronos", "trajectory", {}, predict, details={"reason": reason}) for name in names]
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(settings["threads"])
    pipeline = Chronos2Pipeline.from_pretrained(str(checkpoint), device_map="cpu", local_files_only=True)
    stations = settings["station_ids"]
    past = np.stack(frame.history.to_numpy()).reshape(len(frame), settings["context_steps"], len(stations), len(NODE))
    stitched = products["stitched"]["deterministic"]
    grid = future_grid(frame, settings["trajectory_minutes"])
    issue = frame.issue_at.array.as_unit("ns").asi8
    step = pd.Timedelta(minutes=settings["trajectory_minutes"]).value
    # Use a longer horizon for day-ahead cutoffs and full coherent path draws after calibration.
    offsets = (grid - issue[:, None] + step - 1) // step
    horizon = int(offsets.max())
    scope = frame.day.between(settings["primary_start"], settings["primary_end"], inclusive="left").to_numpy()
    if settings.get("chronos_extended", False):
        scope = np.ones(len(frame), dtype=bool)
    results, centers_ref = [], {}
    for name in names:
        if name == "chronos_xgboost_residual":
            results.append(_correct_chronos(frame, centers_ref, train, validation, predict, settings, directory))
            continue
        adapted = name == "chronos_spatial_residual"
        uses_nwp = name == "chronos_nwp" or adapted
        is_network = name in ("chronos_network", "chronos_nwp", "chronos_spatial_residual")
        active = (train | predict) & scope & np.isfinite(past[:, -1, 0, 0]) & (offsets > 0).any(axis=1)
        if name != "chronos_network":
            active &= predict
        if uses_nwp:
            active &= np.isin(np.arange(len(frame)), list(stitched))
        ids, inputs = [], []
        for i in np.flatnonzero(active):
            ctx = past[i, :, :, 0]
            if name == "chronos_knyc_12h":
                ctx = ctx[-max(2, 720 // settings["context_minutes"]):]
            target = ctx[:, 0].copy()
            known, past_cov = {}, {}
            if is_network:
                past_cov = {f"{station}_observed": ctx[:, j].copy() for j, station in enumerate(stations) if j}
                past_cov["KNYC_minute_mean"] = past[i, -len(ctx):, 0, NODE.index("temp_mean_15")].copy()
            if uses_nwp:
                # The same cycle supplies every known future value. Before its first available lead
                # the future covariate is explicitly missing.
                cube = stitched[i]
                align = (offsets[i] > 0) & (offsets[i] <= horizon)
                columns = [0, 1, 2] if not adapted else [0]
                for j in columns:
                    vector = np.full(horizon, np.nan, dtype=np.float32)
                    vector[offsets[i, align] - 1] = cube[align, j, 0]
                    key = f"{stations[j]}_nwp"
                    known[key] = vector
                    historical = np.full(len(ctx), np.nan, dtype=np.float32)
                    before = (offsets[i] <= 0) & (offsets[i] > -len(ctx))
                    historical[offsets[i, before] - 1] = cube[before, j, 0]
                    past_cov[key] = historical
            if adapted:
                baseline = known["KNYC_nwp"]
                historical = past_cov["KNYC_nwp"]
                if np.isfinite(historical).sum() < 3 or not np.isfinite(baseline).any():
                    continue
                target -= historical
            elif name == "chronos_nwp" and not any(np.isfinite(v).any() for v in known.values()):
                continue
            context = {"target": target, "past_covariates": past_cov, "future_covariates": known}
            inputs.append(context)
            ids.append(i)
        if not ids:
            results.append(Prediction(name, "chronos", "trajectory", {}, predict,
                details={"reason": "eligible_context_or_future_covariates_unavailable"}))
            continue
        centers, scales = {}, {}
        started = perf_counter()
        for first in range(0, len(inputs), 32):
            batch = inputs[first:first + 32]
            quantiles, _ = pipeline.predict_quantiles(batch, prediction_length=horizon,
                                                     quantile_levels=[.1, .5, .9], batch_size=128)
            for i, item, quantile in zip(ids[first:first + len(batch)], batch, quantiles):
                q = quantile[0].numpy()
                mask = (offsets[i] > 0) & (offsets[i] <= horizon)
                take = offsets[i, mask] - 1
                mid, scale = np.full(grid.shape[1], np.nan), np.ones(grid.shape[1])
                mid[mask] = q[take, 1]
                if adapted:
                    mid[mask] += item["future_covariates"]["KNYC_nwp"][take]
                scale[mask] = np.maximum(.5, (q[take, 2] - q[take, 0]) / 2.56)
                centers[i], scales[i] = mid, scale
        elapsed = perf_counter() - started
        if name == "chronos_network":
            centers_ref = centers
        samples, paths = coherent_samples(frame, centers, scales, validation, predict & scope, settings, grid)
        metadata = directory / f"{name}.json"
        metadata.write_text(json.dumps(dict(checkpoint=str(checkpoint), architecture="Chronos-2",
            context_steps=len(inputs[0]["target"]), zero_shot=True, covariates=list(inputs[0]["past_covariates"]),
            calibration="whole verification-error trajectories from validation issue checkpoints"), indent=2))
        results.append(Prediction(name, "chronos", "trajectory", samples, predict,
                                  trajectories=paths, details=dict(batch_seconds=elapsed, inference_rows=len(ids),
                                  artifact=str(metadata), bytes=sum(x.stat().st_size for x in checkpoint.glob("*") if x.is_file()))))
        LOG.info("Ran %s on %s issuance contexts", name, len(ids))
    return results


def _correct_chronos(frame, centers, train, validation, predict, settings, directory):
    from joblib import dump
    from xgboost import XGBRegressor

    target = settings["target"]
    point = np.full(len(frame), np.nan)
    bound = floor_argument(frame, target)
    for i, center in centers.items():
        value = extreme(center, target)
        if np.isfinite(value):
            point[i] = limited([value], bound[i], target, 0.)[0]
    fit = train & np.isfinite(point)
    use = predict & np.isfinite(point)
    name = "chronos_xgboost_residual"
    if frame.loc[fit, "day"].nunique() < settings["minimum_training_days"] or not use.any():
        return Prediction(name, "chronos", "validation_residual", {}, predict,
                          details={"reason": "insufficient_chronos_training_coverage"})
    fields = ["season_sin", "season_cos", "climate_position", "observed_extreme",
              "KNYC__temp_f", "KNYC__temp_change_60", "nwp__stitched_point"]
    x = frame[fields].assign(chronos_extreme=point)
    start = perf_counter()
    model = XGBRegressor(n_estimators=70, max_depth=3, n_jobs=settings["threads"], tree_method="hist")
    model.fit(x.loc[fit], frame.actual.to_numpy()[fit] - point[fit])
    elapsed = perf_counter() - start
    updated = np.full(len(frame), np.nan)
    updated[use] = point[use] + model.predict(x.loc[use])
    draws = residual_samples(frame, validation, updated, updated, settings)
    artifact = directory / f"{name}.joblib"
    dump(dict(model=model, features=list(x), base="chronos_network"), artifact, compress=2)
    return Prediction(name, "chronos", "validation_residual", draws, predict,
                      details=dict(artifact=str(artifact), train_seconds=elapsed, train_days=frame.loc[fit, "day"].nunique()))
