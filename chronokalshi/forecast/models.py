"""Statistical baselines, matched boosting experiments, and distribution pooling."""

from dataclasses import dataclass, field
import logging
from time import perf_counter

import numpy as np
import pandas as pd

from ..temperature import floor_argument
from .distributions import constrain, empirical_pool, quantile_samples
from .nwp import MODELS, future_grid

LOG = logging.getLogger(__name__)


@dataclass
class Prediction:
    name: str
    family: str
    kind: str
    samples: dict
    eligible: np.ndarray
    point: dict = field(default_factory=dict)
    trajectories: dict = field(default_factory=dict)
    product: str | None = None
    details: dict = field(default_factory=dict)
    diagnostic: bool = False
    probability_mass: dict = field(default_factory=dict)
    native_quantiles: dict = field(default_factory=dict)


def limited(values, observed, target, slack):
    return constrain(np.asarray(values, dtype=float).reshape(1, -1),
                     np.asarray([observed]), target, slack)[0]


def raw_predictions(frame, products, settings, predict):
    observed = floor_argument(frame, settings["target"])
    target = settings["target"]
    valid = future_grid(frame, settings["trajectory_minutes"])
    issue = frame.issue_at.array.as_unit("ns").asi8
    endpoint = frame.minutes_left.eq(0).to_numpy()
    output = []
    for model in (*MODELS, "stitched"):
        product = products[model]
        complete = product["table"].complete.to_numpy()
        raw, updated, partial = {}, {}, {}
        for i, (_, trajectories) in product["trajectories"].items():
            if not predict[i]:
                continue
            selected = trajectories[:, valid[i] >= issue[i]]
            op = np.nanmax if target == "max" else np.nanmin
            values = op(selected, axis=1)
            if complete[i]:
                raw[i] = values
                updated[i] = limited(values, observed[i], target, 0.)
            else:
                partial[i] = values
        for i in np.flatnonzero(predict & endpoint & np.isfinite(observed)):
            updated[i] = np.array([observed[i]])
        kind = "native_ensemble" if model == "gefs" else "point"
        output.extend([
            Prediction(f"raw_{model}", "raw_nwp", kind, raw, predict,
                       trajectories=product["trajectories"], product=model),
            Prediction(f"raw_{model}_observed", "raw_nwp", kind, updated, predict, product=model,
                       diagnostic=not bool(raw)),
            Prediction(f"raw_{model}_partial", "raw_nwp", "partial_trajectory", partial, predict,
                       product=model, diagnostic=True),
        ])
    return output


def calibration_groups(frame):
    return frame.stage.to_numpy()


def fit_residual_samples(frame, validation, train_predictions, settings):
    indices = np.flatnonzero(validation & np.isfinite(train_predictions) & frame.actual.notna().to_numpy())
    if not len(indices):
        return None
    calibration = frame.loc[indices, ["stage", "day", "actual", "minutes_left"]].copy()
    calibration["error"] = calibration.actual - train_predictions[indices]
    calibration["lead_bin"] = calibration.minutes_left // 180
    pooled = empirical_pool(calibration.error, settings["samples"])
    stage = {key: empirical_pool(group.error, settings["samples"])
             for key, group in calibration.groupby("stage") if group.day.nunique() >= 3}
    lead = {(key, horizon): empirical_pool(group.error, settings["samples"])
            for (key, horizon), group in calibration.groupby(["stage", "lead_bin"]) if group.day.nunique() >= 4}
    regime = frame.available_regime.to_numpy() if "available_regime" in frame else np.full(len(frame), "")
    calibration["available_regime"] = regime[indices]
    conditioned = {}
    if "blend_start" in settings:
        for key, group in calibration.groupby(["stage", "available_regime"]):
            days = group.day.nunique()
            if days >= 20:
                shrink = days / (days + 20)
                conditioned[key] = shrink * (empirical_pool(group.error, settings["samples"]) - stage[key[0]])
    return pooled, stage, lead, conditioned


def apply_residual_samples(frame, prediction, settings, fitted):
    if fitted is None:
        return {}
    pooled, stage, lead, conditioned = fitted
    stages = calibration_groups(frame)
    observed = floor_argument(frame, settings["target"], settings["measurement_slack_f"])
    horizons = frame.minutes_left.to_numpy() // 180
    regime = frame.available_regime.to_numpy() if "available_regime" in frame else np.full(len(frame), "")
    return {i: limited(prediction[i] + lead.get((stages[i], horizons[i]), stage.get(stages[i], pooled))
                       + conditioned.get((stages[i], regime[i]), 0.),
                       observed[i], settings["target"], settings["measurement_slack_f"])
            for i in np.flatnonzero(np.isfinite(prediction))}


def residual_samples(frame, validation, train_predictions, prediction, settings):
    return apply_residual_samples(frame, prediction, settings,
                                  fit_residual_samples(frame, validation, train_predictions, settings))


def statistical(frame, train, validation, predict, settings, label_history=None):
    actual = frame.actual.to_numpy()
    observed = frame.observed_extreme.to_numpy()
    floor = floor_argument(frame, settings["target"], settings["measurement_slack_f"])
    temp = frame.KNYC__temp_f.to_numpy()
    count = settings["samples"]
    output = []
    source = frame.loc[train, ["day", "actual"]].drop_duplicates("day") if label_history is None else label_history
    history = pd.to_datetime(source.day).dt.dayofyear.to_numpy()
    daily = source.actual.to_numpy()
    calendar = {}
    for j in range(1, 367):
        delta = abs(history - j)
        local = daily[np.minimum(delta, 366 - delta) <= 30]
        calendar[j] = empirical_pool(local if len(local) >= 8 else daily, count)
    day_number = pd.to_datetime(frame.day).dt.dayofyear.to_numpy()
    checkpoint = frame.checkpoint.to_numpy()
    offset = frame.local_day_offset.to_numpy()
    phase = frame.stage.to_numpy()
    season = (pd.to_datetime(frame.day).dt.month.to_numpy() % 12) // 3
    change = actual - observed
    current_change = actual - temp
    healthy = train & np.isfinite(change)
    remaining = {}
    for k in np.unique(checkpoint):
        for s in np.unique(season):
            local = healthy & (checkpoint == k) & (season == s)
            fallback = healthy & (checkpoint == k)
            sample = change[local] if local.sum() >= 12 else change[fallback]
            if len(sample):
                remaining[k, s] = empirical_pool(sample, count)
    conditioned = {}
    for p in np.unique(phase):
        for s in np.unique(season):
            local = train & np.isfinite(current_change) & (phase == p)
            sample = current_change[local & (season == s)]
            if len(sample) < 20:
                sample = current_change[local]
            if len(sample):
                conditioned[p, s] = empirical_pool(sample, count)
    persist = frame.previous_cli.to_numpy()
    persistence_error = actual - persist
    persistence_draws = {p: empirical_pool(persistence_error[train & (phase == p) & np.isfinite(persist)], count)
                         for p in np.unique(phase) if (train & (phase == p) & np.isfinite(persist)).any()}
    samples = {key: {} for key in ("seasonal_climatology", "time_conditioned_climatology",
                                  "persistence", "running_extreme_climatology")}
    points = {}
    for i in np.flatnonzero(predict):
        samples["seasonal_climatology"][i] = calendar[day_number[i]]
        base = conditioned.get((phase[i], season[i]))
        if base is not None and np.isfinite(temp[i]):
            samples["time_conditioned_climatology"][i] = limited(temp[i] + base, floor[i],
                settings["target"], settings["measurement_slack_f"])
        if np.isfinite(persist[i]) and phase[i] in persistence_draws:
            points[i] = persist[i]
            samples["persistence"][i] = limited(persist[i] + persistence_draws[phase[i]], floor[i],
                settings["target"], settings["measurement_slack_f"])
        residual = remaining.get((checkpoint[i], season[i]))
        if residual is not None and np.isfinite(observed[i]):
            samples["running_extreme_climatology"][i] = limited(observed[i] + residual, floor[i],
                settings["target"], settings["measurement_slack_f"])
        elif offset[i] < 0 or frame.minutes_left.iat[i] > 1440:
            samples["running_extreme_climatology"][i] = calendar[day_number[i]]
    for key, values in samples.items():
        output.append(Prediction(key, "statistical", "empirical", values, predict,
                                 point=points if key == "persistence" else {}))
    for model in settings.get("statistical_raw_models", (*MODELS[:4], "stitched")):
        base = frame[f"nwp__{model}_point"].where(frame[f"nwp__{model}_complete"].eq(1)).to_numpy()
        usable = train & np.isfinite(base)
        if len(np.unique(frame.day.to_numpy()[usable])) < 3:
            output.append(Prediction(f"bias_corrected_{model}", "statistical", "empirical", {}, predict,
                                     product=model, details={"reason": "fewer_than_three_training_days"}))
            continue
        errors = actual - base
        fallback = empirical_pool(errors[usable], count)
        residuals = {p: empirical_pool(errors[usable & (phase == p)], count)
                     for p in np.unique(phase) if np.sum(usable & (phase == p)) >= 10}
        draws = {i: limited(base[i] + residuals.get(phase[i], fallback), floor[i],
                           settings["target"], settings["measurement_slack_f"])
                 for i in np.flatnonzero(predict & np.isfinite(base))}
        output.append(Prediction(f"bias_corrected_{model}", "statistical", "empirical", draws, predict,
                                 product=model))
    return output


def feature_sets(frame, station_ids):
    base = ["season_sin", "season_cos", "climate_position", "solar_elevation"]
    seen = ["observed_extreme", "previous_cli"]
    local = [c for c in frame if c.startswith("KNYC__")]
    network = [c for c in frame if c.split("__")[0] in station_ids and not c.startswith("KNYC__")]
    nwp = [c for c in frame if c.startswith("nwp__") and not c.endswith(("recent_residual", "revision"))]
    extras = [c for c in frame if c.startswith("spatial__") or c.endswith(("recent_residual", "revision"))]
    multistation = base + seen + local + network
    nwp_network = multistation + nwp
    full = nwp_network + extras
    return {
        "knyc": base + seen + local,
        "network": multistation,
        "nwp": base + nwp,
        "nwp_knyc": base + seen + local + nwp,
        "nwp_network": nwp_network,
        "residual": full,
        "full": full,
        "hourly_only": [c for c in multistation if not c.endswith(("_5", "_15", "_age", "_available"))],
    }


def tree_models(frame, train, validation, predict, settings, directory, *, run="matched",
                designs=None, attribution=True):
    import psutil
    import xgboost as xgb
    import lightgbm as lgb
    from joblib import dump

    directory.mkdir(parents=True, exist_ok=True)
    configs = feature_sets(frame, settings["station_ids"])
    if designs is None:
        designs = list(configs) + [f"omit_{station}" for station in settings["station_ids"][1:]]
    levels = np.asarray(settings["quantiles"])
    y = frame.actual.to_numpy()
    observed = floor_argument(frame, settings["target"], settings["measurement_slack_f"])
    base_field = "raw_ifs_archived_hours" if "ifs" in settings else "nwp__stitched_point"
    base = frame[base_field].to_numpy()
    has_nwp = np.isfinite(base)
    output, importance = [], []
    for design in designs:
        omitted = design.removeprefix("omit_") if design.startswith("omit_") else None
        columns = configs["network" if omitted else design]
        if omitted:
            columns = [key for key in columns if not key.startswith(omitted + "__")]
        needs_nwp = design.startswith("nwp") or design in ("residual", "full")
        support = (np.ones(len(frame), dtype=bool) if "blend_start" in settings and design != "residual" else
                   has_nwp if needs_nwp else frame.KNYC__temp_f.notna().to_numpy())
        fit = train & support & np.isfinite(y)
        check = validation & support & np.isfinite(y)
        use = predict & support
        shift = base if design == "residual" else np.zeros(len(frame))
        labels = y - shift
        days = frame.loc[fit, "day"].nunique()
        if days < settings["minimum_training_days"] or not check.any():
            for family in ("xgboost", "lightgbm"):
                output.append(Prediction(f"{family}_{design}_{run}", family, "quantile", {}, predict,
                                         details={"reason": "insufficient_chronological_training_or_validation",
                                                  "train_days": days}))
            continue
        # Identical feature availability and rows for the two libraries.
        x = frame[columns].astype("float32")
        x_fit, x_val, x_pred = x.loc[fit], x.loc[check], x.loc[use]
        for family in ("xgboost", "lightgbm"):
            if omitted and family == "lightgbm":
                continue
            regression = xgb.XGBRegressor if family == "xgboost" else lgb.LGBMRegressor
            extended = "blend_start" in settings
            params = dict(n_estimators=settings.get("tree_estimators", 90), learning_rate=.06 if extended else .07,
                          n_jobs=settings["threads"],
                          random_state=settings["seed"], max_depth=4)
            if family == "xgboost":
                params.update(tree_method="hist", verbosity=0)
            else:
                params.update(verbosity=-1, num_leaves=25 if extended else 15, min_child_samples=32 if extended else 12)
            start = perf_counter()
            memory = psutil.Process().memory_info().rss
            candidates = {depth: regression(**{**params, "max_depth": depth}) for depth in (3, 5)}
            for model in candidates.values():
                model.fit(x_fit, labels[fit])
            losses = {depth: float(np.mean(np.abs(model.predict(x_val) - labels[check])))
                      for depth, model in candidates.items()}
            if extended:
                # Select the deterministic specification using the probabilistic residual extension.
                for depth, model in candidates.items():
                    point = model.predict(x_val)
                    days_here = frame.loc[check, "day"].to_numpy()
                    middle = np.unique(days_here)[len(np.unique(days_here)) // 2]
                    early = days_here < middle
                    if early.any() and (~early).any():
                        errors = empirical_pool(labels[check][early] - point[early], settings["samples"])
                        losses[depth] = float(np.mean([_crps(p + errors, y)
                            for p, y in zip(point[~early], labels[check][~early])]))
            depth = min(losses, key=losses.get)
            primary = candidates[depth]
            params["max_depth"] = depth
            quantile_models = []
            if not omitted and settings.get("tree_quantile_training", True):
                if family == "xgboost":
                    quantile = regression(**params, objective="reg:quantileerror", quantile_alpha=levels)
                    quantile.fit(x_fit, labels[fit])
                    quantile_models = [quantile]
                else:
                    for level in levels:
                        quantile = regression(**params, objective="quantile", alpha=level)
                        quantile.fit(x_fit, labels[fit])
                        quantile_models.append(quantile)
            train_seconds = perf_counter() - start
            start = perf_counter()
            point = primary.predict(x_pred) + shift[use]
            point_masked = np.full(len(frame), np.nan)
            point_masked[use] = point
            point_map = dict(zip(np.flatnonzero(use), point))
            if quantile_models:
                quantiles = (quantile_models[0].predict(x_pred) if family == "xgboost"
                             else np.column_stack([q.predict(x_pred) for q in quantile_models]))
            else:
                quantiles = None
            batch_seconds = perf_counter() - start
            single_started = perf_counter()
            for _ in range(5):
                primary.predict(x_pred.iloc[:1])
                for model in quantile_models:
                    model.predict(x_pred.iloc[:1])
            single_ms = (perf_counter() - single_started) * 200
            name = f"{family}_{design}_{run}"
            artifact = directory / f"{name}.joblib"
            saved = dict(point=primary, quantiles=quantile_models, features=columns, levels=levels,
                         residual_base=base_field if design == "residual" else None)
            calibrator = fit_residual_samples(frame, check, point_masked, settings)
            if "ifs" in settings:
                saved["calibration"] = calibrator
            from ..store import atomic

            atomic(artifact, lambda path: dump(saved, path, compress=2))
            details = dict(train_days=days, train_rows=int(fit.sum()), validation_rows=int(check.sum()),
                           depth=depth, validation_selection_loss=losses[depth], train_seconds=train_seconds,
                           batch_seconds=batch_seconds, single_ms=single_ms, inference_rows=int(use.sum()),
                           rss_delta_mb=(psutil.Process().memory_info().rss - memory) / 2**20,
                           artifact=str(artifact), bytes=artifact.stat().st_size)
            if not extended:
                details["validation_mae"] = losses[depth]
            if quantiles is not None:
                started = perf_counter()
                draws = quantile_samples(quantiles + shift[use, None], levels, settings["samples"])
                draws = constrain(draws, observed[use], settings["target"], settings["measurement_slack_f"])
                details["distribution_seconds"] = perf_counter() - started
                output.append(Prediction(name, family, "quantile", dict(zip(np.flatnonzero(use), draws)),
                                         predict, point_map, details=details))
            calibrated = apply_residual_samples(frame, point_masked, settings, calibrator)
            calibrated_name = name + "_residual_calibrated" if quantile_models or omitted else name
            output.append(Prediction(calibrated_name, family, "validation_residual", calibrated,
                                     predict, point_map, details=details))
            if not omitted:
                output.append(Prediction(name + "_point", family, "point",
                                         {i: np.array([p]) for i, p in point_map.items()}, predict, point_map,
                                         details=details))
            if attribution and design in ("network", "full"):
                importance.extend(tree_attributions(frame, x, primary, use & ~validation, name, family))
            LOG.info("Trained %s on %s dates", name, days)
    return output, pd.DataFrame(importance)


def tree_attributions(frame, features, model, test, name, family):
    if not test.any():
        return []
    explain = features.loc[test].iloc[::max(1, int(test.sum()) // 504)]
    if family == "xgboost":
        import xgboost as xgb

        values = model.get_booster().predict(xgb.DMatrix(explain), pred_contribs=True)[:, :-1]
    else:
        values = model.booster_.predict(explain, pred_contrib=True)[:, :-1]
    result = []
    for stage, ids in frame.loc[explain.index].groupby("stage").indices.items():
        result.extend(dict(model=name, stage=stage, feature=c, group=c.split("__")[0],
                           mean_abs_shap=float(v), sample_count=len(ids))
                      for c, v in zip(explain.columns, np.abs(values[ids]).mean(axis=0)))
    return result


def _crps(samples, truth):
    samples = np.sort(samples)
    n = len(samples)
    return np.abs(samples - truth).mean() - samples @ (2 * np.arange(n) - n + 1) / n**2


def ensembles(frame, models, validation, predict, settings):
    preferred = {"seasonal_climatology", "running_extreme_climatology", "xgboost_network_matched",
                 "lightgbm_network_matched", "xgboost_full_matched", "lightgbm_full_matched",
                 "xgboost_network_extended", "lightgbm_network_extended", "xgboost_full_extended", "lightgbm_full_extended",
                 "tcn_network", "stgnn_dynamic", "stgnn_nwp", "chronos_nwp", "mos_stgnn"}
    models = [p for p in models if p.name in preferred and p.samples]
    rows = []
    for model in models:
        for i in np.flatnonzero(validation & frame.actual.notna().to_numpy()):
            if i in model.samples:
                rows.append((model.name, frame.stage.iat[i], frame.available_regime.iat[i], frame.day.iat[i],
                             _crps(model.samples[i], frame.actual.iat[i])))
    scores = pd.DataFrame(rows, columns=["model", "stage", "regime", "day", "crps"])
    if scores.empty:
        return [], scores
    scores = scores.groupby(["model", "stage", "regime", "day"], as_index=False).crps.mean()
    global_loss = scores.groupby("model").crps.mean()
    stage_loss = scores.groupby(["stage", "model"]).crps.mean()
    regime_stats = scores.groupby(["regime", "model"]).agg(loss=("crps", "mean"), dates=("day", "nunique"))
    values = {k: {} for k in ["equal_weight", "validation_weighted", "horizon_weighted", "regime_weighted"]}
    weights = []
    for i in np.flatnonzero(predict):
        available = [model for model in models if i in model.samples and model.name in global_loss]
        if not available:
            continue
        for variant, draws in values.items():
            losses = []
            for model in available:
                average = global_loss[model.name]
                if variant == "horizon_weighted":
                    average = stage_loss.get((frame.stage.iat[i], model.name), average)
                if variant == "regime_weighted":
                    key = (frame.available_regime.iat[i], model.name)
                    if key in regime_stats.index and regime_stats.at[key, "dates"] >= 3:
                        average = regime_stats.at[key, "loss"]
                losses.append(1. if variant == "equal_weight" else max(average, .25))
            weight = 1 / np.asarray(losses)
            weight /= weight.sum()
            samples = np.concatenate([model.samples[i] for model in available])
            sample_weight = np.concatenate([np.repeat(w / len(model.samples[i]), len(model.samples[i]))
                                            for model, w in zip(available, weight)])
            order = np.argsort(samples)
            cdf = sample_weight[order].cumsum()
            draws[i] = np.interp((np.arange(settings["samples"]) + .5) / settings["samples"], cdf, samples[order])
            if validation[i]:
                weights.extend(dict(index=i, variant=variant, model=model.name, weight=w)
                               for model, w in zip(available, weight))
    return [Prediction(f"ensemble_{key}", "ensemble", "linear_pool", draws, predict)
            for key, draws in values.items()], pd.DataFrame(weights)
