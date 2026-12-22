"""Frozen linear opinion pools selected on a chronological validation holdback."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .distributions import settlement_bins
from .models import Prediction


def stage(frame):
    clock = frame.clock_et
    return np.select([frame.local_day_offset.lt(0), frame.minutes_left.le(180), clock.lt("06:00"),
                      clock.lt("10:00"), clock.lt("14:00")],
                     ["Previous day", "Near settlement", "Overnight", "Early morning", "Midday"],
                     default="Afternoon / evening")


def mass_matrix(prediction, ids, low, high):
    out = np.zeros((len(ids), high - low + 3), dtype=np.float32)
    for pos, index in enumerate(ids):
        if index in prediction.probability_mass:
            out[pos] = prediction.probability_mass[index]
        elif index in prediction.samples:
            samples = prediction.samples[index]
            out[pos] = np.bincount(settlement_bins(samples, low, high) - low + 1,
                                   minlength=out.shape[1]) / len(samples)
    return out


def day_weights(days):
    values = pd.Series(days, copy=False)
    counts = values.value_counts()
    weights = 1 / values.map(counts).to_numpy(dtype=float)
    return weights / weights.sum()


def fit_pool(cdf, truth, days, initial, penalty):
    # CRPS of an integer settlement distribution is the sum of squared CDF errors.
    w = day_weights(days)
    error = ((cdf - truth[:, None, :]) * np.sqrt(w[:, None, None])).transpose(1, 0, 2)
    error = error.reshape(len(initial), -1).astype("float64")
    gram = error @ error.T
    return fit_pool_gram(gram, initial, penalty)


def fit_pool_gram(gram, initial, penalty):
    def objective(weights):
        delta = weights - initial
        return float(weights @ gram @ weights + penalty * (delta @ delta))

    result = minimize(objective, initial, jac=lambda w: 2 * (gram @ w + penalty * (w - initial)),
                      bounds=[(0., 1.)] * len(initial), method="SLSQP",
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                    "jac": lambda w: np.ones_like(w)}],
                      options={"ftol": 1e-10, "maxiter": 300})
    if not result.success:
        raise RuntimeError(f"CRPS pool optimization failed: {result.message}")
    weights = result.x.clip(0, 1)
    return weights / weights.sum()


def frozen_pool(manifest, pmfs, *, forecast_stage, available_regime, variant=None):
    """Apply a saved simplex at any cutoff to the probabilities supplied by live constituents."""
    variant = variant or manifest["selected"].removeprefix("ensemble_")
    order = list(manifest["constituents"].values())
    table = manifest["parameters"]
    active = np.array([name in pmfs for name in order])
    if not active.any():
        raise ValueError("At least one constituent forecast is required")
    mass = np.stack([pmfs[name] for name, keep in zip(order, active) if keep]).astype(float)
    if not np.isfinite(mass).all() or (mass < 0).any() or not np.allclose(mass.sum(axis=1), 1.):
        raise ValueError("Constituent PMFs must be finite, nonnegative, and normalized")
    static = np.asarray(table["static"]["all"])
    issuance = np.asarray(table["issuance"].get(forecast_stage, static))
    regime = np.asarray(table["regime"].get(available_regime, static))
    disagreement = float((mass.cumsum(axis=1)[:, :-1] < .5).sum(axis=1).std())
    spread = "high" if disagreement > manifest["disagreement_threshold_f"] else "low"
    dynamic = table["dynamic"].get(str((forecast_stage, available_regime, spread)), (issuance + regime) / 2)
    configured = {"equal": table["equal"]["all"], "static": static, "issuance": issuance,
                  "regime": regime, "dynamic": dynamic}
    weights = np.where(active, configured[variant], 0.).astype(float)
    if weights.sum() <= 0:
        weights = active.astype(float)
    weights /= weights.sum()
    return weights[active] @ mass, dict(zip(order, weights))


def fit(frame, models, calibration, blend_fit, selection, predict, settings):
    start = perf_counter()
    low, high = settings["outcome_min"], settings["outcome_max"]
    candidate_groups = {
        "XGBoost": ["xgboost_full_extended", "xgboost_full_extended_residual_calibrated",
                    "xgboost_network_extended", "xgboost_network_extended_residual_calibrated"],
        "LightGBM": ["lightgbm_full_extended", "lightgbm_full_extended_residual_calibrated",
                     "lightgbm_network_extended", "lightgbm_network_extended_residual_calibrated"],
        "TCN": ["tcn_knyc", "tcn_network", "tcn_asos_pretrained"],
        "Static STGNN": ["stgnn_static"],
        "Dynamic STGNN": ["stgnn_dynamic"],
        "NWP STGNN": ["stgnn_stitched"],
        "Station MOS STGNN": ["mos_stgnn_stitched"],
        "Chronos 3": [m.name for m in models if m.family == "chronos" and m.kind != "point"],
        "Climatology": ["seasonal_climatology", "time_conditioned_climatology", "running_extreme_climatology", "persistence"],
    }
    named = {m.name: m for m in models}
    indices = np.flatnonzero(predict)
    cal = calibration[indices]
    learned = blend_fit[indices]
    choose = selection[indices]
    days = frame.day.to_numpy()[indices]
    actual = frame.actual.to_numpy()[indices]
    thresholds = np.arange(low - 1, high + 1)
    truth = actual[:, None] <= thresholds
    daily_score = lambda series, use: float(np.dot(series[use], day_weights(days[use])))
    picked, comparisons = {}, []
    for group, names in candidate_groups.items():
        scores = {}
        for name in names:
            if name not in named:
                continue
            mass = mass_matrix(named[name], indices[cal], low, high)
            available = mass.sum(axis=1) > .99
            coverage = available.mean()
            score = np.nan
            if coverage >= .98:
                error = ((mass[available].cumsum(axis=1)[:, :-1] - truth[cal][available]) ** 2).sum(axis=1)
                score = float(np.dot(error, day_weights(days[cal][available])))
                scores[name] = score
            comparisons.append(dict(model=name, group=group, selection_coverage=coverage, selection_crps=score))
        if scores:
            picked[group] = min(scores, key=scores.get)
    constituents = list(picked.values())
    if not constituents:
        raise ValueError("No constituents have sufficient calibration coverage")
    mass = np.stack([mass_matrix(named[n], indices, low, high) for n in constituents], axis=1)
    active = mass.sum(axis=2) > .99
    cdf = mass.cumsum(axis=2)[:, :, :-1]
    complete = active.all(axis=1)
    usable = learned & complete
    if len(np.unique(days[usable])) < settings["blend_min_days"]:
        raise ValueError("Insufficient common blend fitting dates")
    uniform = np.full(len(constituents), 1. / len(constituents))
    static = fit_pool(cdf[usable], truth[usable], days[usable], uniform, 1e-6)
    stages = frame.stage.to_numpy()[indices]
    regimes = frame.available_regime.to_numpy()[indices]
    medians = (cdf < .5).sum(axis=2).astype(float)
    medians[~active] = np.nan
    disagreement = np.nanstd(medians, axis=1)
    threshold = float(np.nanmedian(disagreement[usable]))
    spread = np.where(np.isfinite(disagreement), np.where(disagreement > threshold, "high", "low"), "missing")
    keys = {"issuance": stages.tolist(), "regime": regimes.tolist(),
            "dynamic": list(zip(stages.tolist(), regimes.tolist(), spread.tolist()))}
    parameters = {"equal": {"all": uniform}, "static": {"all": static}}
    rows = {"equal": np.tile(uniform, (len(indices), 1)), "static": np.tile(static, (len(indices), 1))}
    counts = []
    for variant, key in keys.items():
        codes, groups = pd.factorize(pd.Index(key, tupleize_cols=False))
        rows[variant] = np.tile(static, (len(indices), 1))
        parameters[variant] = {}
        for code, group in enumerate(groups):
            mask = codes == code
            learn = usable & mask
            n_days = len(np.unique(days[learn]))
            anchor = (parameters["issuance"].get(group[0], static) +
                      parameters["regime"].get(group[1], static)) / 2 if variant == "dynamic" else static
            weight = anchor
            if n_days >= settings["blend_min_days"]:
                penalty = settings["blend_penalty"] * max(1, 90 / n_days)
                weight = fit_pool(cdf[learn], truth[learn], days[learn], anchor, penalty)
            parameters[variant][group] = weight
            rows[variant][mask] = weight
            counts.append(dict(variant=variant, group=str(group), fit_days=n_days,
                               learned=n_days >= settings["blend_min_days"]))
    variants, validation_stats, all_weights = [], [], []
    low_position = low - 1
    percentiles = (np.arange(settings["samples"]) + .5) / settings["samples"]
    for complexity, (name, raw_weights) in enumerate(rows.items()):
        start_variant = perf_counter()
        weights = raw_weights * active
        total = weights.sum(axis=1, keepdims=True)
        fallback = (total[:, 0] <= 0) & active.any(axis=1)
        weights[fallback] = active[fallback]
        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        mixed = np.einsum("nm,nmb->nb", weights, mass)
        available = weights.sum(axis=1) > 0
        mixed[available] /= mixed[available].sum(axis=1, keepdims=True)
        combined_cdf = mixed.cumsum(axis=1)
        common = choose & complete
        losses = ((combined_cdf[:, :-1] - truth) ** 2).sum(axis=1)
        quantiles = lambda p: (combined_cdf < p).sum(axis=1) + low_position
        low90, high90 = quantiles(.05), quantiles(.95)
        covered = (actual >= low90) & (actual <= high90)
        validation_stats.append(dict(variant=name, complexity=complexity, crps=daily_score(losses, common),
                                     coverage_90=daily_score(covered, common), dates=len(np.unique(days[common]))))
        draws = {i: np.searchsorted(combined_cdf[j], percentiles) + low_position
                 for j, i in enumerate(indices) if available[j]}
        variants.append(Prediction(f"ensemble_{name}", "ensemble", "exact_linear_pool", draws, predict,
                                   probability_mass={i: mixed[j] for j, i in enumerate(indices) if available[j]},
                                   details=dict(batch_seconds=perf_counter() - start_variant, inference_rows=len(indices))))
        archive = frame.loc[indices, ["day", "issue_at", "stage", "checkpoint", "available_regime", "split"]].copy()
        archive[constituents] = weights
        all_weights.append(archive.assign(variant=name, model_disagreement_f=disagreement))
    summary = pd.DataFrame(validation_stats)
    summary["selection_loss"] = summary.crps + .15 * (summary.coverage_90 - .9).abs()
    preferred = summary.loc[summary.selection_loss.le(summary.selection_loss.min() + settings["blend_min_improvement_f"])]
    final = preferred.sort_values("complexity").variant.iat[0]
    selection_scores = {}
    for j, name in enumerate(constituents):
        scores = ((cdf[:, j] - truth) ** 2).sum(axis=1)
        selection_scores[name] = daily_score(scores, choose & complete)
    manifest = dict(selected=f"ensemble_{final}", best_individual=min(selection_scores, key=selection_scores.get),
                    constituents=picked, validation_individual_crps=selection_scores, blend_seconds=perf_counter() - start,
                    disagreement_threshold_f=threshold, minimum_days=settings["blend_min_days"],
                    regularization=settings["blend_penalty"], parameters={
                        name: {str(k): v.tolist() for k, v in table.items()} for name, table in parameters.items()})
    return variants, pd.concat(all_weights, ignore_index=True), summary, pd.DataFrame(counts), pd.DataFrame(comparisons), manifest
