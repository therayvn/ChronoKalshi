"""Matched boosting controls, quantiles, hurdle models, and distributional regression."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import ndtri
from xgboost import XGBClassifier, XGBRegressor

from .model_registry import ENGINES
from .models import tree_attributions
from .remaining_upside import Forecast, calibrate, offsets, reconstruct, targets

METHODS = ("point", "quantile", "hurdle", "zero_inflated", "distributional")
TREE_QUANTILES = (.025, .10, .25, .50, .75, .90, .975)


def estimator(engine, settings, *, objective=None, level=None, classifier=False):
    common = dict(n_estimators=settings["tree_estimators"], learning_rate=.06, max_depth=4,
                  n_jobs=settings["threads"], random_state=settings["seed"])
    if level is not None:
        # Both engines reuse the same histogram and feature sampling budget for
        # each level. This keeps multi-quantile fits tractable on the hourly grid.
        common.update(n_estimators=min(settings["tree_estimators"], 96), learning_rate=.08,
                      max_bin=32, colsample_bytree=.5)
    if engine == "xgboost":
        model = XGBClassifier if classifier else XGBRegressor
        quantile = {"quantile_alpha": level} if level is not None else {}
        return model(tree_method="hist", verbosity=0, objective=objective or (
            "binary:logistic" if classifier else "reg:squarederror"), **common, **quantile)
    model = LGBMClassifier if classifier else LGBMRegressor
    quantile = {"alpha": level} if level is not None else {}
    return model(verbosity=-1, num_leaves=16, objective=objective, **common, **quantile)


def quantile_models(engine, x, y, settings):
    levels = list(TREE_QUANTILES)
    if engine == "xgboost":
        model = estimator(engine, settings, objective="reg:quantileerror", level=levels)
        return [model.fit(x, y)]
    return [estimator(engine, settings, objective="quantile", level=level).fit(x, y) for level in levels]


def quantiles(models, x):
    return np.column_stack([model.predict(x) for model in models])


def fit(engine, objective, method, x, rows, sources, settings, *, variant="corrected", point=None, event_model=None):
    y = targets(rows, objective, sources)
    high_upside = targets(rows, "high")
    positive = high_upside > 0
    saved = {"engine": engine, "method": method, "objective": objective, "sources": sources,
             "columns": list(x.columns), "variant": variant}
    if method in ("point", "distributional"):
        center = point if point is not None else estimator(engine, settings).fit(x, y)
        saved["center"] = center
        if method == "distributional":
            # Approximate Gaussian location/scale, with scale fit to training-only errors.
            error = y - center.predict(x)
            saved["scale"] = estimator(engine, settings).fit(x, np.log(np.maximum(error**2, .04)))
    elif method == "quantile":
        saved["quantile"] = quantile_models(engine, x, y, settings)
        saved["levels"] = TREE_QUANTILES
    else:
        if positive.sum() < 30 or (~positive).sum() < 30:
            raise ValueError("The hurdle fit requires at least 30 instances of each exceedance class")
        saved["event"] = event_model if event_model is not None else estimator(
            engine, settings, classifier=True).fit(x, positive.astype(int))
        saved["nonexceed"] = np.quantile(high_upside[~positive], (np.arange(settings["samples"]) + .5) / settings["samples"])
        subset = x.loc[positive]
        if method == "hurdle":
            saved["quantile"] = quantile_models(engine, subset, y[positive], settings)
            saved["levels"] = TREE_QUANTILES
        else:
            if objective != "high":
                raise ValueError("The zero-inflated lognormal uses the observed-high anchor")
            log_magnitude = np.log(high_upside[positive])
            saved["center"] = estimator(engine, settings).fit(subset, log_magnitude)
            saved["log_sd"] = max(float(np.std(log_magnitude - saved["center"].predict(subset))), .15)
    return saved


def fit_point_spread(saved, x, rows, settings):
    """Apply the same stage/lead empirical residual estimator to every point objective."""
    from .models import fit_residual_samples

    point = saved["center"].predict(x) + offsets(rows, saved["objective"], saved["sources"])
    saved["spread"] = fit_residual_samples(rows.reset_index(drop=True), np.ones(len(rows), dtype=bool), point,
                                          {key: value for key, value in settings.items() if key != "blend_start"})


def predict(saved, frame, settings, *, x=None):
    from .distributions import quantile_samples

    x = frame[saved["columns"]].astype("float32") if x is None else x
    method, objective, sources = (saved[key] for key in ("method", "objective", "sources"))
    levels, samples = saved.get("levels", settings["quantiles"]), settings["samples"]
    z = ndtri((np.arange(samples) + .5) / samples)
    if method == "point":
        pooled, stage, lead, _ = saved["spread"]
        spread = np.stack([lead.get((s, h), stage.get(s, pooled))
                           for s, h in zip(frame.stage, frame.minutes_left // 180, strict=True)])
        draws = saved["center"].predict(x)[:, None] + spread
    elif method in ("quantile", "hurdle"):
        draws = quantile_samples(quantiles(saved["quantile"], x), levels, samples)
    elif method == "distributional":
        # E[log(Z²)] for standard-normal Z is approximately -1.2704.
        scale = np.exp(.5 * (saved["scale"].predict(x) + 1.2704)).clip(.2, 30)
        draws = saved["center"].predict(x)[:, None] + scale[:, None] * z
    else:
        draws = np.exp(np.clip(saved["center"].predict(x)[:, None] + saved["log_sd"] * z, -15, 5))
    if method in ("hurdle", "zero_inflated"):
        p_exceed = saved["event"].predict_proba(x)[:, 1]
        high = frame.observed_extreme.to_numpy()
        residuals = saved.get("nonexceed", np.zeros(1))
        nonexceed = reconstruct(np.broadcast_to(residuals, (len(frame), len(residuals))), frame, "high")
        conditional = reconstruct(draws, frame, objective, sources, positive=True)
        if saved.get("variant") == "legacy":
            # The historical nominal floor can lie above the nonexceeding settlement cell.
            threshold = high
            conditional = np.maximum(conditional, np.nextafter(high, np.inf)[:, None])
        else:
            threshold = np.floor(high) + .5 - 1e-8
            nonexceed = np.minimum(nonexceed, threshold[:, None])
        forecast = Forecast.hurdle(conditional, threshold, p_exceed, nonexceed=nonexceed)
    else:
        forecast = Forecast.uniform(reconstruct(draws, frame, objective, sources,
                                                conditioned=saved.get("variant") != "unconditioned"))
    if (saved.get("variant") == "corrected" and settings.get("integrate_running_high_uncertainty", True)
            and "running_high_upper_bound_f" in frame):
        forecast = forecast.integrate_bounds(frame)
    return forecast


def predict_checkpoint(path, frame, settings):
    """Replay a fitted and calibrated tree distribution on prepared issue rows."""
    from joblib import load

    saved = load(path)
    return calibrate(predict(saved, frame, settings), frame, saved["calibration"])


def explanations(saved, x, rows, reference, settings):
    name = saved["name"]
    model = saved["center"]
    shap = pd.DataFrame(tree_attributions(rows, x, model, np.ones(len(rows), dtype=bool), name, saved["engine"]))
    groups = {
        "regional gradients": [key for key in x if key.endswith("_gradient")],
        "NWP disagreement": [key for key in x if key.startswith("nwp__dis__")],
    }
    baseline = model.predict(x)
    parts = []
    for group, fields in groups.items():
        if fields:
            changed = x.copy()
            changed[fields] = reference[fields].median().to_numpy()
            parts.append(rows[["day", "issue_at", "hour", "regime"]].assign(
                model=name, group=group, prediction_change=model.predict(changed) - baseline))
    return shap, pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
