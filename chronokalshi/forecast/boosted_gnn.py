"""Connected Static GNN and quantile XGBoost forecast components."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
import torch
from xgboost import Booster, DMatrix, XGBRegressor

from ..temperature import floor_argument
from .clock_blend import CRAZY8, LEGACY_CRAZY8, SmoothClockBlend, pool_pair
from .distributions import constrain
from .extended_metrics import KEY, clock_slot
from .full_gnn import settlement_mass
from .full_gnn_nwp import clock_features
from .inference import predict_neural_batch
from .neural import TemporalModel

XGB = "XGBoost"
STATIC = "Static GNN"
BLEND = CRAZY8
FROZEN = "Frozen Hybrid GNN"
V1, V2, V3, V4 = (f"Boosted GNN V{i}" for i in range(1, 5))
FIXED = "Fixed correction"
TIME = "Time-dependent correction"
SMOOTH = SmoothClockBlend()
HISTORY_DAYS = 14
GATE_WEATHER = [
    "KNYC__cloud", "KNYC__wind_kt", "KNYC__wind_u", "KNYC__wind_v",
    "KNYC__temp_change_180", "observed_extreme", "network_coverage", "station_temp_range",
    "solar_elevation", "gnn_sd", "gnn_width_90", "gnn_skew", "nwp_path_knyc_range",
    "nwp_run_revision_abs", "forward_knyc_leads", "historical_gnn_bias",
]


def _extreme(values, axis, maximum=True):
    fill = -np.inf if maximum else np.inf
    reducer = np.max if maximum else np.min
    result = reducer(np.where(np.isfinite(values), values, fill), axis=axis)
    return np.where(np.isfinite(result), result, np.nan)


def weather_paths(frame, provider):
    """Use one eligible run per issue, plus an older eligible run for revision only."""
    columns, stations = {}, provider.schema.stations
    totals = []
    fields = provider.schema.fields
    for first in range(0, len(frame), 256):
        batch = frame.iloc[first:first + 256]
        (valid, _, _, inside) = clock_features(batch, 24)
        selected = provider.select(batch.issue_at)
        values = provider.values(selected, valid)
        temp = values[..., fields.index("temperature_2m")] * 1.8 + 32.
        remaining = np.where(inside[..., None], temp, np.nan)
        count = np.isfinite(remaining).sum(axis=1)
        peak = _extreme(remaining, 1)
        minimum = _extreme(remaining, 1, False)
        totals.append(np.stack([peak, minimum, np.nansum(remaining, axis=1) / np.where(count, count, np.nan),
                                count / np.maximum(inside.sum(axis=1, keepdims=True), 1)], axis=-1))
        data = {}
        for hour in range(12):
            data[f"nwp_path_temp_lead_{hour + 1:02d}"] = temp[:, hour, 0]
        for i, station in enumerate(stations):
            data[f"nwp_path_{station}_peak"] = peak[:, i]
            data[f"nwp_path_{station}_coverage"] = totals[-1][:, i, -1]
        for field in ("cloud_cover", "shortwave_radiation", "wind_speed_10m", "surface_pressure"):
            series = np.where(inside, values[:, :, 0, fields.index(field)], np.nan)
            counts = np.isfinite(series).sum(axis=1)
            data[f"nwp_path_{field}_mean"] = np.nansum(series, axis=1) / np.where(counts, counts, np.nan)
        earlier = provider.select(batch.issue_at - pd.Timedelta(hours=12))
        old = provider.values(earlier, valid)[:, :, 0, fields.index("temperature_2m")] * 1.8 + 32.
        paired = inside & np.isfinite(old) & np.isfinite(temp[..., 0]) & (earlier != selected)[:, None]
        revision = _extreme(np.where(paired, temp[..., 0], np.nan), 1) - _extreme(
            np.where(paired, old, np.nan), 1)
        data.update(nwp_run_revision=revision, nwp_run_revision_abs=np.abs(revision),
                    nwp_path_knyc_range=peak[:, 0] - minimum[:, 0])
        for name, array in data.items():
            columns.setdefault(name, []).append(array)
    tabular = pd.DataFrame({name: np.concatenate(parts) for name, parts in columns.items()}, index=frame.index)
    return np.concatenate(totals), tabular


@dataclass
class Forecast:
    quantiles: np.ndarray
    pmf: np.ndarray
    weight: np.ndarray
    correction: np.ndarray


class Encoder:
    def __init__(self, checkpoint, settings):
        self.saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.settings = settings
        self.model = TemporalModel(**self.saved["architecture"])
        self.model.load_state_dict(self.saved["state"])
        self.model.eval()

    def predict(self, frame, future):
        q, traces = predict_neural_batch(self.saved, frame, self.settings, model=self.model,
                                         future=future if self.saved["architecture"]["future_fields"] else None,
                                         trace=True)
        return physical_quantiles(q, frame, self.settings), traces


def physical_quantiles(q, frame, settings):
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite hybrid quantile")
    return constrain(np.sort(q, axis=1), floor_argument(frame, settings["target"], settings["measurement_slack_f"]),
                     settings["target"], settings["measurement_slack_f"])


def anchor_errors(frame, q, levels):
    """One out-of-sample anchor forecast per target date, issued at noon ET."""
    use = clock_slot(frame).eq(12) & frame.actual.notna() & frame.label_at.notna()
    anchors = frame.loc[use, [*KEY, "actual", "label_at"]].copy()
    anchors["error"] = anchors.actual - q[use, levels.index(.5)]
    if anchors.day.duplicated().any() or anchors.label_at.le(anchors.issue_at).any():
        raise ValueError("Invalid forecast error anchors")
    return anchors


def history_features(frame, anchors):
    """Read only prior-target-day errors whose official label has arrived."""
    errors = anchors.set_index("day")
    dates = pd.to_datetime(frame.day)
    values = []
    for lag in range(1, HISTORY_DAYS + 1):
        prior = (dates - pd.Timedelta(days=lag)).dt.strftime("%Y-%m-%d")
        known = prior.map(errors.label_at).le(frame.issue_at)
        values.append(prior.map(errors.error).where(known).to_numpy())
    past = np.stack(values, axis=1)
    count = np.isfinite(past).sum(axis=1)
    denominator = np.where(count, count, np.nan)
    last = past[np.arange(len(past)), np.argmax(np.isfinite(past), axis=1)]
    return pd.DataFrame(dict(historical_gnn_error=last, historical_gnn_bias=np.nansum(past, axis=1) / denominator,
                             historical_gnn_mae=np.nansum(np.abs(past), axis=1) / denominator,
                             historical_gnn_count=count), index=frame.index)


def features(frame, original, paths, q, pmf, traces, anchors, settings):
    """Build a named, ordered, causal feature schema shared by training and inference."""
    blocks = {}
    groups = {}
    for name in original:
        if name.startswith("nwp__"):
            group = "NWP features"
        elif name.startswith(tuple(f"{station}__" for station in settings["station_ids"]) + ("spatial__",)) or name == "observed_extreme":
            group = "Station observations"
        elif name in ("season_sin", "season_cos", "climate_position", "solar_elevation"):
            group = "Temporal features"
        else:
            group = "Original tabular features"
        groups[name] = group
    blocks["original"] = frame[original]
    blocks["nwp"] = pd.concat([paths, frame[["forward_knyc_leads"]]], axis=1)
    obs = frame[[f"{station}__temp_f" for station in settings["station_ids"]]]
    blocks["station"] = pd.DataFrame({"station_temp_range": obs.max(axis=1) - obs.min(axis=1),
                                      "network_coverage": frame.network_coverage}, index=frame.index)
    blocks["time"] = pd.DataFrame({"issue_slot": clock_slot(frame), "hours_to_settlement": frame.minutes_left / 60},
                                  index=frame.index)
    blocks["history"] = history_features(frame, anchors)
    levels = settings["quantiles"]
    blocks["quantiles"] = pd.DataFrame(q, columns=[f"gnn_q_{x:g}" for x in levels], index=frame.index)
    grid = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 2)
    mean = pmf @ grid
    centered = grid - mean[:, None]
    sd = np.sqrt((pmf * centered**2).sum(axis=1))
    skew = (pmf * centered**3).sum(axis=1) / np.where(sd > .01, sd, 1.)
    blocks["distribution"] = pd.DataFrame(dict(gnn_mean=mean, gnn_sd=sd, gnn_skew=skew,
        gnn_width_90=q[:, levels.index(.95)] - q[:, levels.index(.05)]), index=frame.index)
    blocks["embeddings"] = pd.DataFrame({
        f"gnn_{name}_{i:02d}": values[:, i]
        for name in ("center_embedding", "spatial_embedding", "decoder")
        for values in [traces[name]] for i in range(values.shape[1])
    }, index=frame.index)
    blocks["attention"] = pd.DataFrame(traces["attention"], index=frame.index,
        columns=[f"gnn_attention_{station}" for station in settings["station_ids"]])
    categories = {"nwp": "NWP features", "station": "Station observations", "time": "Temporal features",
                  "history": "Original tabular features", "quantiles": "GNN distribution statistics",
                  "distribution": "GNN distribution statistics", "embeddings": "GNN embeddings",
                  "attention": "Spatial attention"}
    groups.update((col, categories[key]) for key, block in blocks.items() if key != "original" for col in block)
    return pd.concat(blocks.values(), axis=1).replace([np.inf, -np.inf], np.nan).astype("float32"), groups


def residual_trees(design, q, actual, weights, params, levels, *, direct=False):
    """Each quantile has its own residual target and pinball objective."""
    trees = []
    for i, level in enumerate(levels):
        target = actual if direct else actual - q[:, i]
        tree = XGBRegressor(objective="reg:quantileerror", quantile_alpha=level, tree_method="hist",
                            verbosity=0, **params)
        tree.fit(design, target, sample_weight=weights)
        trees.append(tree.get_booster())
    return trees


def predict_trees(trees, design):
    values = design.to_numpy(dtype=np.float32, copy=False)
    return np.stack([tree.inplace_predict(values) for tree in trees], axis=1)


def make_forecast(frame, q, update, weight, settings, *, direct=False):
    weight = np.broadcast_to(weight, (len(frame),))
    moved = update if direct else q + weight[:, None] * update
    quantiles = physical_quantiles(moved, frame, settings)
    _, pmf = settlement_mass(quantiles, floor_argument(frame, settings["target"], settings["measurement_slack_f"]), settings)
    return Forecast(quantiles, pmf, weight, quantiles - q)


def gate_columns(regime):
    cols = ["issue_slot", "hours_to_settlement"]
    return cols + GATE_WEATHER if regime else cols


def _gate_design(x, gate):
    values = x[gate["columns"]].to_numpy(dtype=float)
    norm = np.clip((values - gate["mean"]) / gate["scale"], -4., 4.)
    clock = norm[:, :1]
    return np.column_stack([np.ones(len(x)), np.nan_to_num(norm), clock**2, clock**3])


def gate_weight(x, gate):
    return expit(_gate_design(x, gate) @ np.asarray(gate["coefficients"]))


def weight_grid(frame, q, delta, settings):
    grid = np.linspace(0., 1., 41)
    support = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 1)
    truth = frame.actual.to_numpy()[:, None] <= support
    losses = []
    for weight in grid:
        mass = make_forecast(frame, q, delta, weight, settings).pmf
        losses.append(np.square(mass.cumsum(axis=1)[:, :-1] - truth).sum(axis=1))
    return grid, np.stack(losses, axis=1)


def fit_gate(x, grid, losses, weights, fixed, *, regime, penalty):
    """Fit a bounded sigmoid gate on piecewise interpolated settlement CRPS."""
    columns = gate_columns(regime)
    values = x[columns].to_numpy(dtype=float)
    count = np.isfinite(values).sum(axis=0)
    mean = np.nansum(values, axis=0) / np.maximum(count, 1)
    scale = np.maximum(np.sqrt(np.nansum((values - mean)**2, axis=0) / np.maximum(count, 1)), .01)
    gate = dict(columns=columns, mean=mean.tolist(), scale=scale.tolist(), penalty=penalty)
    design = _gate_design(x, gate)
    anchor = np.zeros(design.shape[1])
    anchor[0] = logit(np.clip(fixed, .025, .975))
    rows = np.arange(len(x))
    step = grid[1] - grid[0]

    def objective(beta):
        p = expit(design @ beta)
        left = np.minimum((p / step).astype(int), len(grid) - 2)
        slope = (losses[rows, left + 1] - losses[rows, left]) / step
        loss = losses[rows, left] + slope * (p - grid[left])
        offset = beta - anchor
        return (weights @ loss + penalty * np.dot(offset, offset),
                design.T @ (weights * slope * p * (1 - p)) + 2 * penalty * offset)

    result = minimize(objective, anchor, method="L-BFGS-B", jac=True, bounds=[(-7., 7.)] * len(anchor))
    beta = result.x if np.isfinite(result.fun) and result.fun <= objective(anchor)[0] else anchor
    return gate | {"coefficients": beta.tolist(), "converged": bool(result.success)}


def benchmark_mass(frame, xgb_checkpoint, static_encoder, settings):
    """Compute the archived checkpoint forecasts and the fixed smooth PMF blend."""
    from .models import apply_residual_samples

    inputs = frame[xgb_checkpoint["features"]].astype("float32")
    shift = frame[xgb_checkpoint["residual_base"]].to_numpy()
    have = np.isfinite(shift)
    point = np.full(len(frame), np.nan)
    if have.any():
        point[have] = xgb_checkpoint["point"].predict(inputs.loc[have]) + shift[have]
    samples = apply_residual_samples(frame.reset_index(drop=True), point, settings, xgb_checkpoint["calibration"])
    low, high = settings["outcome_min"], settings["outcome_max"]
    xgb = np.zeros((len(frame), high - low + 3), dtype=np.float32)
    from .ifs_inference import sample_mass
    for i, draws in samples.items():
        xgb[i] = sample_mass(draws, settings)
    _, gnn = settlement_mass(predict_neural_batch(static_encoder.saved, frame, settings, model=static_encoder.model),
                             floor_argument(frame, settings["target"], settings["measurement_slack_f"]), settings)
    return {XGB: xgb, STATIC: gnn, BLEND: pool_pair(xgb, gnn, SMOOTH.gnn_weight(clock_slot(frame)))}


class BoostedGNN:
    """Load a self-contained experiment bundle and return PMFs on its settlement grid."""

    def __init__(self, bundle):
        import json
        from joblib import load

        self.path = Path(bundle)
        self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        self.settings = self.manifest["settings"]
        torch.set_num_threads(self.settings["threads"])
        self.stations = self.settings["station_ids"]
        self.encoders = {key: Encoder(self.path / "models" / value, self.settings)
                         for key, value in self.manifest["encoders"].items()}
        self.static = Encoder(self.path / "models/archive_static.pt", self.settings)
        self.xgb = load(self.path / "models/archive_xgb.joblib")
        self.grid = np.arange(self.settings["outcome_min"] - 1, self.settings["outcome_max"] + 2)
        self.trees = {}

    def prepare(self, frame, provider, anchors, encoder="primary", *, paths=None):
        paths = weather_paths(frame, provider) if paths is None else paths
        q, trace = self.encoders[encoder].predict(frame, paths[0])
        base = make_forecast(frame, q, np.zeros_like(q), 0., self.settings)
        design, groups = features(frame, self.manifest["original_features"], paths[1], q, base.pmf,
                                  trace, anchors, self.settings)
        return base, design, trace, groups

    def forecast_prepared(self, frame, base, design, name):
        spec = self.manifest["variants"][name]
        model_id = spec["tree"]
        if model_id not in self.trees:
            trees = []
            for i in range(len(self.settings["quantiles"])):
                booster = Booster(params={"nthread": self.settings["threads"]})
                booster.load_model(self.path / "models" / model_id / f"{i:02d}.ubj")
                trees.append(booster)
            self.trees[model_id] = trees
        delta = predict_trees(self.trees[model_id], design[spec["columns"]])
        weight = spec["weight"]
        if weight == "smooth":
            weight = 1 - SMOOTH.gnn_weight(design.issue_slot)
        elif isinstance(weight, str):
            weight = gate_weight(design, self.manifest["gates"][weight])
        return make_forecast(frame, base.quantiles, delta, weight, self.settings, direct=spec["direct"])

    def predict(self, frame, provider, anchors, models=None):
        if models is None:
            models = (XGB, STATIC, BLEND, FROZEN, V1, V2, V3, V4)
        models = tuple(BLEND if name == LEGACY_CRAZY8 else name for name in models)
        results = {}
        if any(name in (XGB, STATIC, BLEND) for name in models):
            results.update({name: pmf for name, pmf in
                benchmark_mass(frame, self.xgb, self.static, self.settings).items() if name in models})
        paths, prepared = None, {}
        for name in models:
            if name in results:
                continue
            encoder = "primary" if name == FROZEN else self.manifest["variants"][name]["encoder"]
            if encoder not in prepared:
                paths = weather_paths(frame, provider) if paths is None else paths
                history = anchors[encoder] if isinstance(anchors, dict) else anchors
                prepared[encoder] = self.prepare(frame, provider, history, encoder, paths=paths)[:2]
            base, design = prepared[encoder]
            results[name] = base.pmf if name == FROZEN else self.forecast_prepared(frame, base, design, name).pmf
        return results

    def explain_median(self, name, design):
        spec = self.manifest["variants"][name]
        i = self.settings["quantiles"].index(.5)
        if spec["tree"] in self.trees:
            booster = self.trees[spec["tree"]][i]
        else:
            booster = Booster(params={"nthread": self.settings["threads"]})
            booster.load_model(self.path / "models" / spec["tree"] / f"{i:02d}.ubj")
        return booster.predict(DMatrix(design[spec["columns"]]), pred_contribs=True)
