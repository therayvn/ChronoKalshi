"""Quantile-head ablation using the final PMF fold's weather inputs and calendar."""

import json
import logging

from filelock import FileLock
import numpy as np
import torch
from xgboost import QuantileDMatrix, train as xgb_train

from ..store import atomic
from . import crazy8_pmf as pmf
from .crazy8_pmf_data import GRAPH_AUX, fit_before
from .distributions import quantile_samples
from .neural import TemporalModel

LOG = logging.getLogger(__name__)
MATCHED_QUANTILE = "Matched quantile heads"


def quantile_mass(quantiles, levels, feasible, count):
    samples = pmf.integer_bin(quantile_samples(quantiles, levels, count)).astype(int)
    samples = np.clip(samples, feasible.argmax(axis=1)[:, None], feasible.shape[1] - 1)
    mass = np.zeros(feasible.shape, dtype="float32")
    np.add.at(mass, (np.arange(len(samples))[:, None], samples), 1 / count)
    return pmf.normalize(mass, feasible)


def matched_control(output, frame, support, feasible, training, calendar):
    """Switch only the XGBoost and static GNN forecast heads to quantile objectives."""
    model_path = output / "models" / calendar["validation_start"]
    with FileLock(model_path / "quantile_control.lock"):
        return fit_matched_control(output, model_path, frame, support, feasible, training, calendar)


def fit_matched_control(output, model_path, frame, support, feasible, training, calendar):
    config = json.loads((output / "training_configuration.json").read_text())["weather"]
    levels = np.asarray(config["quantiles"], dtype="float32")
    predict = np.flatnonzero(frame.split.eq("test"))
    forecasts = model_path / "matched_quantile_forecasts.npz"
    if forecasts.exists():
        with np.load(forecasts) as saved_forecast:
            if np.array_equal(saved_forecast["ids"], predict):
                blended = np.zeros(feasible.shape, dtype="float32")
                blended[predict] = saved_forecast["pmf"]
                return blended
    target = frame.actual.to_numpy(dtype="float32") - support[0]
    eligible = np.isfinite(target) & (target >= 0) & (target < len(support))
    cls = np.where(eligible, target, 0).astype(int)
    fit = np.flatnonzero(fit_before(frame, calendar["validation_start"]) & eligible & feasible[np.arange(len(frame)), cls])
    rng = np.random.default_rng(training["seed"])
    sampled = rng.choice(fit, size=max(2, int(len(fit) * .52)), replace=False)
    missing = np.setdiff1d(np.unique(cls[fit]), cls[sampled])
    sampled = np.r_[sampled, [fit[np.flatnonzero(cls[fit] == c)[0]] for c in missing]].astype(int)
    graph_fit = rng.choice(fit, size=max(2, int(len(fit) * .45)), replace=False)
    LOG.info("Training matched quantile controls for the final weather fold")
    with np.load(model_path / "xgboost_design.npz") as design:
        columns = design["feature_names"].tolist()
    x = np.ascontiguousarray(frame[columns].to_numpy(dtype="float32", na_value=np.nan, copy=True))
    x[~np.isfinite(x)] = np.nan
    matrix = QuantileDMatrix(x[sampled], label=target[sampled], max_bin=48, nthread=training["threads"])
    tree = xgb_train(dict(objective="reg:quantileerror", quantile_alpha=levels, tree_method="hist",
                          max_depth=4, eta=.14, max_bin=48, nthread=training["threads"],
                          subsample=.9, colsample_bytree=.8, seed=training["seed"]),
                     matrix, num_boost_round=training["tree_rounds"])
    tree_mass = quantile_mass(tree.inplace_predict(x[predict], strict_shape=True), levels,
                              feasible[predict], config["samples"])
    atomic(model_path / "quantile_xgboost.ubj", lambda file: file.write_bytes(tree.save_raw(raw_format="ubj")))
    del x, matrix

    saved = torch.load(model_path / "static_gnn.pt", weights_only=False, map_location="cpu")
    architecture = saved["architecture"] | {"levels": len(levels)}
    torch.manual_seed(training["seed"])
    model = TemporalModel(**architecture)
    used = np.unique(np.r_[graph_fit, predict])

    def read_array(name):
        primary = np.load(output / f"{name}.npy", mmap_mode="r")
        if (used >= len(primary)).any():
            midnight = np.load(output / f"midnight_{name}.npy", mmap_mode="r")
            return np.concatenate([primary[used[used < len(primary)]], midnight[used[used >= len(primary)] - len(primary)]])
        return primary[used]

    def scale(values, stats, mask=False):
        center, spread = saved[stats]
        normalized = np.nan_to_num(np.clip((values - center) / spread, -12, 12)).astype("float32")
        return torch.from_numpy(np.concatenate([normalized, np.isfinite(values)], axis=-1) if mask else normalized)

    history = read_array("history")
    state = history[:, -1, :, [0, 3, 4]].transpose(1, 2, 0).copy()
    state[:, :, 0] = (state[:, :, 0] - 60.) / 20.
    state = np.concatenate([np.nan_to_num(state), np.isfinite(history[:, -1, :, :1])], axis=-1).astype("float32")
    arrays = [
        scale(history, "history_stats", mask=True),
        scale(frame.iloc[used][GRAPH_AUX].to_numpy(dtype="float32"), "aux_stats"),
        scale(read_array("nwp_nodes"), "future_stats", mask=True),
        torch.from_numpy(state),
    ]
    center, spread = float(target[graph_fit].mean()), float(target[graph_fit].std())
    truth = torch.from_numpy((target[used] - center) / spread)
    quantiles = torch.from_numpy(levels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.002)
    selected = np.searchsorted(used, graph_fit)
    batch_size = training["batch_size"]
    for _ in range(training["graph_epochs"]):
        for batch in np.array_split(rng.permutation(selected), int(np.ceil(len(selected) / batch_size))):
            optimizer.zero_grad()
            q, _ = model(*(array[batch] for array in arrays))
            error = truth[batch, None] - q
            torch.maximum(error * quantiles, error * (quantiles - 1)).mean().backward()
            optimizer.step()
    model.eval()
    prediction = []
    with torch.inference_mode():
        for batch in np.array_split(np.searchsorted(used, predict), int(np.ceil(len(predict) / batch_size))):
            q, _ = model(*(array[batch] for array in arrays))
            prediction.append(q.numpy() * spread + center)
    gnn = quantile_mass(np.concatenate(prediction), levels, feasible[predict], config["samples"])
    atomic(model_path / "quantile_static_gnn.pt", lambda file: torch.save(
        saved | dict(state=model.state_dict(), architecture=architecture, quantiles=levels,
                     quantile_target_center=center, quantile_target_scale=spread), file))
    blended = np.zeros(feasible.shape, dtype="float32")
    blended[predict] = pmf.mixture(tree_mass, gnn, frame.hour.to_numpy()[predict])
    atomic(forecasts, lambda file: np.savez_compressed(file.open("wb"), ids=predict, pmf=blended[predict]))
    return blended
