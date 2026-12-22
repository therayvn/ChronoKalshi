"""Paired settlement scores and hourly temperature residual experiments for IFS HRES."""

from copy import deepcopy
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from ..ifs_archive import HOUR, MODEL, TEMP
from .data import NODE
from .extended_metrics import KEY, clock_slot
from .full_gnn import training_ids
from .full_gnn_nwp import Schema
from .full_gnn_report import score
from .gnn_explainability import AUX
from .ifs_features import issue_features
from .ifs_run import prepare
from .models import feature_sets
from .nwp import future_grid

DAILY_MODELS = ("stgnn_residual", "xgboost_residual_ifs", "stgnn_static")
PATH_GRAPHS = (
    ("stgnn_path_direct", "dynamic", None),
    ("stgnn_path_static", "static", None),
    ("stgnn_path_local_1hop", "dynamic", 1),
    ("stgnn_path_local_2hop", "dynamic", 2),
)
PATH_MODELS = ("xgboost_path", *(name for name, _, _ in PATH_GRAPHS))
OPERATIONAL = ("recorded", "estimated")


def settlement_scores(run):
    """Score exactly the archived daily PMFs on common, labeled test issuances."""
    settings = json.loads((run / "configuration.json").read_text())["settings"]
    rows = pd.read_parquet(run / "schedule.parquet", columns=[
        *KEY, "actual", "split", "checkpoint", "availability_basis"])
    if rows.duplicated(KEY).any():
        raise ValueError("Duplicate benchmark issuance keys")
    rows = rows.loc[rows.split.eq("test") & rows.actual.notna()].copy()
    rows["slot"] = clock_slot(rows)
    rows["operational"] = rows.availability_basis.isin(OPERATIONAL)
    joint = rows
    for model in DAILY_MODELS:
        pred = pd.read_parquet(run / "predictions" / f"{model}.parquet")
        joint = joint.merge(pred.rename(columns={"pmf": model}), on=KEY, how="left", validate="one_to_one")
    coverage = joint.drop(columns=list(DAILY_MODELS)).assign(
        **{name: joint[name].notna() for name in DAILY_MODELS},
        paired=joint[list(DAILY_MODELS)].notna().all(axis=1))
    common = joint.loc[coverage.paired]
    if common.empty:
        raise ValueError("The daily models share no labeled test issuances")
    return pd.concat([score(common[rows.columns], np.stack(common[model]), settings).assign(model=model)
                      for model in DAILY_MODELS], ignore_index=True), coverage


@dataclass
class PathInputs:
    frame: pd.DataFrame
    settings: dict
    geo: pd.DataFrame
    edges: pd.DataFrame
    nodes: np.ndarray
    grid: np.ndarray
    future: np.ndarray
    raw: np.ndarray
    base: np.ndarray
    actual: np.ndarray


def prepare_paths(lake, run, *, days_per_split=None, training_stride=4):
    """Replay benchmark inputs and align hourly verification and the selected IFS cycle."""
    settings = json.loads((run / "configuration.json").read_text())["settings"]
    if settings["trajectory_minutes"] != 60 or settings["station_ids"][0] != "KNYC":
        raise ValueError("This experiment requires hourly verification with KNYC as the first station")
    schema = Schema(tuple(settings["station_ids"]), (MODEL,), tuple(settings["ifs_fields"]))
    frame, geo, edges, provider, train, calibration, _, _ = prepare(lake, settings, schema)
    frame["path_split"] = np.select([train, calibration, frame.split.eq("test")],
                                    ["train", "validation", "test"], default="")
    if days_per_split is not None:
        if days_per_split < 1:
            raise ValueError("Days per split must be positive")
        # A small, date-stratified subset for checking the entire pipeline.
        selected = []
        for split in ("train", "validation", "test"):
            days = frame.loc[frame.path_split.eq(split), "day"].unique()
            selected.extend(days[np.linspace(0, len(days) - 1, min(days_per_split, len(days)), dtype=int)])
        frame = frame.loc[frame.day.isin(selected)]
    fit = training_ids(frame, np.flatnonzero(frame.path_split.eq("train")), training_stride)
    ids = np.sort(np.concatenate([fit, np.flatnonzero(frame.path_split.isin(["validation", "test"]))]))
    frame = frame.iloc[ids].reset_index(drop=True)
    if frame.path_split.nunique() != 3:
        raise ValueError("Hourly paths require training, early-stopping validation, and test issuances")
    features, nodes = issue_features(frame, provider)
    daily_base = np.broadcast_to(features.raw_ifs_archived_hours.to_numpy()[:, None], nodes.shape[:2])
    nodes = np.concatenate([nodes, daily_base[..., None]], axis=-1)
    frame = pd.concat([frame, features], axis=1)
    grid = future_grid(frame, 60)
    issue = pd.DatetimeIndex(frame.issue_at).as_unit("ns").asi8
    future = grid > issue[:, None]
    selected = provider.select(frame.issue_at)
    temperature = schema.fields.index(TEMP)
    raw = np.concatenate([provider.values(selected[i:i + 256], grid[i:i + 256])[:, :, 0, temperature]
                          for i in range(0, len(frame), 256)]) * 1.8 + 32.
    raw = np.where(future, raw, np.nan)
    # Fall back to the same delayed station observation for both models when IFS lacks a lead.
    persistence = frame.KNYC__temp_f.to_numpy(dtype="float32")[:, None]
    base = np.where(future, np.where(np.isfinite(raw), raw, persistence), np.nan)
    actual = np.stack(frame.verification).reshape(len(frame), grid.shape[1], len(schema.stations))[:, :, 0]
    return PathInputs(frame, settings, geo, edges, nodes, grid, future, raw, base, actual)


def _tree_paths(inputs, fit, validation, test, trees):
    from xgboost import XGBRegressor

    frame, settings = inputs.frame, inputs.settings
    columns = feature_sets(frame, settings["station_ids"])["residual"]
    issuance_features = frame[columns].to_numpy(dtype="float32")
    issuance = pd.DatetimeIndex(frame.issue_at).as_unit("ns").asi8

    def design(rows, hours):
        lead = (inputs.grid[rows, hours] - issuance[rows]) / HOUR.value
        hourly = np.column_stack([hours, lead, inputs.base[rows, hours],
                                  np.isfinite(inputs.raw[rows, hours])]).astype("float32")
        return np.concatenate([issuance_features[rows], hourly], axis=1)

    train_rows, train_hours = np.where(fit)
    val_rows, val_hours = np.where(validation)
    labels = inputs.actual - inputs.base
    model = XGBRegressor(n_estimators=trees, max_depth=5, learning_rate=.06, tree_method="hist",
                         objective="reg:absoluteerror", eval_metric="mae", early_stopping_rounds=15,
                         n_jobs=settings["threads"], random_state=settings["seed"])
    model.fit(design(train_rows, train_hours), labels[train_rows, train_hours],
              eval_set=[(design(val_rows, val_hours), labels[val_rows, val_hours])], verbose=False)
    rows, hours = np.where(test)
    residuals = np.concatenate([model.predict(design(rows[i:i + 8192], hours[i:i + 8192]))
                                for i in range(0, len(rows), 8192)])
    return residuals + inputs.base[rows, hours], {"steps": model.best_iteration + 1,
                                                 "validation_mae": model.best_score}


def _graph_paths(inputs, fit, validation, test, epochs):
    import torch

    from .gnn_ablation import ControlledGraph, pair_graph
    from .neural import TemporalModel, _geometry, _scaled

    frame, settings = inputs.frame, inputs.settings
    stations = settings["station_ids"]
    steps = settings["context_steps"]
    fit_issues = fit.any(axis=1)
    fit_ids, val_ids, test_ids = (np.flatnonzero(mask.any(axis=1)) for mask in (fit, validation, test))
    history = np.stack(frame.history).reshape(len(frame), steps, len(stations), len(NODE))
    state = history[:, -1][:, :, [0, 3, 4]].copy()
    state[..., 0] = (state[..., 0] - 60.) / 20.
    state = torch.as_tensor(np.concatenate([np.nan_to_num(state), np.isfinite(history[:, -1, :, :1])], axis=-1))
    # Keep the per-station issuance covariates. The KNYC node also receives the hourly baseline
    # and the raw IFS path, whose availability mask identifies persistence-filled hours.
    path = np.full((len(frame), len(stations), inputs.grid.shape[1] * 2), np.nan, dtype="float32")
    path[:, 0] = np.concatenate([inputs.base, inputs.raw], axis=1)
    node_features = np.concatenate([inputs.nodes, path], axis=-1)
    aux = frame[list(AUX)].to_numpy(dtype="float32")
    normed = []
    for values, axes, missing in ((history, (0, 1, 2), True), (aux, 0, False), (node_features, (0, 1), True)):
        scaled, _, _ = _scaled(values, fit_issues, axes)
        if missing:
            scaled = np.concatenate([scaled, np.isfinite(values)], axis=-1)
        normed.append(torch.from_numpy(scaled))
    hist, context, nwp = normed
    static, edge = _geometry(inputs.geo, inputs.edges, stations)
    arch = dict(fields=hist.shape[-1], stations=len(stations), static=static, edges=edge,
                levels=inputs.grid.shape[1], future_fields=nwp.shape[-1])
    pair, mask = pair_graph(stations, static, inputs.edges, "local", settings["seed"])
    labels = inputs.actual - inputs.base
    center = labels[fit].mean()
    scale = max(float(labels[fit].std()), 1.)
    truth = torch.as_tensor(np.nan_to_num((labels - center) / scale), dtype=torch.float32)
    paths, details = {}, {}
    torch.set_num_threads(settings["threads"])

    def predict(model, ids):
        return model(hist[ids], context[ids], nwp[ids], state[ids])[0]

    for name, graph, hops in PATH_GRAPHS:
        torch.manual_seed(settings["seed"])
        rng = np.random.default_rng(settings["seed"])
        model_arch = dict(arch, graph=graph)
        model = (TemporalModel(**model_arch) if hops is None
                 else ControlledGraph(model_arch, "local", pair, mask, hops=hops))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
        best_score, best_epoch, best = np.inf, 0, None
        for epoch in range(1, epochs + 1):
            model.train()
            ordered = rng.permutation(fit_ids)
            for i in range(0, len(ordered), 128):
                ids = ordered[i:i + 128]
                optimizer.zero_grad()
                error = (predict(model, ids) - truth[ids])[fit[ids]]
                error.abs().mean().backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                total = sum((predict(model, ids) - truth[ids])[validation[ids]].abs().sum().item()
                            for ids in np.array_split(val_ids, int(np.ceil(len(val_ids) / 256))))
            val_mae = total * scale / validation.sum()
            if val_mae < best_score:
                best_score, best_epoch, best = val_mae, epoch, deepcopy(model.state_dict())
            if epoch - best_epoch >= settings["neural_patience"]:
                break
        model.load_state_dict(best)
        with torch.inference_mode():
            output = torch.cat([predict(model, ids) for ids in
                                np.array_split(test_ids, int(np.ceil(len(test_ids) / 256)))]).numpy()
        paths[name] = (output * scale + center + inputs.base[test_ids])[test[test_ids]]
        details[name] = {"steps": best_epoch, "validation_mae": best_score,
                         "parameters": sum(p.numel() for p in model.parameters())}
    return paths, details


def fit_paths(inputs, *, epochs=6, trees=160):
    """Fit point residual paths and return all future test slots, including coverage gaps."""
    if epochs < 1 or trees < 1:
        raise ValueError("Epoch and tree counts must be positive")
    frame = inputs.frame
    eligible = inputs.future & np.isfinite(inputs.base)
    labeled = eligible & np.isfinite(inputs.actual)
    fit = labeled & frame.path_split.eq("train").to_numpy()[:, None]
    validation = labeled & frame.path_split.eq("validation").to_numpy()[:, None]
    testing = frame.path_split.eq("test").to_numpy()[:, None]
    test = eligible & testing
    if not all(mask.any() for mask in (fit, validation, test)):
        raise ValueError("No eligible slots for one or more chronological splits")
    tree, tree_details = _tree_paths(inputs, fit, validation, test, trees)
    graphs, details = _graph_paths(inputs, fit, validation, test, epochs)

    rows, hours = np.where(inputs.future & testing)
    result = frame.iloc[rows][[*KEY, "checkpoint", "availability_basis"]].reset_index(drop=True)
    result["slot"] = clock_slot(result)
    result["valid_at"] = pd.to_datetime(inputs.grid[rows, hours], utc=True)
    result["lead_hours"] = (result.valid_at - result.issue_at).dt.total_seconds() / 3600
    result["actual_f"] = inputs.actual[rows, hours]
    result["ifs_f"] = inputs.raw[rows, hours]
    result["baseline_f"] = inputs.base[rows, hours]
    for model, values in {"xgboost_path": tree, **graphs}.items():
        result[model] = np.nan
        result.loc[test[rows, hours], model] = values
    training = pd.DataFrame.from_dict({"xgboost_path": tree_details, **details}, orient="index")
    return result, training.assign(train_slots=fit.sum(), validation_slots=validation.sum())
