"""Matched graph refits and perturbation audit for meteorological feature importance."""

from copy import deepcopy
import logging
from time import perf_counter

from joblib import dump, load
import numpy as np
import pandas as pd
import torch

from ..store import atomic
from ..temperature import floor_argument
from .full_gnn import FullGNN, _moments, _normalize, _stats, settlement_mass, training_ids
from .full_gnn_nwp import HOUR, clock_features
from .gnn_explainability import AUX
from .meteorological_importance import NWP_FIELDS, delta_record, experiment_splits
from .neural import TemporalModel, _geometry
from .extended_metrics import block_indices

LOG = logging.getLogger(__name__)


def history_tensor(frame, geo, settings):
    """Add cached causal station fields to the original network history channels."""
    original = ("temp_f", "dewpoint_f", "rh_pct", "pressure_hpa", "cloud", "temp_change_60",
                "temp_mean_15", "temp_std_15", "temp_age")
    from .data import NODE
    base = np.stack(frame.history).reshape(len(frame), settings["context_steps"], len(geo), len(NODE))
    raw = base[..., [NODE.index(name) for name in original]]
    labels = [(name, "temperature" if name.startswith("temp_") else {
        "dewpoint_f": "dew_point", "rh_pct": "humidity", "pressure_hpa": "pressure", "cloud": "cloud"
    }[name]) for name in original]
    keys = frame.drop_duplicates("observation_cutoff_utc").set_index("observation_cutoff_utc")
    end = pd.DatetimeIndex(frame.observation_cutoff_utc).as_unit("ns").asi8
    offsets = HOUR.value * np.arange(settings["context_steps"] - 1, -1, -1)
    positions = (end[:, None] - offsets).ravel()
    lookup = pd.to_datetime(positions, utc=True)
    extra = []
    for field, variable in (
        ("wind_kt", "wind_speed"), ("wind_from_deg", "wind_dir"), ("gust_kt", "gust"),
        ("station_pressure_inhg", "pressure"), ("slp_hpa", "pressure"), ("pressure_change_180", "pressure"),
        ("precip_1h_in", "precip"), ("precip_1min_in", "precip"), ("skyl1", "cloud"),
    ):
        values = keys[[f"{s}__{field}" for s in geo.station]].reindex(lookup).to_numpy(dtype="float32")
        values = values.reshape(len(frame), settings["context_steps"], len(geo))
        if field == "wind_from_deg":
            extra.extend([np.sin(np.deg2rad(values)), np.cos(np.deg2rad(values))])
            labels.extend([("direction_sin", variable), ("direction_cos", variable)])
        else:
            extra.append(values)
            labels.append((field, variable))
    extra.append(raw[..., 0] - raw[..., :1, 0])
    labels.append(("station_temperature_gradient", "spatial"))
    return np.concatenate([raw, np.stack(extra, axis=-1)], axis=-1), labels


def normalize(block, ids):
    axes = tuple(range(block.ndim - 1))
    stats = _stats(*_moments(block[ids], axes))
    return _normalize(block, stats, mask=True)


def mean_max_block(values, axis):
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    mean = np.divide(np.nansum(values, axis=axis), count,
                     out=np.full(count.shape, np.nan, dtype="float32"), where=count > 0)
    peak = np.max(np.where(finite, values, -np.inf), axis=axis)
    return mean, np.where(count, peak, np.nan)


def graph_inputs(frame, raw, obs_labels, paths, schema_fields, meta, design, train, model, *, nwp_spatial, keep="all",
                 measurement_slack_f=0.):
    observed = [i for i, (_, variable) in enumerate(obs_labels)
                if variable in design.obs and (keep == "all" or variable != "spatial")]
    # Graph masking is established prior to every fit. The temperatures and coverage
    # flags are absent when their respective source is excluded.
    with_obs = bool(observed)
    h = raw[..., observed] if observed else np.full((*raw.shape[:-1], 1), np.nan, dtype="float32")
    if keep == "center":
        h = h.copy()
        h[:, :, 1:] = np.nan
    if keep == "neighbors":
        h = h.copy()
        h[:, :, :1] = np.nan
    aux = frame[list(AUX)].to_numpy(dtype="float32")
    floor = floor_argument(frame, "max", measurement_slack_f)
    if "temperature" not in design.obs or keep == "neighbors":
        aux[:, -1] = np.nan
        floor = np.full(len(frame), np.nan)
    h = normalize(h, train)
    aux = _normalize(aux, _stats(*_moments(aux[train], 0)))
    weather, labels = [], []
    rel, local, inside = clock_features(frame, 24)[1:]
    for i, field in enumerate(schema_fields):
        variable = NWP_FIELDS[field]
        if variable not in design.nwp or not np.isfinite(paths[train, :, :, i]).any():
            continue
        values = paths[..., i].transpose(0, 2, 1)
        parts = [(field, values)] if field != "wind_direction_10m" else [
            ("direction_sin", np.sin(np.deg2rad(values))), ("direction_cos", np.cos(np.deg2rad(values)))]
        for label, part in parts:
            weather.append(part)
            labels.append((label, variable))
    if nwp_spatial and "spatial" in design.nwp and weather:
        temp = paths[..., schema_fields.index("temperature_2m")].transpose(0, 2, 1)
        weather.append(temp - temp[:, :1])
        labels.append(("temperature_gradient", "spatial"))
    future = None
    if weather:
        values = np.stack(weather, axis=-1)
        age = meta.run_age.to_numpy(dtype="float32")
        if model == "Static GNN":
            # Mean and max dual summaries are the static input counterpart of the full forecast path.
            all_mean, all_max = mean_max_block(values, 2)
            day_mean, day_max = mean_max_block(np.where(inside[:, None, :, None], values, np.nan), 2)
            parts = [all_mean, all_max, day_mean, day_max]
            future = normalize(np.concatenate(parts, axis=-1), train)
            future = np.concatenate([future, np.broadcast_to(np.nan_to_num(age, nan=-1)[:, None, None] / 48,
                                     (*future.shape[:2], 1))], axis=-1)
            labels = [(f"{label} {stat}", variable) for stat in ("mean", "max", "day mean", "day max")
                      for label, variable in labels]
        else:
            future = normalize(values, train)
            phase = local * 2 * np.pi / 24
            physical = np.stack([rel / 24, np.sin(phase), np.cos(phase), inside,
                                 np.nan_to_num(age[:, None] + rel, nan=-1) / 48], axis=-1)
            future = np.concatenate([future, np.broadcast_to(physical[:, None],
                                     (*future.shape[:-1], physical.shape[-1]))], axis=-1).astype("float32")
    if future is None and model == "Static GNN":
        future = np.empty((len(frame), raw.shape[2], 0), dtype="float32")
    return tuple(None if item is None else torch.from_numpy(item) for item in (h, aux, future)), (
        [obs_labels[i] for i in observed], labels, with_obs, floor)


def forward(model, kind, inputs, *, active=None):
    history, aux, future = inputs
    if kind == "Full GNN":
        return model(history, aux, future, active=active)
    state = aux.new_ones((len(aux), history.shape[2], 4))
    return model(history, aux, future, state, active=active)[0]


def batch(inputs, ids):
    return tuple(None if x is None else x[ids] for x in inputs)


def probabilities(q, center, scale, floor, settings):
    return settlement_mass(q.numpy() * scale + center, floor, settings)[1]


def fit_graph(frame, settings, tensors, attributes, geometry, kind, graph, *, validation_predictions=False):
    train, early_val, late_val, held = experiment_splits(frame)
    ids = training_ids(frame, np.flatnonzero(train), graph["training_stride"])
    checks, tests = np.flatnonzero(early_val), np.flatnonzero(held)
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    height = tensors[0].shape[-1]
    future_fields = 0 if tensors[2] is None else tensors[2].shape[-1]
    geo, edges = geometry
    if kind == "Full GNN":
        mode = "trajectory" if future_fields else "none"
        model = FullGNN(geo, edges, len(settings["quantiles"]), future_fields, mode, attributes[2],
                        observation_fields=height)
    else:
        model = TemporalModel(height, len(geo), geo, edges, len(settings["quantiles"]), "static",
                              future_fields=future_fields)
    floor = attributes[-1]
    actual = frame.actual.to_numpy(dtype="float32")
    center, scale = float(actual[ids].mean()), max(float(actual[ids].std()), 1.)
    levels = torch.tensor(settings["quantiles"], dtype=torch.float32)
    target = torch.from_numpy((actual - center) / scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
    best, best_loss, best_epoch = None, np.inf, 0
    support = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 1)
    started = perf_counter()
    batch_size = graph["batch_size"]
    for epoch in range(1, graph["epochs"] + 1):
        model.train()
        shuffled = rng.permutation(ids)
        for offset in range(0, len(shuffled), batch_size):
            b = shuffled[offset:offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            error = target[b, None] - forward(model, kind, batch(tensors, b))
            torch.maximum(error * levels, error * (levels - 1)).mean().backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            q = torch.cat([forward(model, kind, batch(tensors, b)) for b in np.array_split(checks, 6)])
            mass = probabilities(q, center, scale, floor[checks], settings)
            loss = np.square(mass.cumsum(axis=1)[:, :-1] - (actual[checks, None] <= support)).sum(axis=1).mean()
        if loss < best_loss:
            best_loss, best, best_epoch = float(loss), deepcopy(model.state_dict()), epoch
    model.load_state_dict(best)
    model.eval()
    elapsed = perf_counter() - started
    start = perf_counter()
    output_ids = np.union1d(np.flatnonzero(late_val), tests) if validation_predictions else tests
    with torch.inference_mode():
        q = torch.cat([forward(model, kind, batch(tensors, output_ids[i:i + batch_size]))
                       for i in range(0, len(output_ids), batch_size)])
    mass = probabilities(q, center, scale, floor[output_ids], settings)
    cost = dict(train_seconds=elapsed, batch_seconds=perf_counter() - start, epoch=best_epoch,
                validation_crps=best_loss, parameters=sum(p.numel() for p in model.parameters()),
                train_rows=len(ids), calibration_rows=len(checks), features=height + future_fields)
    return mass, model, center, scale, cost


def averages_by_day(frame, values):
    return pd.Series(values, index=frame.day).groupby(level=0).mean().mean()


def graph_attributions(frame, tensors, attributes, model, kind, center, scale, settings, geo, cohort):
    held = np.flatnonzero(frame.split.eq("test"))
    # Six deterministic issuance blocks per day across every seventh test date.
    selected_days = sorted(frame.loc[held, "day"].unique())[::3]
    slots = ["-1/16:00", "0/03:00", "0/07:00", "0/10:00", "0/13:00", "0/16:00", "0/20:00"]
    ids = np.flatnonzero(frame.day.isin(selected_days) & frame.slot.isin(slots))
    rows = frame.iloc[ids].reset_index(drop=True)
    floor = attributes[-1][ids]
    hs, aux, fs = batch(tensors, ids)
    original = (hs, aux, fs)
    support = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 1)
    actual = rows.actual.to_numpy()[:, None]

    def eval_loss(args, floor_value, active=None):
        with torch.inference_mode():
            q = forward(model, kind, args, active=active)
        mass = probabilities(q, center, scale, floor_value, settings)
        return np.square(mass.cumsum(axis=1)[:, :-1] - (actual <= support)).sum(axis=1)

    clean = eval_loss(original, floor)
    days = pd.Index(sorted(rows.day.unique()))
    draws = block_indices(days, settings)
    out = []
    def record(source, kind_of_effect, label, modified, floor_value=floor, active=None):
        diff = eval_loss(modified, floor_value, active=active) - clean
        out.append(dict(cohort=cohort, model=kind, source=source, method=kind_of_effect, variable=label,
                        **delta_record(rows.assign(crps=diff), days, draws)))

    for axis, (source, x, labels) in enumerate(zip(("Observation", "NWP"), (hs, fs), attributes[:2], strict=True)):
        if x is None or not labels:
            continue
        idx = 0 if axis == 0 else 2
        for variable in dict.fromkeys(v for _, v in labels):
            cols = [j for j, (_, v) in enumerate(labels) if v == variable]
            cols += [j + len(labels) for j in cols]
            changed = x.clone()
            changed[..., cols] = 0
            args = list(original)
            args[idx] = changed
            record(source, "Variable occlusion", variable, args)
        if x.ndim == 4:
            is_obs = axis == 0
            time_axis = 1 if is_obs else 2
            for start, end in ((0, 6), (6, 12), (12, 18), (18, 24)):
                changed = x.clone()
                if is_obs:
                    changed[:, start:end, ..., :2 * len(labels)] = 0
                else:
                    changed[:, :, start:end, :2 * len(labels)] = 0
                args = list(original)
                args[idx] = changed
                label = f"−{23-start} to −{24-end}h" if time_axis == 1 else f"+{start+1} to +{end}h"
                record(source, "Temporal occlusion", label, args)

        for s, station in enumerate(geo.station):
            changed = x.clone()
            if axis == 0:
                changed[:, :, s] = 0
                a = aux.clone()
                next_floor = floor
                if s == 0:
                    spatial = [i for i, (_, variable) in enumerate(labels) if variable == "spatial"]
                    changed[..., spatial + [i + len(labels) for i in spatial]] = 0
                    a[:, -1] = 0
                    next_floor = np.full(len(rows), np.nan)
                record(source, "Station weather occlusion", station, (changed, a, fs), next_floor)
            else:
                changed[:, s, ..., :2 * len(labels)] = 0
                if torch.equal(changed, x):
                    continue
                record(source, "Station weather occlusion", station, (hs, aux, changed))

    for s, station in enumerate(geo.station[1:], 1):
        active = torch.ones((len(rows), len(geo)), dtype=torch.bool)
        active[:, s] = False
        record("Graph", "Remove message (inference)", station, original, active=active)
        message_effect = eval_loss(original, floor, active=active) - clean
        for variable in ("temperature", "dew_point", "wind_speed", "wind_dir"):
            labels = attributes[0]
            cols = [j for j, (_, name_of_variable) in enumerate(labels) if name_of_variable == variable]
            if not cols:
                continue
            changed = hs.clone()
            changed[..., cols + [j + len(labels) for j in cols]] = 0
            args = (changed, aux, fs)
            interaction = eval_loss(args, floor, active=active) - eval_loss(args, floor) - message_effect
            out.append(dict(cohort=cohort, model=kind, source="Observation", method="Weather × graph message",
                            variable=variable, station=station,
                            **delta_record(rows.assign(crps=interaction), days, draws)))

    # Integrated gradients for median and q90–q10 of the raw quantile head.
    # Linear paths hold availability indicators, clocks, geometry, and the observed floor fixed.
    for source, x, labels, idx in (("Observation", hs, attributes[0], 0), ("NWP", fs, attributes[1], 2)):
        if x is None or not labels:
            continue
        width = len(labels)
        baseline = x.clone()
        baseline[..., :width] = 0
        step_count = 12
        for target in ("median", "q90−q10"):
            total = torch.zeros_like(x)
            for step in range(1, step_count + 1):
                point = (baseline + ((step - .5) / step_count) * (x - baseline)).requires_grad_()
                args = list(original)
                args[idx] = point
                quantiles = forward(model, kind, args)
                levels = settings["quantiles"]
                value = (quantiles[:, levels.index(.5)] if target == "median" else
                         quantiles[:, levels.index(.9)] - quantiles[:, levels.index(.1)])
                total += torch.autograd.grad(value.sum(), point)[0].detach()
            ig = ((x - baseline) * total * (scale / step_count)).abs().detach().numpy()[..., :width]
            for variable in dict.fromkeys(v for _, v in labels):
                cols = [i for i, (_, v) in enumerate(labels) if v == variable]
                for station_index, station in enumerate(geo.station):
                    by_station = ig[:, :, station_index] if source == "Observation" else ig[:, station_index]
                    by_row = by_station[..., cols].reshape(len(rows), -1).sum(axis=1)
                    out.append(dict(cohort=cohort, model=kind, source=source, method=f"Integrated gradients {target}",
                                    variable=variable, station=station, attribution=averages_by_day(rows, by_row),
                                    dates=len(days), issues=len(rows)))
    return pd.DataFrame(out)


def fit_graphs(frame, geo, edges, paths, fields, meta, specs, cohort, output, settings, graph):
    cache = output / f"{cohort}_graphs.joblib"
    if cache.exists():
        return load(cache)
    torch.set_num_threads(settings["threads"])
    graph = graph | {"epochs": 10, "training_stride": 2, "batch_size": 96}
    raw, labels = history_tensor(frame, geo, settings)
    train = training_ids(frame, np.flatnonzero(frame.split.eq("train")), graph["training_stride"])
    geometry = _geometry(geo, edges, list(geo.station))
    predictions, costs, attributions, validation_mass = {}, [], [], {}
    for kind in ("Static GNN", "Full GNN"):
        fitted = {}
        # A–H share one graph budget. F also receives two independently retrained spatial controls.
        for name in [*"ABCDEFGH", "F center observations", "F surrounding observations",
                     "+ Clouds", "+ Moisture", "+ Wind", "+ Solar radiation", "- Wind"]:
            if name not in specs and not name.startswith("F "):
                continue
            design = specs[name if name in specs else "F"]
            keep = {"F center observations": "center", "F surrounding observations": "neighbors"}.get(name, "all")
            key = design, keep
            if key in fitted:
                predictions[kind, name] = predictions[kind, fitted[key]]
                if kind == "Static GNN" and name in tuple("ABCDEFGH"):
                    validation_mass[name] = validation_mass[fitted[key]]
                continue
            inputs, attrs = graph_inputs(frame, raw, labels, paths, fields, meta, design, train, kind,
                                         nwp_spatial="spatial" in design.nwp, keep=keep,
                                         measurement_slack_f=settings["measurement_slack_f"])
            use_val = kind == "Static GNN" and name in tuple("ABCDEFGH")
            mass, model, center, scale, cost = fit_graph(frame, settings, inputs, attrs, geometry, kind, graph,
                                                        validation_predictions=use_val)
            if use_val:
                n_val = experiment_splits(frame)[2].sum()
                validation_mass[name], mass = mass[:n_val], mass[n_val:]
            predictions[kind, name] = mass
            fitted[key] = name
            costs.append(dict(cohort=cohort, model=kind, design=name, **cost))
            LOG.info("%s %s %s (%.1fs)", cohort, kind, name, cost["train_seconds"])
            # IFS F often aliases D because IFS adds no non-temperature field in this cohort.
            if design == specs["F"] and keep == "all":
                attributions.append(graph_attributions(frame, inputs, attrs, model, kind, center, scale,
                                                       settings, geo, cohort))
    result = predictions, pd.DataFrame(costs), pd.concat(attributions, ignore_index=True), validation_mass
    atomic(cache, lambda path: dump(result, path, compress=2))
    return result
