"""Reuse the Static and Full GNN encoders with matched quantile objectives."""

from copy import deepcopy
from dataclasses import asdict
import logging

import numpy as np
import pandas as pd
import torch

from ..store import atomic
from . import full_gnn
from .deterministic_features import static_nodes
from .deterministic_models import attribution_ids
from .neural import TemporalModel, _geometry
from .remaining_upside import calibrate, from_quantiles, targets
from .remaining_upside_features import NODE_EXTRA, TIME_EXTRA

LOG = logging.getLogger(__name__)


class GraphInputs:
    def __init__(self, frame, provider, sources, settings):
        self.frame, self.sources, self.settings = frame, sources, settings
        self.original = full_gnn.Inputs(frame, provider, settings)
        stations = provider.schema.stations
        node = np.stack([frame[[f"{station}__{key}" for key in NODE_EXTRA]].to_numpy(dtype="float32")
                         for station in stations], axis=1)
        clocks = frame[list(TIME_EXTRA)].to_numpy(dtype="float32")
        time = np.broadcast_to(clocks[:, None, :], (*node.shape[:2], clocks.shape[1]))
        self.context = np.concatenate([node, time], axis=-1)
        # The legacy static tensor uses a common field schema at every station.
        # Point-only NWP paths exist exclusively at KNYC and belong to the tree inputs.
        central_paths = [key for key in frame if "__KNYC_remain_" in key and not key.endswith(
            ("temperature_high", "temperature_peak_hours", "rise_from_latest", "rise_from_high"))]
        self.station_future = static_nodes(frame.drop(columns=central_paths), sources, stations, len(sources) == 3)

    def prepare(self, kind, fit_ids, use_ids, batch_size, stats=None):
        return GraphFeatures(self, kind, fit_ids, use_ids, batch_size, stats)


class GraphFeatures:
    def __init__(self, inputs, kind, fit_ids, use_ids, batch_size, stats):
        self.inputs, self.kind = inputs, kind
        self.original = inputs.original
        mode = "trajectory" if kind == "full_gnn" else "none"
        self.base = full_gnn.Features(self.original, mode, 24 if mode == "trajectory" else 0, True,
                                      fit_ids=fit_ids, stats=None if stats is None else stats["base"])
        if kind == "static_gnn":
            context = np.concatenate([inputs.station_future, inputs.context], axis=-1)
        else:
            context = inputs.context
        context_stats = (full_gnn._stats(*full_gnn._moments(context[fit_ids], (0, 1)))
                         if stats is None else stats["context"])
        self.stats = {"base": self.base.stats, "context": context_stats}
        self.context = full_gnn._normalize(context, context_stats, mask=True)
        self.weather = None
        if kind == "full_gnn":
            self.positions = np.full(len(inputs.frame), -1, dtype=int)
            self.positions[use_ids] = np.arange(len(use_ids))
            for ids in self.original.batches(use_ids, batch_size):
                weather = self.base.batch(ids)[2].numpy()
                if self.weather is None:
                    self.weather = np.empty((len(use_ids), *weather.shape[1:]), dtype="float16")
                self.weather[self.positions[ids]] = weather

    def batch(self, ids, *, zero_station=None):
        history = self.base.history[ids]
        aux = self.base.aux[ids]
        nodes = self.context[ids]
        if self.kind == "full_gnn":
            positions = self.positions[ids]
            if (positions < 0).any():
                raise ValueError("Graph inference requested rows outside the prepared input")
            path = self.weather[positions].astype("float32")
            extra = np.broadcast_to(nodes[:, :, None], (*path.shape[:3], nodes.shape[-1]))
            future = np.concatenate([path, extra], axis=-1)
        else:
            future = nodes
        if zero_station is not None:
            history[:, :, zero_station] = 0
            future[:, zero_station] = 0
        args = (torch.from_numpy(history), torch.from_numpy(aux), torch.from_numpy(future))
        if self.kind == "static_gnn":
            available = np.isfinite(self.original.history[ids, -1, :, 0])
            state = np.zeros((*available.shape, 4), dtype="float32")
            state[..., 3] = available
            args += (torch.from_numpy(state),)
        return args

    def architecture(self, geo, edges, example):
        stations = self.original.provider.schema.stations
        static, edge = _geometry(geo, edges, list(stations))
        fields = self.batch(example)[2].shape[-1]
        levels = len(self.inputs.settings["quantiles"])
        if self.kind == "static_gnn":
            return dict(fields=2 * len(full_gnn.NODE), stations=len(stations), static=static, edges=edge,
                        levels=levels, graph="static", future_fields=fields)
        return dict(static=static, edges=edge, levels=levels, fields=fields,
                    mode="trajectory", with_observations=True)


def make_model(kind, architecture):
    return (TemporalModel if kind == "static_gnn" else full_gnn.FullGNN)(**architecture)


def fit(features, geo, edges, train, selection, objective, config, path):
    inputs, kind = features.inputs, features.kind
    frame, sources, settings = inputs.frame, inputs.sources, inputs.settings
    schema = asdict(features.original.provider.schema)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["schema"] != schema:
            raise ValueError(f"Graph input schema differs from {path}")
        model = make_model(kind, saved["architecture"])
        model.load_state_dict(saved["state"])
        return model.eval(), saved
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    y = targets(frame, objective, sources)
    center, scale = y[train].mean(), max(y[train].std(), 1.)
    truth = torch.as_tensor((y - center) / scale, dtype=torch.float32)
    levels = torch.tensor(settings["quantiles"], dtype=torch.float32)
    architecture = features.architecture(geo, edges, train[:1])
    model = make_model(kind, architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
    size = config["batch_size"]
    support = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 1)
    best, best_loss, best_epoch = None, np.inf, 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for ids in features.original.batches(rng.permutation(train), size):
            optimizer.zero_grad(set_to_none=True)
            q = model(*features.batch(ids))
            if kind == "static_gnn":
                q = q[0]
            error = truth[ids, None] - q
            torch.maximum(error * levels, error * (levels - 1)).mean().backward()
            optimizer.step()
        model.eval()
        validation = []
        with torch.inference_mode():
            for ids in features.original.batches(selection, size):
                q = model(*features.batch(ids))
                if kind == "static_gnn":
                    q = q[0]
                rows = frame.iloc[ids]
                mass = from_quantiles(q.numpy() * scale + center, rows, objective, sources, settings).mass(settings)
                validation.extend(((mass.cumsum(axis=1)[:, :-1] -
                                    (rows.actual.to_numpy()[:, None] <= support)) ** 2).sum(axis=1))
        cost = float(np.mean(validation))
        LOG.info("%s %s epoch %d selection CRPS %.4f", kind, objective, epoch, cost)
        if cost < best_loss:
            best, best_loss, best_epoch = deepcopy(model.state_dict()), cost, epoch
        if epoch - best_epoch >= config["patience"]:
            break
    if best is None:
        raise RuntimeError(f"No finite validation CRPS for {kind} {objective}")
    saved = dict(state=best, architecture=architecture, stats=features.stats, schema=schema,
                 center=center, scale=scale, objective=objective, architecture_name=kind,
                 settings=settings, sources=sources, epoch=best_epoch, selection_crps=best_loss,
                 feature_names={"station": NODE_EXTRA, "temporal": TIME_EXTRA})
    atomic(path, lambda stage: torch.save(saved, stage))
    model.load_state_dict(best)
    return model.eval(), saved


@torch.inference_mode()
def raw_quantiles(model, features, saved, ids, size, *, trace=False, zero_station=None):
    estimates, attention = [], []
    for batch in features.original.batches(ids, size):
        args = features.batch(batch, zero_station=zero_station)
        result = model(*args, trace=trace)
        if trace:
            result, weights = result
            attention.append(weights["attention"].numpy())
        elif features.kind == "static_gnn":
            result = result[0]
        estimates.append(result.numpy() * saved["scale"] + saved["center"])
    return np.concatenate(estimates), np.concatenate(attention) if trace else None


def predict(model, features, saved, ids, size):
    q, _ = raw_quantiles(model, features, saved, ids, size)
    return from_quantiles(q, features.inputs.frame.iloc[ids], saved["objective"],
                          saved["sources"], saved["settings"])


def predict_checkpoint(path, frame, provider, *, batch_size=96):
    """Replay a saved graph on rows with the prepared observation and NWP schema."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["schema"] != asdict(provider.schema):
        raise ValueError("Graph input schema differs from the checkpoint")
    kind = saved["architecture_name"]
    inputs = GraphInputs(frame, provider, tuple(saved["sources"]), saved["settings"])
    ids = np.arange(len(frame))
    features = inputs.prepare(kind, None, ids, batch_size, saved["stats"])
    model = make_model(kind, saved["architecture"])
    model.load_state_dict(saved["state"])
    if "calibration" not in saved:
        raise ValueError("This checkpoint has not completed probability calibration")
    return calibrate(predict(model.eval(), features, saved, ids, batch_size), frame, saved["calibration"])


def explanations(model, features, saved, ids, size, name):
    settings = saved["settings"]
    frame = features.inputs.frame
    sample = attribution_ids(frame, ids, settings)
    if not len(sample):
        return pd.DataFrame()
    q, weights = raw_quantiles(model, features, saved, sample, size, trace=True)
    rows = frame.iloc[sample][["day", "issue_at", "hour", "regime"]]
    median = int(np.argmin(np.abs(np.asarray(settings["quantiles"]) - .5)))
    result = []
    for j, station in enumerate(features.original.provider.schema.stations):
        changed, _ = raw_quantiles(model, features, saved, sample, size, zero_station=j)
        result.append(rows.assign(model=name, station=station, attention=weights[:, j],
                                  median_change=changed[:, median] - q[:, median]))
    return pd.concat(result, ignore_index=True)
