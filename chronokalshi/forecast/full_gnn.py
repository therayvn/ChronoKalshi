"""Full GNN training, checkpoint inference, and research controls."""

from copy import deepcopy
from dataclasses import asdict
import logging
import math
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..temperature import floor_argument
from ..store import atomic
from .data import NODE
from .distributions import constrain, quantile_samples, settlement_bins
from .full_gnn_nwp import HistoricalForecast, Schema, clock_features
from .gnn_explainability import AUX
from .neural import TemporalModel, _geometry

LOG = logging.getLogger(__name__)
VARIANTS = {
    "full_gnn": ("trajectory", 24, True),
    "full_gnn_12h": ("trajectory", 12, True),
    "full_gnn_6h": ("trajectory", 6, True),
    "full_gnn_nwp_only": ("trajectory", 24, False),
    "full_gnn_aggregated": ("summary", 24, True),
    "full_gnn_observation_only": ("none", 0, True),
    "full_gnn_aggregated_matched": ("matched", 24, True),
}
WIDTH = 24


class FutureEncoder(nn.Module):
    def __init__(self, fields):
        super().__init__()
        self.project = nn.Linear(fields, WIDTH)
        self.layers = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d)
                                    for d in (1, 2, 4, 8))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in self.layers)
        self.pool = nn.Linear(WIDTH, 1)

    def forward(self, future):
        b, s, h, f = future.shape
        x = self.project(future.reshape(b * s, h, f)).transpose(1, 2).contiguous()
        for conv, norm in zip(self.layers, self.norms):
            x = norm((x + torch.nn.functional.gelu(conv(x))).transpose(1, 2)).transpose(1, 2).contiguous()
        x = x.transpose(1, 2)
        weights = self.pool(x).softmax(dim=1)
        return (x * weights).sum(dim=1).reshape(b, s, WIDTH), weights.reshape(b, s, h)


class FullGNN(TemporalModel):
    def __init__(self, static, edges, levels, fields, mode, with_observations, summary_width=24,
                 observation_fields=2 * len(NODE)):
        super().__init__(observation_fields, len(static), static, edges, levels, "static",
                         future_fields=WIDTH if mode != "none" else 0)
        self.with_observations = with_observations
        if not with_observations:
            del self.temporal
            self.nodes = nn.Linear(WIDTH + static.shape[1], WIDTH)
        self.mode = mode
        if mode == "trajectory":
            self.future = FutureEncoder(fields)
        elif mode == "summary":
            self.future = nn.Sequential(nn.Linear(fields, WIDTH), nn.GELU())
        elif mode == "matched":
            self.future = nn.Sequential(nn.Linear(fields, summary_width), nn.GELU(),
                                        nn.Linear(summary_width, WIDTH), nn.GELU())

    def forward(self, history, aux, future, *, active=None, trace=False):
        temporal = None
        if self.mode == "trajectory":
            future, temporal = self.future(future)
        elif self.mode != "none":
            future = self.future(future)
        else:
            future = aux.new_empty((len(aux), len(self.static), 0))
        if self.with_observations:
            # The reused original graph supplies the causal encoder and geographic edge bias.
            # The station-removal mask is independent of observation availability.
            state = aux.new_ones((len(aux), len(self.static), 4))
            q, graph = super().forward(history, aux, future, state, active=active, trace=trace)
        else:
            encoded = self.nodes(torch.cat([future, self.static.expand(len(aux), -1, -1)], dim=-1))
            center = encoded[:, 0]
            logits = (self.node_score(encoded) * center.unsqueeze(1)).sum(-1) / math.sqrt(WIDTH)
            logits = logits + self.edge_score(self.edges).squeeze(-1)
            if active is not None:
                logits = logits.masked_fill(~active, -torch.inf)
            attention = logits.softmax(-1)
            combined = (encoded * attention.unsqueeze(-1)).sum(1)
            q = self.head(torch.cat([center, combined, aux], dim=-1))
            graph = {"attention": attention, "node_embedding": encoded}
        if trace:
            return q, {"temporal": temporal, "attention": graph["attention"],
                       "node_embedding": graph["node_embedding"]}
        return q


def _moments(block, axis):
    finite = np.isfinite(block)
    count = finite.sum(axis=axis)
    total = np.where(finite, block, 0).sum(axis=axis, dtype="float64")
    square = np.square(np.where(finite, block, 0)).sum(axis=axis, dtype="float64")
    return total, square, count


def _stats(total, square, count):
    denominator = np.maximum(count, 1)
    mean = total / denominator
    scale = np.sqrt(np.maximum(square / denominator - mean**2, .01))
    return mean.astype("float32"), scale.astype("float32"), count


def _normalize(x, stats, *, mask=False):
    mean, scale, count = stats
    present = np.isfinite(x) & (count > 0)
    values = np.where(present, np.clip((x - mean) / scale, -12, 12), 0).astype("float32")
    return np.concatenate([values, present], axis=-1) if mask else values


def settlement_mass(q, observed, settings):
    draws = quantile_samples(q, np.asarray(settings["quantiles"]), settings["samples"])
    draws = constrain(draws, observed, settings["target"], settings["measurement_slack_f"])
    low, high = settings["outcome_min"], settings["outcome_max"]
    bins = settlement_bins(draws, low, high) - low + 1
    mass = np.zeros((len(q), high - low + 3), dtype=np.float32)
    np.add.at(mass, (np.arange(len(q))[:, None], bins), 1.)
    mass /= draws.shape[1]
    return draws, mass


def _summary(values, inside, schema):
    """Modelwise summaries of the same weather, both across the window and inside settlement."""
    fields = schema.fields
    names = ("temperature_2m", "wind_u_10m", "wind_v_10m", "wind_speed_10m", "surface_pressure")
    diff_fields = [fields.index(name) for name in names if name in fields]
    maximum_fields = [fields.index(name) for name in ("temperature_2m", "temperature_850hPa") if name in fields]
    energy = [fields.index(name) for name in ("shortwave_radiation", "direct_radiation", "precipitation")
              if name in fields]
    parts = []
    for block in (values, np.where(inside[:, None, :, None, None], values, np.nan)):
        seen = np.isfinite(block)
        count = seen.sum(axis=2)
        changes = block[..., diff_fields].transpose(0, 1, 3, 4, 2).copy()
        seen_changes = np.isfinite(changes)
        first = seen_changes.argmax(axis=-1, keepdims=True)
        last = block.shape[2] - 1 - seen_changes[..., ::-1].argmax(axis=-1, keepdims=True)
        difference = (np.take_along_axis(changes, last, axis=-1) -
                      np.take_along_axis(changes, first, axis=-1))[..., 0]
        maximum = np.where(seen[..., maximum_fields], block[..., maximum_fields], -np.inf).max(axis=2)
        maximum[~np.isfinite(maximum)] = np.nan
        energy_scale = np.array([1. if fields[k] == "precipitation" else .0036 for k in energy], dtype="float32")
        total = np.nansum(block, axis=2)
        mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
        parts.extend((mean, maximum, difference,
                      np.where(count[..., energy], total[..., energy] * energy_scale, np.nan),
                      np.where(count, count / block.shape[2], np.nan)))
    return np.concatenate(parts, axis=-1).astype("float32").reshape(*values.shape[:2], -1)


class Inputs:
    """Take the same causal history and five forecast features for training and inference."""

    def __init__(self, frame, provider, settings):
        self.frame, self.provider = frame, provider
        self.history = np.stack(frame.history).reshape(-1, settings["context_steps"],
                                                       len(provider.schema.stations), len(NODE))
        self.aux = frame[list(AUX)].to_numpy(dtype="float32")

    def batches(self, ids, size):
        for first in range(0, len(ids), size):
            yield ids[first:first + size]


class Features:
    def __init__(self, inputs, mode, hours, with_observations, *, fit_ids=None, stats=None):
        self.inputs = inputs
        self.mode, self.hours, self.with_observations = mode, hours, with_observations
        self.stats = stats if stats is not None else self._fit(fit_ids)
        self.history = (_normalize(inputs.history, self.stats["history"], mask=True)
                        if with_observations else None)
        aux = inputs.aux.copy()
        if not with_observations:
            aux[:, -1] = np.nan
        self.aux = _normalize(aux, self.stats["aux"])
        self.summary = None
        self.grid = None
        if mode == "trajectory":
            count = self.stats["weather"][2].reshape(-1)
            self.keep = np.flatnonzero(count > 0)
            self.age_trained = self.stats["age"] > 0
            if isinstance(inputs.provider, HistoricalForecast):
                grid = inputs.provider.grid
                shape = (*grid.shape[:2], 2 * len(self.keep))
                self.grid = np.empty(shape, dtype="float32")
                for ids in inputs.batches(np.arange(len(grid)), 512):
                    self.grid[ids] = self._weather_features(grid[ids])
                valid, *_ = clock_features(inputs.frame, hours)
                self.positions = inputs.provider.positions(valid)
        elif mode in ("summary", "matched"):
            self.keep = np.flatnonzero(self.stats["weather"][2] > 0)

    def _weather_features(self, values):
        shape = values.shape[:-2]
        flat = values.reshape(*shape, -1)[..., self.keep]
        return _normalize(flat, tuple(x.reshape(-1)[self.keep] for x in self.stats["weather"]), mask=True)

    def _fit(self, ids):
        history = self.inputs.history
        provider = self.inputs.provider
        result = {}
        if self.with_observations:
            # Accumulate in batches to bound peak RAM on a multi-year hourly calendar.
            result["history"] = self._accumulate((_moments(history[b], (0, 1, 2))
                                                   for b in self.inputs.batches(ids, 512)))
        aux = self.inputs.aux[ids].copy()
        if not self.with_observations:
            aux[:, -1] = np.nan
        result["aux"] = _stats(*_moments(aux, 0))
        if self.mode == "none":
            return result
        if self.mode == "trajectory" and isinstance(provider, HistoricalForecast):
            valid, *_ = clock_features(self.inputs.frame.iloc[ids], self.hours)
            weight = np.bincount(provider.positions(valid).ravel(), minlength=len(provider.clock))

            def moments():
                for b in self.inputs.batches(np.flatnonzero(weight), 512):
                    block = provider.grid[b]
                    finite = np.isfinite(block)
                    clean = np.where(finite, block, 0)
                    w = weight[b, None, None, None]
                    yield ((clean * w).sum(axis=(0, 1)), (clean**2 * w).sum(axis=(0, 1)),
                           (finite * w).sum(axis=(0, 1)))

            result["weather"] = self._accumulate(moments())
            result["age"] = np.zeros(len(provider.schema.models), dtype=int)
        else:
            age = np.zeros(len(provider.schema.models), dtype=int)

            def moments():
                for b in self.inputs.batches(ids, 128):
                    path = provider.get(self.inputs.frame.iloc[b], self.hours)
                    if self.mode == "trajectory":
                        age[:] += np.isfinite(path.initialization_age).sum(axis=0)
                        yield _moments(path.values, (0, 1, 2))
                    else:
                        yield _moments(_summary(path.values, path.settlement_day, provider.schema), (0, 1))

            result["weather"] = self._accumulate(moments())
            result["age"] = age
        return result

    @staticmethod
    def _accumulate(moments):
        total, square, count = next(moments)
        for a, b, c in moments:
            total += a
            square += b
            count += c
        return _stats(total, square, count)

    def warm_summary(self, ids):
        if self.mode in ("summary", "matched"):
            self.summary = np.zeros((len(self.inputs.frame), len(self.inputs.provider.schema.stations),
                                     2 * len(self.keep)), dtype="float32")
            for b in self.inputs.batches(ids, 128):
                self.summary[b] = self._summary_batch(b)

    def _summary_batch(self, ids):
        provider = self.inputs.provider
        path = provider.get(self.inputs.frame.iloc[ids], self.hours)
        raw = _summary(path.values, path.settlement_day, provider.schema)[..., self.keep]
        stats = tuple(x[self.keep] for x in self.stats["weather"])
        return _normalize(raw, stats, mask=True)

    def batch(self, ids, *, override=None):
        provider = self.inputs.provider
        future = None
        if self.mode == "trajectory":
            rows = self.inputs.frame.iloc[ids]
            _, relative, local, inside = clock_features(rows, self.hours)
            if override is not None:
                weather, ages = self._weather_features(override.values), override.initialization_age
            elif self.grid is not None:
                weather = self.grid[self.positions[ids]].transpose(0, 2, 1, 3)
                ages = np.full((len(ids), len(provider.schema.models)), np.nan, dtype="float32")
            else:
                path = provider.get(rows, self.hours)
                weather, ages = self._weather_features(path.values), path.initialization_age
            age_known = np.isfinite(ages) & self.age_trained
            age_data = np.concatenate([np.where(age_known, ages / 36, 0), age_known], axis=-1)
            phase = local * (2 * np.pi / 24)
            clock = [relative / 24, np.sin(phase), np.cos(phase), inside]
            if provider.source == "ifs_hres_single_runs":
                clock.append(np.nan_to_num((relative + ages[:, :1]) / 48))
            time = np.concatenate([np.stack(clock, -1),
                                   np.broadcast_to(age_data[:, None], (*relative.shape, age_data.shape[-1]))], axis=-1)
            time = np.broadcast_to(time[:, None], (*weather.shape[:-1], time.shape[-1]))
            future = np.concatenate([weather, time], axis=-1, dtype="float32")
        elif self.mode != "none":
            future = self.summary[ids] if self.summary is not None else self._summary_batch(ids)
        return (None if self.history is None else torch.from_numpy(self.history[ids]),
                torch.from_numpy(self.aux[ids]), None if future is None else torch.from_numpy(future))


def training_ids(frame, ids, stride):
    if stride <= 0:
        raise ValueError("Training issuance stride must be positive")
    if stride == 1:
        return ids
    import pandas as pd

    rows = frame.iloc[ids]
    day = pd.DatetimeIndex(rows.day).as_unit("ns").asi8 // pd.Timedelta(days=1).value
    ordinal = rows.groupby("day", sort=False).cumcount().to_numpy()
    return ids[(ordinal + day) % stride == 0]


def fit(name, inputs, geo, edges, train, validation, held, settings, output, config, *, resume=False,
        shared_features=None):
    path = output / f"{name}.pt" if output is not None else None
    if resume and path is not None and path.is_file():
        return load(path, inputs)
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    started = perf_counter()
    mode, hours, with_obs = VARIANTS[name]
    train_ids = training_ids(inputs.frame, np.flatnonzero(train), config["training_stride"])
    val_ids = np.flatnonzero(validation)
    features = shared_features
    if features is None:
        features = Features(inputs, mode, hours, with_obs, fit_ids=train_ids)
    if mode != "none" and not features.stats["weather"][2].any():
        raise ValueError(f"No eligible NWP training values for {name}; check provider coverage and publication times")
    if features.summary is None:
        features.warm_summary(np.union1d(train_ids, held))
    static, edge = _geometry(geo, edges, list(inputs.provider.schema.stations))
    f = features.batch(train_ids[:1])[2]
    fields = 0 if f is None else f.shape[-1]
    width = WIDTH
    if mode == "matched":
        trajectory = output / "full_gnn.pt" if output is not None else None
        if trajectory is None or not trajectory.is_file():
            raise ValueError("Train full_gnn before the capacity-matched summary control")
        base_params = torch.load(trajectory, weights_only=False, map_location="cpu")["training"]["parameters"]
        fixed = sum(p.numel() for p in FullGNN(static, edge, len(settings["quantiles"]), 0, "none", True).parameters())
        fixed += WIDTH**2 + WIDTH
        width = max(1, round((base_params - fixed) / (fields + WIDTH + 1)))
    architecture = dict(static=static, edges=edge, levels=len(settings["quantiles"]), fields=fields,
                        mode=mode, with_observations=with_obs, summary_width=width)
    model = FullGNN(**architecture)
    actual = inputs.frame.actual.to_numpy(dtype="float32")
    center, scale = float(actual[train_ids].mean()), max(float(actual[train_ids].std()), 1.)
    targets = torch.from_numpy((actual - center) / scale)
    levels = torch.tensor(settings["quantiles"], dtype=torch.float32)
    optimize = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
    best, best_loss, best_epoch = None, float("inf"), 0
    prep_seconds = perf_counter() - started
    started = perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for ids in inputs.batches(rng.permutation(train_ids), config["batch_size"]):
            optimize.zero_grad(set_to_none=True)
            q = model(*features.batch(ids))
            error = targets[ids, None] - q
            torch.maximum(error * levels, error * (levels - 1)).mean().backward()
            optimize.step()
        model.eval()
        with torch.inference_mode():
            val = []
            for ids in inputs.batches(val_ids, config["batch_size"]):
                q = model(*features.batch(ids))
                observed = floor_argument(inputs.frame, settings["target"], settings["measurement_slack_f"])[ids] if with_obs else np.full(len(ids), np.nan)
                _, mass = settlement_mass(q.numpy() * scale + center, observed, settings)
                threshold = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 1)
                val.append(((mass.cumsum(axis=1)[:, :-1] - (actual[ids, None] <= threshold)) ** 2).sum(axis=1))
        loss = float(np.concatenate(val).mean())
        LOG.info("%s epoch %d validation CRPS %.4f (%.1fs)", name, epoch, loss, perf_counter() - started)
        if loss < best_loss:
            best, best_loss, best_epoch = deepcopy(model.state_dict()), loss, epoch
        if epoch - best_epoch >= config["patience"]:
            break
    if best is None:
        raise RuntimeError(f"No finite validation loss for {name}")
    training = dict(model=name, train_days=inputs.frame.day.iloc[train_ids].nunique(), train_rows=len(train_ids),
                    validation_rows=len(val_ids), epoch=best_epoch, epochs_run=epoch, validation_crps=best_loss,
                    preprocessing_seconds=prep_seconds, train_seconds=perf_counter() - started,
                    parameters=sum(p.numel() for p in model.parameters()), artifact=str(path) if path else None)
    saved = dict(state=best, architecture=architecture, stats=features.stats, hours=hours, center=center, scale=scale,
                 schema=asdict(inputs.provider.schema), source=inputs.provider.source if mode != "none" else None,
                 bias=inputs.provider.bias if mode != "none" else None,
                 settings=settings, training=training, node_fields=NODE, aux_fields=AUX)
    if path is not None:
        atomic(path, lambda stage: torch.save(saved, stage))
    model.load_state_dict(best)
    return model.eval(), features, saved


def load(path, inputs):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    if Schema(**saved["schema"]) != inputs.provider.schema or saved["node_fields"] != NODE or saved["aux_fields"] != AUX:
        raise ValueError("Checkpoint input schema differs from the inference schema")
    architecture = saved["architecture"]
    model = FullGNN(**architecture)
    model.load_state_dict(saved["state"])
    features = Features(inputs, architecture["mode"], saved["hours"], architecture["with_observations"],
                        stats=saved["stats"])
    return model.eval(), features, saved


@torch.inference_mode()
def predict(model, features, saved, ids, *, batch_size=128, trace=False):
    q, traces = [], {}
    for b in features.inputs.batches(np.asarray(ids), batch_size):
        result = model(*features.batch(b), trace=trace)
        if trace:
            result, batch_trace = result
            for key, value in batch_trace.items():
                if value is not None:
                    traces.setdefault(key, []).append(value.numpy())
        q.append(result.numpy() * saved["scale"] + saved["center"])
    quantiles = np.concatenate(q)
    observed = floor_argument(features.inputs.frame, settings["target"], settings["measurement_slack_f"])[ids]
    if not model.with_observations:
        observed = np.full(len(ids), np.nan)
    draws, mass = settlement_mass(quantiles, observed, saved["settings"])
    return quantiles, draws, mass, {key: np.concatenate(value) for key, value in traces.items()}

