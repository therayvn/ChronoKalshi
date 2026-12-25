"""Integer temperature PMFs, settlement calibration, and market residual heads."""

import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from xgboost import Booster, DMatrix, train as xgb_train

from ..store import atomic
from .clock_blend import SmoothClockBlend, pool_pair
from .neural import TemporalModel, _geometry, _scaled

LOG = logging.getLogger(__name__)
EPS = 1e-8
XGB_PMF = "XGBoost PMF"
GNN_PMF = "Static GNN PMF"
PMF = "Crazy 8 PMF"
SETTLEMENT = "Crazy 8 Settlement"
MARKET = "Crazy 8 Market"
MARKET_PLUS = "Crazy 8 Market+"
WEATHER_PLUS = "Weather-only completion"
SIMPLE = "Kalshi + PMF blend"
CONSTANT = "PMF constant blend"


def integer_bin(values):
    """Round to the nearest integer Fahrenheit with half-degree ties upward."""
    return np.floor(np.asarray(values, dtype=float) + .5)


def feasible_grid(support, observed, slack):
    """Published station samples and official CLINYC extremes can differ by measurement precision."""
    observed = np.asarray(observed)
    minimum = np.where(np.isfinite(observed), integer_bin(observed - slack), support[0])
    if (minimum > support[-1]).any():
        raise ValueError("Observed daily maximum exceeds the integer temperature support")
    return support[None, :] >= minimum[:, None]


def normalize(mass, mask=None, *, fallback=False):
    mass = np.asarray(mass, dtype="float32")
    if not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("Probability mass must be finite and nonnegative")
    if mask is not None:
        mass = np.where(mask, mass, 0)
    totals = mass.sum(axis=-1, keepdims=True)
    if (totals <= 0).any():
        if not fallback or mask is None or not np.asarray(mask).any(axis=-1).all():
            raise ValueError("No probability remains on the feasible support")
        mass = np.where(totals > 0, mass, mask)
        totals = mass.sum(axis=-1, keepdims=True)
    return mass / totals


@dataclass
class Buckets:
    """An ordered, padded partition for each date, with a single bucket index per integer."""

    index: np.ndarray
    low: np.ndarray
    high: np.ndarray
    centers: np.ndarray
    count: np.ndarray

    @classmethod
    def for_rows(cls, listings, group_ids, width, support):
        index = np.zeros((len(group_ids), len(support)), dtype="int16")
        low = np.full((len(group_ids), width), np.nan, dtype="float32")
        high, centers = low.copy(), low.copy()
        count = np.zeros(len(group_ids), dtype=int)
        for gid, (membership, left, right, middle, _) in enumerate(listings):
            ids = group_ids == gid
            k = len(left)
            index[ids] = membership.argmax(axis=1)
            low[ids, :k], high[ids, :k], centers[ids, :k] = left, right, middle
            count[ids] = k
        return cls(index, low, high, centers, count)

    def aggregate(self, mass, ids):
        output = np.zeros((len(ids), self.low.shape[1]), dtype="float32")
        np.add.at(output, (np.arange(len(ids))[:, None], self.index[ids]), mass)
        return output

    def allocate(self, probability, prior, ids):
        """Retain the prior's within-bucket shape under corrected bucket totals."""
        bucket_total = self.aggregate(prior, ids)
        rows = np.arange(len(ids))[:, None]
        mapping = self.index[ids]
        divisor = bucket_total[rows, mapping]
        if (np.where(bucket_total > 0, 0, probability) > 1e-7).any():
            raise ValueError("A corrected bucket has mass but no feasible integer prior")
        return normalize(probability[rows, mapping] * prior / np.where(divisor > 0, divisor, 1))

    def market_prior(self, probability, support, ids, method):
        """Three transparent finite-tail assumptions for integer-level market scoring."""
        lo, hi = self.low[ids], self.high[ids]
        centers = self.centers[ids]
        valid = np.arange(probability.shape[1])[None, :] < self.count[ids, None]
        mapping = self.index[ids]
        if method == "midpoint":
            distribution = np.maximum(1 - np.abs(support[None, :, None] - centers[:, None, :]), 0)
            distribution = np.nan_to_num(distribution)
            return normalize((distribution * probability[:, None, :]).sum(axis=2))
        if method not in ("uniform", "wide_tails"):
            raise ValueError(f"Unknown market temperature allocation: {method}")
        left_tail, right_tail = np.isneginf(lo), np.isposinf(hi)
        scale = 3 if method == "wide_tails" else 1
        left_width = 2 * (hi[left_tail] - centers[left_tail]) + 1
        right_width = 2 * (centers[right_tail] - lo[right_tail]) + 1
        lo[left_tail] = hi[left_tail] - scale * left_width + 1
        hi[right_tail] = lo[right_tail] + scale * right_width - 1
        rows = np.arange(len(ids))[:, None]
        mask = (support >= lo[rows, mapping]) & (support <= hi[rows, mapping]) & valid[rows, mapping]
        return self.allocate(probability, mask.astype("float32"), ids)


def mixture(xgb, gnn, hour):
    return pool_pair(xgb, gnn, SmoothClockBlend().gnn_weight(hour)).astype("float32")


def fit_weather(x, graph, target, feasible, fit, predict, settings, output, feature_names):
    """Train both categorical components on the fold's eligible weather labels."""
    if len(np.unique(target[fit])) < 2 or not len(predict):
        raise ValueError("Two observed temperature classes and forecast rows are required")
    rng = np.random.default_rng(settings["seed"])
    sampled = rng.choice(fit, size=max(2, int(len(fit) * .52)), replace=False)
    classes = np.unique(target[fit])
    # Every observed class appears in training, even when the regular sample misses a rare value.
    absent = np.setdiff1d(classes, target[sampled])
    sampled = np.r_[sampled, [fit[np.flatnonzero(target[fit] == c)[0]] for c in absent]].astype(int)
    booster = xgb_train(dict(objective="multi:softprob", num_class=len(classes), tree_method="hist",
                             max_depth=4, eta=.14, max_bin=48, nthread=settings["threads"],
                             subsample=.9, colsample_bytree=.8, seed=settings["seed"]),
                        DMatrix(x[sampled], label=np.searchsorted(classes, target[sampled]),
                                nthread=settings["threads"]), num_boost_round=settings["tree_rounds"])
    mass = np.full((len(predict), feasible.shape[1]), EPS, dtype="float32")
    mass[:, classes] = booster.inplace_predict(x[predict], strict_shape=True)
    xgb = normalize(mass, feasible[predict])
    atomic(output / "xgboost.ubj", lambda path: path.write_bytes(booster.save_raw(raw_format="ubj")))
    np.savez_compressed(output / "xgboost_design.npz", classes=classes, feature_names=np.asarray(feature_names, dtype=str))
    LOG.info("Trained XGBoost PMF on %s rows", len(sampled))

    torch.manual_seed(settings["seed"])
    history, aux, future, state, geo, edges, stations = graph
    graph_fit = rng.choice(fit, size=max(2, int(len(fit) * .45)), replace=False)
    used = np.unique(np.r_[graph_fit, predict])
    selected = np.isin(used, graph_fit)
    raw_history, raw_future = history[used], future[used]
    scaled_history, h_mean, h_scale = _scaled(raw_history, selected, (0, 1, 2))
    scaled_aux, a_mean, a_scale = _scaled(aux[used], selected, 0)
    scaled_future, f_mean, f_scale = _scaled(raw_future, selected, (0, 1))
    static, edge = _geometry(geo, edges, stations)
    inputs = [torch.from_numpy(array) for array in (
        np.concatenate([scaled_history, np.isfinite(raw_history)], axis=-1), scaled_aux,
        np.concatenate([scaled_future, np.isfinite(raw_future)], axis=-1), state[used])]
    architecture = dict(fields=inputs[0].shape[-1], stations=len(stations), static=static, edges=edge,
                        levels=feasible.shape[1], graph="static", future_fields=inputs[2].shape[-1])
    model = TemporalModel(**architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.002)
    possible = torch.from_numpy(feasible[used])
    outcome = torch.from_numpy(target[used])
    batch_size = settings["batch_size"]
    for _ in range(settings["graph_epochs"]):
        for batch in np.array_split(rng.permutation(np.flatnonzero(selected)), int(np.ceil(selected.sum() / batch_size))):
            optimizer.zero_grad()
            logits, _ = model(*(array[batch] for array in inputs))
            loss = F.cross_entropy(logits.masked_fill(~possible[batch], -torch.inf), outcome[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    prediction, embeddings = [], []
    with torch.inference_mode():
        for batch in np.array_split(np.searchsorted(used, predict), int(np.ceil(len(predict) / batch_size))):
            logits, trace = model(*(array[batch] for array in inputs), trace=True)
            prediction.append(logits.masked_fill(~possible[batch], -torch.inf).softmax(-1).numpy())
            embeddings.append(torch.cat([trace["center_embedding"], trace["spatial_embedding"]], dim=1).numpy())
    atomic(output / "static_gnn.pt", lambda path: torch.save(dict(
        architecture=architecture, state=model.state_dict(), history_stats=(h_mean, h_scale),
        aux_stats=(a_mean, a_scale), future_stats=(f_mean, f_scale), station_ids=stations), path))
    LOG.info("Trained static GNN PMF on %s rows", len(graph_fit))
    return xgb, np.concatenate(prediction), np.concatenate(embeddings)


def replay_weather(x, graph, feasible, predict, output, feature_names):
    """Predict extra issue keys with the saved, fold-specific categorical weights."""
    booster = Booster(model_file=output / "xgboost.ubj")
    with np.load(output / "xgboost_design.npz") as design:
        if not np.array_equal(design["feature_names"], feature_names):
            raise ValueError("The XGBoost feature order differs from its saved training order")
        mass = np.full((len(predict), feasible.shape[1]), EPS, dtype="float32")
        mass[:, design["classes"]] = booster.inplace_predict(x[predict], strict_shape=True)
    xgb = normalize(mass, feasible[predict])
    saved = torch.load(output / "static_gnn.pt", map_location="cpu", weights_only=False)
    model = TemporalModel(**saved["architecture"])
    model.load_state_dict(saved["state"])
    model.eval()
    history, aux, future, state, _, _, stations = graph
    if list(stations) != list(saved["station_ids"]):
        raise ValueError("The station order differs from the saved GNN training order")

    def scale(raw, statistics, *, include_mask=False):
        mean, std = saved[statistics]
        values = np.nan_to_num(np.clip((raw - mean) / std, -12, 12)).astype("float32")
        return torch.from_numpy(np.concatenate([values, np.isfinite(raw)], axis=-1) if include_mask else values)

    with torch.inference_mode():
        logits, trace = model(scale(history[predict], "history_stats", include_mask=True),
                              scale(aux[predict], "aux_stats"),
                              scale(future[predict], "future_stats", include_mask=True),
                              torch.from_numpy(state[predict]), trace=True)
        gnn = logits.masked_fill(~torch.from_numpy(feasible[predict]), -torch.inf).softmax(-1).numpy()
        embeddings = torch.cat([trace["center_embedding"], trace["spatial_embedding"]], dim=1).numpy()
    return xgb, gnn, embeddings


class SettlementCalibration(nn.Module):
    """A smooth log-PMF adjustment trained with four proper scoring rules."""

    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(3, 4))

    def forward(self, mass, feasible, hour):
        support = torch.arange(mass.shape[1], dtype=mass.dtype)
        mean = mass @ support
        centered = support - mean[:, None]
        std = (mass * centered.square()).sum(1).clamp_min(1).sqrt()
        z = (centered / std[:, None]).clamp(-5, 5)
        t = (hour / 24).clamp(-1, 1.1)
        time = torch.stack([torch.ones_like(t), t, t.square()], dim=1)
        shift, spread, skew, temperature = (time @ self.coefficients).T
        logits = mass.clamp_min(EPS).log() * temperature.clamp(-1.5, 1.5).exp()[:, None]
        logits = logits + shift[:, None] * z + spread[:, None] * z.square() + skew[:, None] * z.tanh()
        return logits.masked_fill(~feasible, -torch.inf).softmax(-1)


def settlement_losses(p, target, index, winner, width):
    row = torch.arange(len(p))
    projected = torch.zeros((len(p), width), dtype=p.dtype).scatter_add_(1, index, p)
    observed = F.one_hot(winner, width)
    return torch.stack([
        -p[row, target].clamp_min(EPS).log(),
        (p.cumsum(1)[:, :-1] - (torch.arange(p.shape[1] - 1) >= target[:, None]).to(p.dtype)).square().sum(1),
        (projected - observed).square().sum(1),
        -projected[row, winner].clamp_min(EPS).log(),
    ], dim=1)


def fit_settlement(mass, feasible, hour, target, buckets, winner, fit, validation, candidates):
    tensors = [torch.as_tensor(array) for array in (mass, feasible, hour, target, buckets.index.astype("int64"), winner)]

    def loss_for(model, ids):
        p, possible, time, y, index, bucket_y = (array[ids] for array in tensors)
        return settlement_losses(model(p, possible, time), y, index, bucket_y, buckets.low.shape[1]).mean(0)

    best = None
    for weights in candidates:
        model = SettlementCalibration()
        optimizer = torch.optim.LBFGS(model.parameters(), max_iter=34, line_search_fn="strong_wolfe")
        weight = torch.tensor(weights, dtype=torch.float32)

        def closure():
            optimizer.zero_grad()
            loss = loss_for(model, fit) @ weight + .03 * model.coefficients.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.inference_mode():
            metrics = loss_for(model, validation).numpy()
            score = float(metrics @ np.array([0., .08, 1., .20]))
        if best is None or score < best[0]:
            best = (score, model, list(weights), metrics.tolist())
    return best[1:]


def moments(p, support):
    mean = (p * support).sum(axis=1)
    centered = support - mean[:, None]
    variance = (p * centered**2).sum(axis=1)
    skew = (p * centered**3).sum(axis=1) / np.maximum(variance, EPS)**1.5
    entropy = -(p * np.log(np.maximum(p, EPS))).sum(axis=1)
    return np.column_stack([mean, variance, entropy, skew]).astype("float32")


def standardize(x, fit):
    x = np.asarray(x, dtype="float32")
    selected = x[fit]
    count = np.maximum(np.isfinite(selected).sum(axis=0), 1).astype("float32")
    means = np.nan_to_num(np.nansum(selected, axis=0) / count)
    centered = x - means
    scales = np.maximum(np.sqrt(np.nansum((selected - means)**2, axis=0) / count), .01)
    missing = ~np.isfinite(x)
    return np.concatenate([np.nan_to_num(np.clip(centered / scales, -8, 8)), missing], axis=-1), means, scales


class MarketCorrection(nn.Module):
    """A shared bucket scorer with a masked, floored market logit offset."""

    def __init__(self, fields, hidden=16):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(fields, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, features, prior, possible, floor):
        correction = self.scorer(features).squeeze(-1)
        mean = (correction * possible).sum(1, keepdim=True) / possible.sum(1, keepdim=True)
        correction = (correction - mean).masked_fill(~possible, 0)
        logits = prior.clamp_min(floor).log() + correction
        return logits.masked_fill(~possible, -torch.inf).softmax(-1), correction


def complete_distribution(mass, atom, q):
    """Splice a Bernoulli completion head onto a strictly-above conditional PMF."""
    grid = np.arange(mass.shape[1])
    known = atom >= 0
    above = grid >= np.where(known, atom + 1, 0)[:, None]
    can_increase = above.any(axis=1)
    conditional = np.zeros_like(mass)
    conditional[can_increase] = normalize(mass[can_increase], above[can_increase], fallback=True)
    q = np.where(known, np.where(can_increase, q, 1.), 0.)
    output = conditional * (1 - q[:, None])
    output[np.flatnonzero(known), atom[known]] = q[known]
    return normalize(output)
