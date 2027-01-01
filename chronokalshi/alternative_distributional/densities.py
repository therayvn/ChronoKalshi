"""Distributional boosting, small mixtures, and one-dimensional conditional flows."""

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import ndtr, owens_t, softmax, stdtr
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor
import torch
from torch import nn

from .empirical import preprocessor


POSITIVE = {"gamma", "lognormal", "negative_binomial", "truncated_student"}


def parametric_cdf(family, parameters, points):
    a, b = parameters[..., 0], parameters[..., 1]
    scale = np.exp(b.clip(-1.5, 3.5))
    if family == "gaussian":
        return ndtr((points - a) / scale)
    if family == "student":
        return stdtr(3, (points - a) / scale)
    if family == "skewnormal":
        z = (points - a) / scale
        return (ndtr(z) - 2 * owens_t(z, parameters[..., 2].clip(-6, 6))).clip(0, 1)
    if family == "skewstudent":
        # Two-piece Student t, scaled separately below and above its mode.
        ratio = np.exp(parameters[..., 2].clip(-1.5, 1.5))
        z = (points - a) / scale
        left_weight = 1 / (1 + ratio**2)
        return np.where(z < 0, 2 * left_weight * stdtr(4, z * ratio),
                        1 - 2 * (1 - left_weight) * stdtr(4, -z / ratio))
    if family == "truncated_student":
        lower = stdtr(4, (.5 - a) / scale)
        return ((stdtr(4, (points - a) / scale) - lower) / np.maximum(1 - lower, 1e-12)).clip(0, 1)
    positive_mean = np.exp(a.clip(-2, 4.5))
    if family == "gamma":
        return stats.gamma.cdf(points - .5, scale, scale=positive_mean / scale)
    if family == "lognormal":
        return stats.lognorm.cdf(points - .5, scale, scale=positive_mean)
    if family == "negative_binomial":
        return stats.nbinom.cdf(np.floor(points - 1), scale, scale / (scale + positive_mean))
    raise ValueError(f"Unknown density {family}")


@dataclass
class DistributionBoost:
    """Stagewise interval-NLL functional gradient boosting for every parameter."""

    family: str
    scaler: object
    initial: np.ndarray
    stages: list
    rate: float

    @classmethod
    def fit(cls, x, y, family, *, rounds=26, rate=.16, seed=19):
        scaler = preprocessor().fit(x)
        x = scaler.transform(x)
        location = np.mean(y)
        if family in ("gamma", "lognormal", "negative_binomial"):
            location = np.log(max(np.mean(y) - .5, .25))
        initial = [location, np.log(np.std(y).clip(.4, 8))]
        if family in ("skewnormal", "skewstudent"):
            initial.append(.15)
        initial = np.asarray(initial)
        parameters = np.tile(initial, (len(x), 1))
        stages = []

        def loss(p):
            probability = parametric_cdf(family, p, y + .5) - parametric_cdf(family, p, y - .5)
            return -np.log(probability.clip(1e-10))

        for stage in range(rounds):
            updates = []
            for col, direction in enumerate(np.eye(len(initial)) * .008):
                grad = (loss(parameters + direction) - loss(parameters - direction)) / .016
                tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=70, random_state=seed + stage)
                tree.fit(x, -grad.clip(-6, 6))
                updates.append(tree)
            parameters += rate * np.column_stack([tree.predict(x) for tree in updates])
            stages.append(updates)
        return cls(family, scaler, initial, stages, rate)

    def parameters(self, x):
        x = self.scaler.transform(x)
        p = np.tile(self.initial, (len(x), 1))
        for stage in self.stages:
            p += self.rate * np.column_stack([tree.predict(x) for tree in stage])
        return p

    def predict(self, x, anchor, settlement):
        p = self.parameters(x)
        return settlement.from_cdf(parametric_cdf(self.family, p[:, None, :],
                                                  settlement.edges - anchor[:, None]))


def rational_quadratic(inputs, widths, heights, derivatives, bound=5.):
    """Monotonic spline from settlement coordinate to logistic base coordinate."""
    xs = torch.nn.functional.pad(widths.cumsum(dim=-1), (1, 0)) - bound
    ys = torch.nn.functional.pad(heights.cumsum(dim=-1), (1, 0)) - bound
    inside = (inputs > -bound) & (inputs < bound)
    index = (inputs.contiguous().unsqueeze(-1) >= xs[:, None, 1:-1]).sum(dim=-1)
    x, y = xs.gather(1, index), ys.gather(1, index)
    w, h = widths.gather(1, index), heights.gather(1, index)
    dl, dr = derivatives.gather(1, index), derivatives.gather(1, index + 1)
    t = ((inputs - x) / w).clamp(0, 1)
    slope = h / w
    product = t * (1 - t)
    mapped = y + h * (slope * t.square() + dl * product) / (slope + (dl + dr - 2 * slope) * product)
    return torch.where(inside, mapped, inputs)


class SmallDensity(nn.Module):
    def __init__(self, n_features, kind, components=2, positive=False):
        super().__init__()
        self.kind, self.components, self.positive = kind, components, positive
        self.bins = 6
        outputs = self.bins * 3 + 1 if kind == "flow" else 3 * components
        self.network = nn.Sequential(nn.Linear(n_features, 24), nn.SiLU(), nn.Linear(24, outputs))

    def components_cdf(self, raw, points):
        loc, spread, logits = raw.chunk(3, dim=1)
        z = (points[:, :, None] - loc[:, None, :]) / (.22 + nn.functional.softplus(spread[:, None, :]))
        if self.kind == "student_mixture":
            u = z / np.sqrt(3)
            component = .5 + (torch.atan(u) + u / (1 + u.square())) / np.pi
        else:
            component = torch.special.ndtr(z)
        weight = logits.softmax(dim=1)
        return component, weight

    def cdf(self, raw, points):
        if self.kind == "flow":
            loc, log_scale = raw[:, [0]], raw[:, [1]]
            width, height, derivative = raw[:, 2:].split((self.bins, self.bins, self.bins - 1), dim=1)
            width = .08 + (10 - .08 * self.bins) * width.softmax(dim=1)
            height = .08 + (10 - .08 * self.bins) * height.softmax(dim=1)
            derivative = nn.functional.pad(.05 + nn.functional.softplus(derivative), (1, 1), value=1.)
            z = (points - loc) / (.3 + nn.functional.softplus(log_scale))
            return torch.sigmoid(rational_quadratic(z, width, height, derivative))
        component, weight = self.components_cdf(raw, points)
        return (component * weight[:, None, :]).sum(dim=-1)

    def forward(self, x, points):
        raw = self.network(x)
        cdf = self.cdf(raw, points)
        if self.positive:
            lower = self.cdf(raw, torch.full_like(points[:, :1], .5))
            cdf = ((cdf - lower) / (1 - lower).clamp_min(1e-9)).clamp(0, 1)
        return cdf, raw


@dataclass
class NeuralDensity:
    scaler: object
    model: SmallDensity

    @classmethod
    def fit(cls, x, target, kind, *, seed=19, components=2, positive=False, epochs=36):
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        scaler = preprocessor().fit(x)
        features = torch.as_tensor(scaler.transform(x), dtype=torch.float32)
        y = torch.as_tensor(target, dtype=torch.float32)
        thresholds = torch.stack((y - .5, y + .5), dim=1)
        model = SmallDensity(features.shape[1], kind, components, positive)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.009, weight_decay=.012)
        for _ in range(epochs):
            for ids in torch.randperm(len(y)).split(256):
                cdf, raw = model(features[ids], thresholds[ids])
                loss = -(cdf[:, 1] - cdf[:, 0]).clamp_min(1e-8).log().mean()
                if kind != "flow":
                    logits = raw[:, -components:]
                    loss = loss - .008 * logits.log_softmax(dim=1).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
        return cls(scaler, model.eval())

    @torch.no_grad()
    def predict(self, x, anchor, settlement):
        features = torch.as_tensor(self.scaler.transform(x), dtype=torch.float32)
        cdfs, weights = [], []
        for start in range(0, len(x), 256):
            end = min(start + 256, len(x))
            points = torch.as_tensor(settlement.edges - anchor[start:end, None], dtype=torch.float32)
            cdf, raw = self.model(features[start:end], points)
            cdfs.append(cdf.numpy().astype(float))
            if self.model.kind != "flow":
                weights.append(raw[:, -self.model.components:].softmax(dim=1).numpy())
        cdf = np.maximum.accumulate(np.vstack(cdfs).clip(0, 1), axis=1)
        return settlement.from_cdf(cdf), np.vstack(weights) if weights else None


@dataclass
class GatedExperts:
    """Shallow boosted softmax gate fitted on later, out-of-sample expert PMFs."""

    experts: list
    scaler: object
    stages: list

    @classmethod
    def fit(cls, x, target, anchor, first, last, settlement):
        scaler = preprocessor().fit(x.iloc[first])
        weather = scaler.transform(x)
        groups = KMeans(n_clusters=3, n_init=5, random_state=19).fit_predict(weather[first])
        experts = [DistributionBoost.fit(x.iloc[first[groups == group]],
                                         target[first[groups == group]] - anchor[first[groups == group]], "gaussian",
                                         rounds=20) for group in range(3)]
        at = target[last].astype(int) - settlement.grid[0]
        probability = np.column_stack([
            expert.predict(x.iloc[last], anchor[last], settlement)[np.arange(len(last)), at] for expert in experts])
        logits = np.zeros_like(probability)
        stages = []
        for _ in range(36):
            current = softmax(logits, axis=1)
            responsibility = current * probability
            responsibility /= responsibility.sum(axis=1, keepdims=True).clip(1e-10)
            step = responsibility - current - .04 * logits
            update = [DecisionTreeRegressor(max_depth=2, min_samples_leaf=85, random_state=i).fit(
                weather[last], step[:, i]) for i in range(len(experts))]
            logits += .25 * np.column_stack([tree.predict(weather[last]) for tree in update])
            stages.append(update)
        return cls(experts, scaler, stages)

    def predict(self, x, anchor, settlement):
        weather = self.scaler.transform(x)
        logits = sum(.25 * np.column_stack([tree.predict(weather) for tree in stage]) for stage in self.stages)
        weights = softmax(logits, axis=1)
        pmfs = np.stack([expert.predict(x, anchor, settlement) for expert in self.experts], axis=1)
        return (pmfs * weights[:, :, None]).sum(axis=1), weights
