"""Shared threshold heads and normalized ordinal scoring objectives."""

from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from .features import CONSTRAINED

EPSILON = 1e-5


@dataclass
class BucketTarget:
    """Sparse bucket transitions at threshold boundaries for a differentiable bucket loss."""

    base: np.ndarray
    truth: np.ndarray
    below: np.ndarray
    above: np.ndarray
    listed: np.ndarray

    def take(self, ids):
        return BucketTarget(self.base[ids], self.truth[ids], self.below[ids], self.above[ids], self.listed[ids])


class FeatureScale:
    def fit(self, values):
        flat = values.reshape(-1, values.shape[-1])
        finite = np.isfinite(flat)
        filled = np.where(finite, flat, 0)
        self.center = filled.sum(axis=0, dtype=float) / finite.sum(axis=0).clip(1)
        self.spread = np.sqrt((np.where(finite, flat - self.center, 0)**2).mean(axis=0)).clip(.02)
        return self

    def transform(self, values):
        return np.nan_to_num((values - self.center) / self.spread, nan=0., posinf=0., neginf=0.).clip(-10, 10).astype("float32")


def _linear_fit(x, labels, baseline, alpha, weights, *, residual):
    def loss(coef):
        coef = coef.astype("float32")
        score = baseline + x @ coef[:-1] + coef[-1]
        error = (expit(score) - labels) * weights
        value = np.mean((np.logaddexp(0., score) - labels * score) * weights, dtype=float)
        penalized = coef if residual else np.r_[coef[:-1], 0.]
        gradient = np.r_[x.T @ error / len(x), error.mean()] + alpha * penalized
        return value + .5 * alpha * (penalized @ penalized), gradient.astype(float)

    with threadpool_limits(limits=3, user_api="blas"):
        result = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                          options={"maxiter": 80, "ftol": 1e-7})
    if not np.isfinite(result.fun):
        raise ValueError("Ordinal linear objective did not produce finite coefficients")
    return result.x


def _network(values, baseline, parameters, residual):
    import torch
    from torch.nn.functional import softplus

    w, b, output, bias = parameters
    latent = torch.tanh(values @ w + b)
    center = latent[:, latent.shape[1] // 2]
    if residual:
        adjustment = center @ output + bias
        # A positive slope preserves ordering of the fundamental logits.
        return baseline * torch.exp(adjustment[:, 1:2].clamp(-2., 2.)) + adjustment[:, :1]
    step = softplus(latent @ output[:, 0] + bias[0])
    level = center @ output[:, 1] + bias[1]
    return level[:, None] - torch.cumsum(step, dim=1)


def _bound(values, bounds):
    import torch

    return torch.maximum(torch.minimum(values, bounds[:, :1]), bounds[:, 1:])


def _neural_fit(x, target, baseline, rate, bounds, bucket, config):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    torch.set_num_threads(min(3, torch.get_num_threads()))
    rng = np.random.default_rng(config.seed)
    x, y, base, rate, bounds = map(lambda array: torch.from_numpy(array.astype("float32")),
                                   (x, target, baseline, rate, bounds))
    residual = config.kind == "monotone_residual"
    parameters = [torch.nn.Parameter(torch.from_numpy(a.astype("float32"))) for a in
                  (rng.normal(0, .10, (x.shape[-1], 16)), np.zeros(16), rng.normal(0, .015, (16, 2)),
                   np.zeros(2) if residual else np.array([-1., 6.]))]
    optimizer = torch.optim.AdamW(parameters, lr=.008, weight_decay=.01)
    crps_scale = max(float((rate - y).square().mean()), .005)
    if config.loss in ("bucket", "joint"):
        if bucket is None or not bucket.listed.any():
            raise ValueError("The joint scoring objective requires labeled contract ladders")
        bucket_scale = max(float(np.square(bucket.base - bucket.truth).sum(axis=1)[bucket.listed].mean()), .05)
        base_bucket, truth_bucket, below, above, listed = map(torch.from_numpy,
            (bucket.base, bucket.truth, bucket.below, bucket.above, bucket.listed))
    for _ in range(config.epochs):
        for ids in np.array_split(rng.permutation(len(target)), max(1, int(np.ceil(len(target) / 192)))):
            prediction = _network(x[ids], base[ids], parameters, residual)
            p = _bound(prediction.sigmoid(), bounds[ids])
            anchor = (p - rate[ids]).square().mean() / crps_scale
            crps = (p - y[ids]).square().mean() / crps_scale
            if config.loss == "bce":
                loss = binary_cross_entropy_with_logits(prediction, y[ids])
            elif config.loss == "brier":
                loss = crps
            else:
                change = p - rate[ids]
                aggregate = base_bucket[ids].scatter_add(1, below[ids], -change).scatter_add(1, above[ids], change)
                observed = listed[ids]
                bucket_loss = ((aggregate - truth_bucket[ids]).square().sum(axis=1) * observed).sum()
                loss = bucket_loss / observed.sum().clamp(min=1) / bucket_scale + config.crps_weight * crps
            loss = loss + config.alpha * anchor
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return tuple(parameter.detach().numpy().copy() for parameter in parameters)


@dataclass(frozen=True)
class HeadConfig:
    kind: str
    loss: str = "bce"
    alpha: float = .02
    crps_weight: float = 1.
    weighted: bool = False
    constraints: bool = True
    epochs: int = 12
    seed: int = 19


def _local_survival(design, ids):
    base = design.base[ids]
    active = design.active[ids]
    padded = np.pad(base, ((0, 0), (1, 1)), constant_values=(1., 0.))
    bounds = padded[np.arange(len(base))[:, None], np.column_stack([active[:, 0], active[:, -1] + 2])]
    return np.take_along_axis(base, active, axis=1), bounds


class OrdinalPricingHead:
    def __init__(self, config, *, omit=None):
        self.config = config
        self.omit = omit

    def fit(self, design, labels, ids, bucket=None):
        config = self.config
        values, self.names = design.select(self.omit)
        x = values[ids]
        y = labels[ids]
        local, bounds = _local_survival(design, ids)
        logits = logit(local.clip(EPSILON, 1 - EPSILON)).astype("float32")
        if config.kind == "tree":
            constraints = [CONSTRAINED.get(name, 0) for name in self.names] if config.constraints else None
            flat = x.reshape(-1, x.shape[-1])
            self.model = LGBMClassifier(n_estimators=95, learning_rate=.07, num_leaves=15, max_depth=5,
                                        min_child_samples=100, reg_lambda=4., max_bin=63, verbosity=-1,
                                        n_jobs=4, monotone_constraints=constraints, random_state=config.seed)
            self.model.fit(flat, y.ravel())
            return self
        self.scale = FeatureScale().fit(x)
        x = self.scale.transform(x)
        if config.kind in ("neural", "monotone_residual"):
            self.model = _neural_fit(x, y, logits, local, bounds, None if bucket is None else bucket.take(ids), config)
            return self
        if config.kind not in ("logistic", "residual"):
            raise ValueError(f"Unknown ordinal head: {config.kind}")
        residual = config.kind == "residual"
        weights = np.ones(y.shape, dtype="float32")
        if config.weighted:
            weights += 3 * (4 * local * (1 - local)).astype("float32")
            weights /= weights.mean()
        self.model = _linear_fit(x.reshape(-1, x.shape[-1]), y.ravel().astype("float32"),
                                 logits.ravel() if residual else np.zeros(y.size, dtype="float32"),
                                 config.alpha, weights.ravel(), residual=residual)
        return self

    def predict(self, design, ids=None):
        config = self.config
        values, names = design.select(self.omit)
        if names != self.names:
            raise ValueError("Ordinal prediction features differ from the fitted schema")
        if ids is None:
            ids = slice(None)
        x = values[ids]
        local, bounds = _local_survival(design, ids)
        if config.kind == "tree":
            p = self.model.booster_.predict(x.reshape(-1, x.shape[-1]), num_threads=4).reshape(local.shape)
        elif config.kind in ("neural", "monotone_residual"):
            import torch

            logits = logit(local.clip(EPSILON, 1 - EPSILON)).astype("float32")
            with torch.no_grad():
                p = _network(torch.from_numpy(self.scale.transform(x)), torch.from_numpy(logits),
                             tuple(map(torch.from_numpy, self.model)), config.kind == "monotone_residual").sigmoid().numpy()
            p = np.clip(p, bounds[:, 1:], bounds[:, :1])
        else:
            offset = logit(local.clip(EPSILON, 1 - EPSILON)) if config.kind == "residual" else 0.
            p = expit(offset + self.scale.transform(x) @ self.model[:-1] + self.model[-1])
        result = design.base[ids].copy()
        np.put_along_axis(result, design.active[ids], p, axis=1)
        return result

    def correction_attributions(self, design, ids):
        """TreeSHAP logit contributions, with the fundamental logit removed from the intercept."""
        values, _ = design.select(self.omit)
        if self.config.kind != "tree":
            raise ValueError("TreeSHAP is available for the LightGBM threshold head")
        x = values[ids]
        local, _ = _local_survival(design, ids)
        contributions = self.model.booster_.predict(x.reshape(-1, x.shape[-1]), pred_contrib=True, num_threads=4)
        contributions[:, -1] -= logit(local.clip(EPSILON, 1 - EPSILON)).ravel()
        return contributions.reshape(*x.shape[:2], x.shape[-1] + 1)
