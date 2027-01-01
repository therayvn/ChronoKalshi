"""Regularized offset likelihoods for an archived market probability ladder."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.tree import DecisionTreeRegressor
import torch
from torch import nn

from .empirical import preprocessor
from .settlement import normalize
from ..temperature import HIGH_COLUMNS


def offset_probabilities(market, update, feasible, *, dust=.001):
    if np.any(~feasible.any(axis=1)):
        raise ValueError("Every ladder requires a feasible bucket")
    prior = normalize(np.where(feasible, market, 0.) + dust * feasible / feasible.sum(axis=1, keepdims=True))
    logits = np.log(prior, out=np.full_like(prior, -np.inf), where=prior > 0)
    return softmax(np.where(feasible, logits + update, -np.inf), axis=1)


def contract_inputs(inputs, ids):
    rows, panel = inputs.rows.iloc[ids], inputs.contracts
    q = panel.quotes[ids]
    f = panel.aggregate(inputs.baselines["hrrr_lightgbm_high_hurdle"][ids], ids)
    centers = np.zeros_like(q)
    domain = np.zeros_like(q, dtype=bool)
    for g, loci in rows.reset_index(drop=True).groupby(panel.group[ids]):
        center = panel.listings[g][3]
        centers[loci.index, :len(center)] = center
        domain[loci.index, :len(center)] = True
    market_mean = (q * centers).sum(axis=1)
    fundamental_mean = (f * centers).sum(axis=1)
    variance = (f * (centers - fundamental_mean[:, None])**2).sum(axis=1)
    variance -= (q * (centers - market_mean[:, None])**2).sum(axis=1)
    weather = inputs.weather.iloc[ids]
    recent = weather[["KNYC__temp_change_60", "hrrr_revision", "high_transition", "observation_age"]].to_numpy()
    active = (centers - market_mean[:, None]) / 5
    lag = q - panel.lags[ids, :, 0]
    entropy = -(q * np.log(q.clip(1e-9))).sum(axis=1)
    shared = np.column_stack([fundamental_mean - market_mean, variance, entropy, weather.hour,
                              panel.audit.max_price_age.iloc[ids], panel.audit.mean_bid_ask_spread.iloc[ids]])
    full = np.concatenate([np.stack([active, q, f - q, np.log((f + .01) / (q + .01)), lag], axis=-1),
                           np.broadcast_to(np.column_stack([shared, recent])[:, None, :],
                                           (*q.shape, shared.shape[1] + recent.shape[1]))], axis=-1)
    # Interactions with the relative bucket temperature allow issue-level inputs
    # to modify the shape rather than add a common, cancelling logit.
    full = np.concatenate([full, full[..., 5:] * active[..., None]], axis=-1)
    latest = panel.audit.latest_price_at.iloc[ids].set_axis(rows.index)
    observed = rows.issue_at - pd.to_timedelta(rows.KNYC__temp_age, unit="m")
    newer = np.column_stack([observed.gt(latest), rows.hrrr_release.gt(latest),
                             rows[HIGH_COLUMNS[-1]].gt(latest), observed.gt(latest)])
    fresh = np.where(newer, recent, 0.)
    new = np.concatenate([np.stack([active, q, lag], axis=-1), active[..., None] * fresh[:, None, :]], axis=-1)
    return q, f, domain, full, new


def fit_temperature(q, valid, winner):
    log_prior = np.log(q.clip(1e-7))

    def objective(temperature):
        p = offset_probabilities(q, (1 / temperature - 1) * log_prior, valid)
        return -np.log(p[np.arange(len(p)), winner].clip(1e-12)).mean()

    return minimize_scalar(objective, bounds=(.6, 1.7), method="bounded").x


@dataclass
class Correction:
    kind: str
    scaler: object
    fitted: object

    @classmethod
    def fit(cls, x, q, valid, winner, kind, *, seed=19):
        scaler = preprocessor().fit(x[valid])
        a = np.zeros(x.shape, dtype=float)
        a[valid] = scaler.transform(x[valid])
        y = np.eye(q.shape[1])[winner]
        if kind == "linear":
            def objective(coef):
                p = offset_probabilities(q, a @ coef, valid)
                return (-np.log(p[np.arange(len(y)), winner].clip(1e-12)).mean() + .04 * (coef @ coef),
                        np.einsum("ij,ijk->k", p - y, a) / len(y) + .08 * coef)

            model = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B").x
        elif kind == "boost":
            model = []
            update = np.zeros_like(q)
            for iteration in range(40):
                residual = y - offset_probabilities(q, update, valid) - .07 * update
                tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=seed + iteration)
                tree.fit(a[valid], residual[valid])
                update[valid] += .2 * tree.predict(a[valid])
                model.append(tree)
        elif kind == "neural":
            torch.manual_seed(seed)
            torch.set_num_threads(2)
            model = nn.Sequential(nn.Linear(a.shape[-1], 16), nn.Tanh(), nn.Linear(16, 1))
            model[-1].weight.data.zero_()
            model[-1].bias.data.zero_()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.02)
            a = torch.tensor(a, dtype=torch.float32)
            p = offset_probabilities(q, 0., valid)
            log_q = torch.tensor(np.log(p, out=np.full_like(p, -np.inf), where=p > 0), dtype=torch.float32)
            labels = torch.tensor(winner, dtype=torch.long)
            for _ in range(22):
                for ids in torch.randperm(len(y)).split(256):
                    g = model(a[ids]).squeeze(-1)
                    loss = nn.functional.cross_entropy(log_q[ids] + g, labels[ids]) + .06 * g.square().mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
        else:
            raise ValueError(f"Unknown correction type {kind}")
        return cls(kind, scaler, model)

    def predict(self, x, q, valid):
        x = self.scaler.transform(x[valid])
        update = np.zeros_like(q, dtype=float)
        if self.kind == "linear":
            update[valid] = x @ self.fitted
        elif self.kind == "boost":
            update[valid] = .2 * np.stack([tree.predict(x) for tree in self.fitted]).sum(axis=0)
        else:
            with torch.no_grad():
                update[valid] = self.fitted(torch.tensor(x, dtype=torch.float32)).numpy().ravel()
        return offset_probabilities(q, update, valid)
