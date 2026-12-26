"""Chronologically fitted market transitions and settlement-prior corrections."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import SplineTransformer
from xgboost import XGBRegressor, XGBClassifier

from . import HORIZONS

CONTEXT = ["hour_sin", "hour_cos", "day_sin", "day_cos", "bucket_center", "bucket_lower_tail",
           "bucket_upper_tail", "scheduled_close_minutes", "expected_settlement_minutes"]
MARKET = ["p_market", "reference", "spread", "quote_age", "trade_age", "open_interest", "volume_15",
          "trade_imbalance", "price_coverage", "market_price_sum", "market_mean", "market_variance",
          "market_entropy", "market_relative_price", "history_volatility_30", "market_acceleration",
          *[f"history_change_{h}" for h in (5, 15, 30, 60, 120)]]
FEATURE_GROUPS = ("market", "fundamentals", "crazy8", "forecasts", "stations", "all")


def feature_names(frame, group):
    inputs = list(CONTEXT)
    if group != "fundamentals":
        inputs.extend(MARKET)
    if group in ("crazy8", "forecasts", "all", "fundamentals"):
        sources = ("crazy8",) if group == "crazy8" else ("crazy8", "gnn", "xgb", "crazy8_direct")
        for name in sources:
            inputs.extend((f"p_{name}", f"{name}_uncertainty"))
            if group != "fundamentals":
                inputs.append(f"{name}_disagreement")
    if group in ("stations", "all", "fundamentals"):
        inputs.extend(sorted(col for col in frame if col.startswith("wx_")))
    if group in ("forecasts", "all", "fundamentals"):
        inputs.extend(sorted(col for col in frame if col.startswith("nwp_")))
    return [col for col in inputs if col in frame and frame[col].notna().any()]


def design(frame, columns):
    return frame.reindex(columns=columns).to_numpy(dtype="float32", na_value=np.nan)


def grouped_softmax(prior, residual, block):
    """Evaluate a conditional logit over an ordered, possibly ragged partition."""
    logit = np.full(len(prior), -np.inf)
    active = prior > 0
    logit[active] = np.log(prior[active]) + residual[active]
    length = np.diff(np.r_[block, len(prior)])
    shift = np.repeat(np.maximum.reduceat(logit, block), length)
    mass = np.exp(logit - shift)
    return mass / np.repeat(np.add.reduceat(mass, block), length)


def groups(frame):
    markers = frame.bucket.to_numpy() == 0
    if len(markers) and not markers[0]:
        raise ValueError("Each settlement distribution must start at bucket zero")
    return np.flatnonzero(markers)


def date_weights(frame):
    count = frame.groupby("day", sort=False).day.transform("size").to_numpy()
    return 1 / count


class Correction:
    """Multinomial market-offset regression with shrinking feature effects."""

    def __init__(self, group, method, config):
        self.group, self.method, self.config = group, method, config
        self.columns = []
        self.coefficient = self.model = None

    def prior(self, frame):
        if self.group == "fundamentals":
            possible = frame.possible.to_numpy(float)
            totals = np.add.reduceat(possible, groups(frame))
            return possible / np.repeat(totals, np.diff(np.r_[groups(frame), len(frame)]))
        return frame.p_market.to_numpy(float)

    def fit(self, frame):
        if frame.day.nunique() < self.config["min_train_days"]:
            return self
        if self.method == "neural" and frame.day.nunique() < self.config["neural_min_days"]:
            return self
        self.columns = feature_names(frame, self.group)
        raw = design(frame, self.columns)
        p = self.prior(frame)
        y = frame.win.to_numpy(float)
        block = groups(frame)
        # Equal total weight per day regardless of number of evaluation times.
        weights = frame.day.map((1 / frame.loc[frame.bucket.eq(0), "day"].value_counts())).to_numpy(copy=True)
        weights /= weights[block].sum()
        penalty = self.config["residual_penalty"]
        if self.method == "lightgbm":
            from lightgbm import LGBMRegressor

            def objective(label, raw_prediction):
                corrected = grouped_softmax(p, raw_prediction, block)
                normalized = weights * len(y)
                gradient = (corrected - label + penalty * raw_prediction) * normalized
                hessian = (corrected * (1 - corrected) + penalty) * normalized
                return gradient, hessian

            self.model = LGBMRegressor(objective=objective, n_estimators=self.config["trees"],
                                       max_depth=3, num_leaves=7, min_child_samples=200,
                                       learning_rate=.04, reg_lambda=12, verbosity=-1,
                                       n_jobs=self.config["threads"], random_state=self.config["seed"])
            self.model.fit(raw, y)
            return self
        x = self.transform(raw, fit=True)
        if self.method == "neural":
            # With the usual archive this branch is gated off before optimization.
            import torch

            with torch.random.fork_rng():
                torch.manual_seed(self.config["seed"])
                self.model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 12),
                                                torch.nn.Tanh(), torch.nn.Linear(12, 1))
            width = np.diff(np.r_[block, len(y)]).max()
            ids = block[:, None] + np.arange(width)
            mask = ids < np.r_[block[1:], len(y)][:, None]
            ids = np.where(mask, ids, 0)
            tx = torch.tensor(x[ids], dtype=torch.float32)
            prior = torch.tensor(np.log(np.maximum(p[ids], 1e-25)), dtype=torch.float32)
            prior[~torch.from_numpy(mask & (p[ids] > 0))] = -torch.inf
            outcome = torch.tensor(y[ids].argmax(axis=1))
            importance = torch.tensor(weights[block], dtype=torch.float32)
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=.01, weight_decay=penalty)
            for _ in range(30):
                optimizer.zero_grad()
                residual = self.model(tx).squeeze(-1)
                loss = torch.nn.functional.cross_entropy(prior + residual, outcome, reduction="none")
                (loss @ importance + penalty * residual.square().mean()).backward()
                optimizer.step()
            return self

        def objective(coefficient):
            q = grouped_softmax(p, x @ coefficient, block)
            loss = -weights[y == 1] @ np.log(q[y == 1].clip(1e-15)) + penalty * (coefficient @ coefficient) / 2
            gradient = x.T @ ((q - y) * weights) + penalty * coefficient
            return loss, gradient

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": 60, "ftol": 1e-9})
        if not np.isfinite(result.fun):
            raise ValueError("Conditional calibration failed")
        self.coefficient = result.x
        return self

    def transform(self, x, fit=False):
        missing = ~np.isfinite(x)
        if fit:
            self.imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(x)
            imputed = self.imputer.transform(x)
            self.center = imputed.mean(axis=0)
            self.scale = np.maximum(imputed.std(axis=0), 1e-4)
            if self.method == "gam":
                self.splines = SplineTransformer(n_knots=4, degree=2, include_bias=False)
                self.splines.fit(((imputed - self.center) / self.scale).clip(-6, 6))
        normalized = ((self.imputer.transform(x) - self.center) / self.scale).clip(-6, 6)
        if self.method == "gam":
            normalized = self.splines.transform(normalized)
        return np.column_stack([normalized, missing])

    @property
    def fitted(self):
        return self.coefficient is not None or self.model is not None

    def predict(self, frame):
        p = self.prior(frame)
        if not self.fitted:
            return p
        x = design(frame, self.columns)
        if self.method == "lightgbm":
            scores = self.model.booster_.predict(x, num_threads=self.config["threads"])
        elif self.method == "neural":
            import torch

            with torch.inference_mode():
                scores = self.model(torch.tensor(self.transform(x), dtype=torch.float32)).numpy().ravel()
        else:
            scores = self.transform(x) @ self.coefficient
        # A conservative bound also covers regimes outside the fitting support.
        return grouped_softmax(p, scores.clip(-.75, .75), groups(frame))


@dataclass
class TransitionForecast:
    mark: np.ndarray
    spread: np.ndarray
    available: np.ndarray
    volume: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


class Transitions:
    """XGBoost conditional means and a dated residual bank for joint scenarios."""

    def __init__(self, group, config):
        self.group, self.config = group, config
        self.heads, self.donors = {}, {}
        self.donor_index = {}

    def fit(self, train, residual_dates):
        self.columns = feature_names(train, self.group)
        x, weights = design(train, self.columns), date_weights(train)
        ref = train.reference.to_numpy(float)
        for h in HORIZONS:
            mark = train[f"y_mark_{h}"].to_numpy(float)
            liquid = train[f"y_liquid_{h}"].to_numpy(float)
            spread = (train[f"y_ask_{h}"] - train[f"y_bid_{h}"]).to_numpy(float)
            volume = np.log1p(train[f"y_volume_{h}"].to_numpy(float))
            targets = {"mark": mark - ref, "spread": spread, "available": liquid, "volume": volume}
            for field, y in targets.items():
                known = np.isfinite(y)
                if train.loc[known, "day"].nunique() < self.config["min_train_days"]:
                    continue
                settings = dict(n_estimators=self.config["trees"], max_depth=3, learning_rate=.07,
                                min_child_weight=12, reg_lambda=5., n_jobs=self.config["threads"],
                                random_state=self.config["seed"], tree_method="hist")
                if field == "available":
                    if np.unique(y[known]).size < 2:
                        continue
                    model = XGBClassifier(**settings)
                else:
                    model = XGBRegressor(**settings)
                w = weights[known]
                model.fit(x[known], y[known], sample_weight=w / w.mean())
                self.heads[h, field] = model
            if (h, "mark") not in self.heads or residual_dates.empty:
                continue
            pred = self.predict(residual_dates, h)
            observed = residual_dates[f"y_mark_{h}"].to_numpy(float)
            future_bid = residual_dates[f"y_bid_{h}"].to_numpy(float)
            future_ask = residual_dates[f"y_ask_{h}"].to_numpy(float)
            actual_quote_mid = (future_bid + future_ask) / 2
            errors = pd.DataFrame(dict(
                day=residual_dates.day, decision_at=residual_dates.decision_at,
                bucket=residual_dates.bucket, hour=residual_dates.hour,
                market_entropy=residual_dates.market_entropy,
                mid=np.where(np.isfinite(actual_quote_mid), actual_quote_mid, observed) - pred.mark,
                mark_error=observed - pred.mark,
                spread=future_ask - future_bid - pred.spread,
                liquid=residual_dates[f"y_liquid_{h}"].to_numpy(float),
            ))
            errors["width"] = errors.groupby(["day", "decision_at"]).bucket.transform("size")
            errors = errors.loc[errors.liquid.notna()].reset_index(drop=True)
            self.donors[h] = errors
            for width, block in errors.groupby("width", sort=False):
                values = block[["mid", "spread", "liquid"]].to_numpy(float).reshape(-1, width, 3)
                regime = block[["hour", "market_entropy"]].to_numpy(float)[::width]
                self.donor_index[h, width] = (regime, values)
        return self

    def predict(self, frame, horizon):
        x = design(frame, self.columns)
        ref = frame.reference.fillna(frame.p_market).to_numpy(float)
        base_spread = frame.spread.fillna(.05).to_numpy(float)
        base_volume = frame.volume_15.fillna(0).to_numpy(float)
        default = dict(mark=np.zeros(len(frame)), spread=base_spread,
                       available=frame.exec_bid.notna().to_numpy(float), volume=np.log1p(base_volume))
        for field, fallback in default.items():
            model = self.heads.get((horizon, field))
            if model is not None:
                default[field] = (model.predict_proba(x)[:, 1] if field == "available"
                                  else model.predict(x))
        mid = np.clip(ref + default["mark"], 0, 1)
        spread = np.clip(default["spread"], 0, 1)
        bank = self.donors.get(horizon)
        quantiles = (bank.mark_error.quantile([.1, .9]).to_numpy() if bank is not None else
                     np.array([np.nan, np.nan]))
        return TransitionForecast(mid, spread, default["available"], np.expm1(default["volume"]).clip(min=0),
                                  np.clip(mid + quantiles[0], 0, 1), np.clip(mid + quantiles[1], 0, 1))

    def scenarios(self, predictions, index, frame, horizon, rng):
        """Draw whole bucket residual blocks and use a common availability rank."""
        rows = predictions[horizon]
        width = len(frame)
        donor = self.donor_index.get((horizon, width))
        if donor is None or len(donor[0]) < self.config["minimum_regime_donors"]:
            return None
        regime, blocks = donor
        distance = abs(regime[:, 0] - frame.hour.iloc[0]) / 4
        distance += abs(regime[:, 1] - frame.market_entropy.iloc[0])
        nearest = np.argsort(distance)[:max(40, self.config["minimum_regime_donors"])]
        offsets = blocks[rng.choice(nearest, self.config["scenarios"], replace=True)]
        mark = np.clip(rows.mark[index] + np.nan_to_num(offsets[:, :, 0]), 0, 1)
        spread = np.clip(rows.spread[index] + np.nan_to_num(offsets[:, :, 1]), 0, 1)
        # Gaussian copula ranks driven by whole-block quote availability and
        # common noise preserve positive dependence while calibrating marginals.
        ranks = (1 - offsets[:, :, 2]) + rng.random((len(offsets), width))
        ranks = (np.argsort(np.argsort(ranks, axis=0), axis=0) + .5) / len(ranks)
        eligible = ranks <= rows.available[index]
        return np.clip(mark - spread / 2, 0, 1), np.clip(mark + spread / 2, 0, 1), eligible
