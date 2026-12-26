"""Settlement and markout baselines with a shared prediction contract."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from . import HORIZONS

CALIBRATION = ("market_probability", "price", "hour_sin", "hour_cos", "expected_settlement_minutes",
               "scheduled_close_minutes", "market_variance", "market_entropy")
MARKET = (*CALIBRATION, "last_trade", "midpoint", "spread", "volume_15", "open_interest",
          "trade_imbalance", "quote_age", "trade_age", "market_mean", "market_relative_price",
          "market_price_sum", "market_skew", "distribution_coverage", "quote_source_flag", "bucket_center",
          "bucket_lower_tail", "bucket_upper_tail", "day_sin", "day_cos")
Q = np.array([.1, .5, .9], dtype=np.float32)


@dataclass
class Forecast:
    """Rows align with one (timestamp, bucket) table. Markouts are YES dollar changes."""
    probability: np.ndarray
    mean: np.ndarray
    quantiles: np.ndarray | None = None
    positive_after_cost: np.ndarray | None = None
    uncertainty: np.ndarray | None = None
    volatility: np.ndarray | None = None
    liquidity: np.ndarray | None = None

    def with_costs(self, cost):
        if self.quantiles is None:
            return self
        self.quantiles.sort(axis=-1)
        lower, median, upper = np.moveaxis(self.quantiles, -1, 0)
        cost = np.asarray(cost).reshape(-1, 1)
        # Interpolate the fitted quantile CDF, with linear tails bounded by the binary price range.
        cdf_left = .1 * np.clip((cost + 1) / np.maximum(lower + 1, 1e-6), 0, 1)
        cdf_middle = .1 + .4 * np.clip((cost - lower) / np.maximum(median - lower, 1e-6), 0, 1)
        cdf_upper = .5 + .4 * np.clip((cost - median) / np.maximum(upper - median, 1e-6), 0, 1)
        cdf_right = .9 + .1 * np.clip((cost - upper) / np.maximum(1 - upper, 1e-6), 0, 1)
        self.positive_after_cost = 1 - np.select([cost <= lower, cost <= median, cost <= upper],
                                                 [cdf_left, cdf_middle, cdf_upper], default=cdf_right)
        self.uncertainty = (upper - lower) / 2.563
        return self


class Forecaster(Protocol):
    def predict(self, frame) -> Forecast: ...


def groups(frame):
    change = (~frame.decision_at.eq(frame.decision_at.shift()) | ~frame.event.eq(frame.event.shift())).to_numpy()
    return np.flatnonzero(change)


def normalized(values, frame):
    values = np.asarray(values, dtype=float)
    index = groups(frame)
    if not len(index):
        return values
    total = np.add.reduceat(values, index)
    return values / np.repeat(total, np.diff(np.r_[index, len(values)]))


def columns(frame, variant):
    history = [c for c in frame if c.startswith("history_")]
    if variant == "market_snapshot":
        return list(MARKET)
    if variant == "market":
        return [*MARKET, *history]
    fundamental = [c for c in frame if c.startswith(("wx_", "nwp_"))]
    if variant == "local":
        fundamental = [c for c in fundamental if c.startswith(("wx_KNYC_", "wx_climatology_", "wx_regime_", "nwp_"))]
    return [*MARKET, *history, *fundamental]


def matrix(frame, fields):
    return frame.reindex(columns=fields).to_numpy(dtype=np.float32, na_value=np.nan, copy=True)


def estimated_round_trip(frame, fee_rate=.07, slippage=.01):
    p = frame.price.fillna(.5).to_numpy()
    spread = frame.spread.fillna(.10).to_numpy()
    return spread + 2 * slippage + 2 * np.ceil(100 * fee_rate * p * (1 - p) - 1e-10) / 100


class Consensus:
    def predict(self, frame):
        return Forecast(frame.market_probability.to_numpy(), np.zeros((len(frame), len(HORIZONS))))


class Calibration:
    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=250, C=.2))

    def fit(self, frame):
        self.model.fit(np.nan_to_num(matrix(frame, CALIBRATION), nan=-1), frame.win)
        return self

    def predict(self, frame):
        p = self.model.predict_proba(np.nan_to_num(matrix(frame, CALIBRATION), nan=-1))[:, 1]
        return Forecast(normalized(p.clip(1e-7, 1), frame), np.zeros((len(frame), len(HORIZONS))))


def tree_settings(cfg):
    return dict(n_estimators=cfg["trees"], max_depth=4, learning_rate=.06, min_child_weight=20,
                subsample=.85, colsample_bytree=.8, n_jobs=cfg["threads"], random_state=cfg["seed"],
                tree_method="hist")


class Residual:
    def __init__(self, cfg, variant="full"):
        self.variant = variant
        self.model = XGBClassifier(**tree_settings(cfg))

    def fit(self, frame):
        self.fields = columns(frame, self.variant)
        self.model.fit(matrix(frame, self.fields), frame.win,
                       base_margin=logit(frame.market_probability.clip(.002, .998)))
        return self

    def predict(self, frame):
        p = self.model.predict_proba(matrix(frame, self.fields),
                                     base_margin=logit(frame.market_probability.clip(.002, .998)))[:, 1]
        return Forecast(normalized(p.clip(1e-7, 1), frame), np.zeros((len(frame), len(HORIZONS))))


class Markout:
    def __init__(self, cfg, variant, settlement, execution):
        self.variant = variant
        self.settlement = settlement
        self.execution = execution
        self.settings = tree_settings(cfg)
        self.means, self.quantiles = [], []

    def fit(self, frame):
        self.fields = columns(frame, self.variant)
        x = matrix(frame, self.fields)
        for h in HORIZONS:
            y = frame[f"markout_{h}"].to_numpy()
            take = np.isfinite(y)
            if take.sum() < 30:
                self.means.append(None)
                self.quantiles.append(None)
                continue
            self.means.append(XGBRegressor(**self.settings).fit(x[take], y[take]))
            model = XGBRegressor(objective="reg:quantileerror", quantile_alpha=Q, **self.settings)
            self.quantiles.append(model.fit(x[take], y[take]))
        return self

    def predict(self, frame):
        x = matrix(frame, self.fields)
        shape = (len(frame), len(HORIZONS))
        mean, quantiles = np.full(shape, np.nan), np.full((*shape, len(Q)), np.nan)
        for i, (avg, quant) in enumerate(zip(self.means, self.quantiles, strict=True)):
            if avg is not None:
                mean[:, i] = avg.predict(x)
                quantiles[:, i] = quant.predict(x)
        p = self.settlement.predict(frame).probability
        return Forecast(p, mean, quantiles).with_costs(
            estimated_round_trip(frame, self.execution["fee_rate"], self.execution["slippage"]))
