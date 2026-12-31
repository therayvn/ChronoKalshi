"""Fit the incumbent hurdle's occurrence trees against settlement scoring rules."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy.special import expit, logit

from ..forecast import remaining_upside_trees as trees
from ..forecast.remaining_upside import Forecast


@dataclass(frozen=True)
class FixedOccurrence:
    probability: float

    def predict_proba(self, features):
        return np.broadcast_to([1 - self.probability, self.probability], (len(features), 2))


@dataclass
class HurdleComponents:
    draws: np.ndarray
    low: np.ndarray
    high: np.ndarray
    margin: np.ndarray

    @classmethod
    def predict(cls, checkpoint, rows, settings):
        if (checkpoint["method"], checkpoint["objective"], checkpoint["variant"]) != ("hurdle", "high", "corrected"):
            raise ValueError("Expected the incumbent corrected high hurdle")
        x = rows[checkpoint["columns"]].astype("float32")
        low = trees.predict(checkpoint | {"event": FixedOccurrence(0.)}, rows, settings, x=x)
        high = trees.predict(checkpoint | {"event": FixedOccurrence(1.)}, rows, settings, x=x)
        if not np.array_equal(low.draws, high.draws):
            raise ValueError("Hurdle components must share their original settlement draws")
        probability = checkpoint["event"].predict_proba(x)[:, 1]
        return cls(low.draws, low.weights, high.weights, logit(probability.clip(1e-7, 1 - 1e-7)))

    def mass(self, settings):
        return Forecast(self.draws, self.low).mass(settings), Forecast(self.draws, self.high).mass(settings)

    def forecast(self, margin=None):
        p = expit(self.margin if margin is None else margin)[:, None]
        return Forecast(self.draws, (1 - p) * self.low + p * self.high)


@dataclass(frozen=True)
class QuadraticMixLoss:
    """Per-issue terms for the exact score a*p² + 2*b*p + c."""

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray

    @classmethod
    def from_vectors(cls, low, high, truth):
        change, error = high - low, low - truth
        return cls(np.square(change).sum(axis=1), (change * error).sum(axis=1), np.square(error).sum(axis=1))

    def value(self, probability):
        return (self.a * probability + 2 * self.b) * probability + self.c

    def optimal_probability(self, fallback):
        # A zero coefficient means both conditional forecasts score identically for every weight.
        return np.divide(-self.b, self.a, out=np.asarray(fallback, dtype=float).copy(), where=self.a > 1e-12).clip(0, 1)


def mix_coefficients(low, high, rows, grid, panel, ids):
    threshold = rows.actual.to_numpy()[ids, None] <= grid[None, :-1]
    temperature = QuadraticMixLoss.from_vectors(low.cumsum(axis=1)[:, :-1], high.cumsum(axis=1)[:, :-1], threshold)
    bucket = QuadraticMixLoss.from_vectors(panel.bucket_mass(low, ids), panel.bucket_mass(high, ids), panel.truth[ids])
    return temperature, bucket


@dataclass(frozen=True)
class OccurrenceObjective:
    margin: np.ndarray
    weight: np.ndarray
    a: np.ndarray
    b: np.ndarray
    outcome: np.ndarray
    binary: bool = False
    penalty: float = .004

    def __call__(self, update, _dataset=None):
        p = expit(self.margin + update)
        slope = p * (1 - p)
        if self.binary:
            gradient, curvature = p - self.outcome, slope
        else:
            gradient = 2 * (self.a * p + self.b) * slope
            # The exact curvature in logit space can be negative. Use positive
            # Gauss–Newton curvature while keeping the exact first derivative.
            curvature = 2 * self.a * slope**2
        gradient = gradient + self.penalty * update
        return self.weight * gradient, self.weight * (curvature + self.penalty)


def occurrence_objective(margin, outcome, weight, coefficients, bucket_weight, *, offset=True):
    """Normalize both scores against the incumbent OOF forecast on the fit date groups."""
    probability = expit(margin)
    temp, bucket = coefficients
    scales = [max(np.average(score.value(probability), weights=weight), .05) for score in coefficients]
    prior = logit(np.average(outcome, weights=weight).clip(.01, .99))
    initial = margin if offset else np.full(len(margin), prior)
    if bucket_weight is None:
        return OccurrenceObjective(initial, weight, temp.a, temp.b, outcome, binary=True), tuple(scales), prior
    temp_weight, contract_weight = (1 - bucket_weight) / scales[0], bucket_weight / scales[1]
    objective = OccurrenceObjective(initial, weight, temp_weight * temp.a + contract_weight * bucket.a,
                                    temp_weight * temp.b + contract_weight * bucket.b, outcome)
    return objective, tuple(scales), prior


@dataclass
class OccurrenceTrees:
    engine: str
    columns: tuple
    booster: object
    offset: bool
    prior: float
    scales: tuple

    def predict(self, rows, margin):
        x = rows.loc[:, list(self.columns)].astype("float32")
        if self.engine == "lightgbm":
            update = self.booster.predict(x, raw_score=True, num_threads=4)
        else:
            update = self.booster.inplace_predict(x, predict_type="margin")
        return update + (margin if self.offset else self.prior)


def fit_occurrence(engine, rows, columns, objective, *, offset, scales, prior, settings):
    """Use the incumbent engine and weather columns for the scoring-rule occurrence fit."""
    rounds = 48 if offset else 140
    x = rows.loc[:, list(columns)].astype("float32")
    if engine == "lightgbm":
        booster = lgb.train(dict(objective=objective, boost_from_average=False, learning_rate=.04,
                                 num_leaves=8, max_depth=3, min_data_in_leaf=100, lambda_l2=4.,
                                 num_threads=settings["threads"], verbosity=-1, seed=settings["seed"]),
                            lgb.Dataset(x, label=objective.outcome), num_boost_round=rounds)
    elif engine == "xgboost":
        booster = xgb.train(dict(objective="reg:squarederror", base_score=0., tree_method="hist",
                                eta=.04, max_depth=3, min_child_weight=4., reg_lambda=4.,
                                nthread=settings["threads"], seed=settings["seed"]),
                            xgb.DMatrix(x, label=objective.outcome, nthread=settings["threads"]),
                            num_boost_round=rounds, obj=objective)
    else:
        raise ValueError(f"Unknown hurdle engine: {engine}")
    return OccurrenceTrees(engine, tuple(columns), booster, offset, prior, scales)
