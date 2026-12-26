"""Configurable economic conviction and validation-only performance priors."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ConvictionWeights:
    downside: float = .25
    outcome_uncertainty: float = .10
    model_uncertainty: float = .25
    capital: float = .02
    duration: float = .02
    correlation: float = .10
    similar_conditions: float = .20


@dataclass(frozen=True)
class Evidence:
    expected_net_return: float
    outcome_uncertainty: float
    model_uncertainty: float
    downside: float
    capital: float
    hours: float
    execution_probability: float
    correlation: float
    historical_edge: float


def score(values: Evidence, weights=ConvictionWeights()):
    net = values.expected_net_return * values.execution_probability
    return (net - weights.downside * max(0., values.downside)
            - weights.outcome_uncertainty * values.outcome_uncertainty
            - weights.model_uncertainty * values.model_uncertainty
            - weights.capital * values.capital - weights.duration * np.sqrt(max(0., values.hours))
            - weights.correlation * max(0., values.correlation)
            + weights.similar_conditions * values.historical_edge)


def regime(trend):
    return int(np.digitize(trend, [-1., 1.])) if np.isfinite(trend) else -1


def validation_prior(frame):
    """Smoothed calibration residual under similar hour, heating and spread conditions."""
    edge = frame.win - frame.probability
    prior = frame.assign(edge=edge).groupby(["hour_group", "regime", "liquidity_group"]).edge.agg(["sum", "size"])
    return {key: float(row["sum"] / (row["size"] + 50)) for key, row in prior.iterrows()}
