"""Separate execution valuation from settlement probability estimation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..conviction.execution import fee
from .probability import BucketValuationEngine, SettlementOperator


def perturb(grid, mass, *, shift=0., scale=1.):
    """Move each cell by a fractional amount and interpolate mass onto adjacent cells."""
    center = mass @ grid
    destination = (center[:, None] + scale * (grid - center[:, None]) + shift - grid[0]).clip(0, len(grid) - 1)
    left = np.floor(destination).astype(int)
    right = np.minimum(left + 1, len(grid) - 1)
    fraction = destination - left
    result = np.zeros_like(mass)
    row = np.arange(len(mass))[:, None]
    np.add.at(result, (row, left), mass * (1 - fraction))
    np.add.at(result, (row, right), mass * fraction)
    return result


def bucket_sensitivity(engine, mass, ladder, *, estimated_low=np.nan, estimated_high=np.nan,
                       confirmed_floor=np.nan):
    evidence = dict(estimated_low=estimated_low, estimated_high=estimated_high, confirmed_floor=confirmed_floor)
    base = engine.bucket_probabilities(mass, ladder)
    scenarios = {}
    feasible = BucketValuationEngine(SettlementOperator(engine.settlement.grid))
    for delta in (-1., -.5, -.25, .25, .5, 1.):
        shifted = perturb(engine.settlement.grid, mass, shift=delta)
        adjusted = feasible.settlement.apply(shifted, mass, confirmed_floor=confirmed_floor)
        scenarios[f"shift_{delta:+g}f"] = feasible.bucket_probabilities(adjusted, ladder)
    for factor in (.8, 1.2):
        scaled = perturb(engine.settlement.grid, mass, scale=factor)
        adjusted = feasible.settlement.apply(scaled, mass, confirmed_floor=confirmed_floor)
        scenarios[f"sd_{factor:g}x"] = feasible.bucket_probabilities(adjusted, ladder)
    if np.isfinite(estimated_low).any() or np.isfinite(estimated_high).any():
        for delta in (-1., 1.):
            # Move the near-floor mass as an uncertainty scenario around the inferred station high.
            low, high = np.asarray(estimated_low), np.asarray(estimated_high)
            anchor = np.fmax(low, high)
            near = np.abs(engine.settlement.grid - anchor[..., None]) <= 1
            near_mass = mass * near
            altered = mass - near_mass + perturb(engine.settlement.grid, near_mass, shift=delta)
            adjusted = feasible.settlement.apply(altered, mass, confirmed_floor=evidence["confirmed_floor"])
            scenarios[f"running_high_{delta:+g}f"] = feasible.bucket_probabilities(adjusted, ladder)
    stack = np.stack(list(scenarios.values()))
    return {"scenarios": scenarios, "delta": (scenarios["shift_+0.25f"] - scenarios["shift_-0.25f"]) / .5,
            "downside": (base - stack.min(axis=0)).clip(min=0),
            "upside": (stack.max(axis=0) - base).clip(min=0),
            "max_change": np.max(np.abs(stack - base), axis=0)}


@dataclass(frozen=True)
class FeeScenario:
    """Strategy-supplied fee, slippage and tick assumptions, in dollars per contract."""

    taker_rate: float
    maker_rate: float
    slippage: float
    tick: float = .01

    def __post_init__(self):
        if min(self.taker_rate, self.maker_rate, self.slippage) < 0 or not 0 < self.tick <= 1:
            raise ValueError("Invalid fees, slippage or tick size")


class ExecutionValuationGate:
    def __init__(self, schedule, minimum_edge=0.):
        self.schedule = schedule
        self.minimum_edge = minimum_edge

    def value(self, probability, yes_bid, yes_ask, *, quantity=1, yes_depth=np.nan, no_depth=np.nan,
              downside=0., upside=0., calibration_uncertainty=0., maker_filled=False, maker=False):
        p = np.asarray(probability, dtype=float)
        side = np.stack([p, 1 - p], axis=-1)
        bid, ask = np.broadcast_to(yes_bid, p.shape), np.broadcast_to(yes_ask, p.shape)
        price = np.stack([bid, 1 - ask], axis=-1) if maker else np.stack([ask, 1 - bid], axis=-1)
        quantity = np.broadcast_to(quantity, p.shape)[..., None]
        if ((quantity <= 0) | (quantity != np.rint(quantity))).any():
            raise ValueError("Order quantity must be a positive whole number")
        valid_quote = (bid >= 0.) & (ask <= 1.) & (bid <= ask)
        valid_quote = valid_quote[..., None] & (price > 0) & (price < 1)
        valid_quote &= np.isclose(price / self.schedule.tick, np.rint(price / self.schedule.tick))
        depth = np.stack([np.broadcast_to(yes_depth, p.shape), np.broadcast_to(no_depth, p.shape)], axis=-1)
        available = np.broadcast_to(maker_filled, p.shape)[..., None] if maker else depth >= quantity
        execution_price = price if maker else np.minimum(
            1., self.schedule.tick * np.ceil((price + self.schedule.slippage) / self.schedule.tick - 1e-10))
        fees = fee(self.schedule.maker_rate if maker else self.schedule.taker_rate, quantity, execution_price) / quantity
        gross = side - price
        net = side - execution_price - fees
        adverse = np.stack([np.broadcast_to(downside, p.shape), np.broadcast_to(upside, p.shape)], axis=-1)
        adjusted = net - adverse - np.broadcast_to(calibration_uncertainty, p.shape)[..., None]
        result = {"quote": price, "fees": fees, "slippage": execution_price - price, "gross_edge": gross,
                  "net_edge": net, "adjusted_edge": adjusted}
        result = {name: np.where(valid_quote, values, np.nan) for name, values in result.items()}
        result["executable"] = valid_quote & available
        result["pass_gate"] = result["executable"] & (adjusted > self.minimum_edge)
        return result

    @staticmethod
    def portfolio(probabilities, yes_quantities, no_quantities):
        """Mutually exclusive buckets imply covariance diag(p) - p p.T."""
        p = np.asarray(probabilities, float)
        yes, no = np.asarray(yes_quantities), np.asarray(no_quantities)
        if not np.isclose(p.sum(), 1.) or (p < 0).any() or not np.isfinite(p).all():
            raise ValueError("A complete settlement simplex is required")
        payoff = no.sum() + yes - no
        mean = p @ payoff
        return {"expected_payout": mean, "payout_sd": np.sqrt(p @ (payoff - mean)**2),
                "minimum_payout": payoff.min(), "maximum_payout": payoff.max()}


def realized_execution(fills, initial_capital):
    """Evaluate already replayed fills with explicit cash commitment and settlement clocks."""
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive")
    if fills.empty:
        return pd.DataFrame(), {"trades": 0, "net_pnl": 0.}
    rows = fills.sort_values("issue_at").copy()
    rows["deployed"] = rows.quantity * (rows.quote + rows.fees + rows.slippage)
    rows["pnl"] = rows.quantity * rows.won - rows.deployed
    if rows.settled_at.lt(rows.issue_at).any():
        raise ValueError("Trade settlement precedes entry")
    entry = rows[["issue_at", "deployed"]].rename(columns={"issue_at": "time"}).assign(pnl=0.)
    exit_ = rows[["settled_at", "deployed", "pnl"]].rename(columns={"settled_at": "time"})
    exit_["deployed"] *= -1
    curve = pd.concat([entry, exit_]).groupby("time").sum().sort_index().cumsum()
    curve["capital_utilization"] = curve.deployed / initial_capital
    peak = np.maximum.accumulate(np.r_[0., curve.pnl.to_numpy()])[1:]
    curve["drawdown"] = peak - curve.pnl
    deployed = rows.deployed.sum()
    return curve, {"trades": len(rows), "net_pnl": rows.pnl.sum(), "max_drawdown": curve.drawdown.max(),
                   "max_capital_utilization": curve.capital_utilization.max(),
                   "return_on_deployed_capital": rows.pnl.sum() / deployed if deployed else np.nan}
