"""Settlement, fixed horizon, and nonanticipative two-checkpoint stochastic MPC."""

from dataclasses import dataclass, replace
import numpy as np

from . import HOLDING_HORIZONS, HORIZONS
from .conviction import ConvictionWeights, Evidence, score
from .execution import fee
from .portfolio import optimize, payoff_matrix


@dataclass(frozen=True)
class Order:
    target: np.ndarray
    minutes: int | None = None
    conviction: float = np.nan
    expected_net_pnl: float = np.nan
    reason: str = "maintain"
    checkpoint: int | None = None


@dataclass(frozen=True)
class Strategy:
    name: str
    model: str = "gru"
    mode: str = "static"
    single_leg: bool = False
    fixed_quantity: bool = False
    entry_minutes: int = 5
    retry_exit: bool = True
    rebalance_before_exit: bool = False
    commit_scenario: bool = False


def liquidation(current, book, mask=True):
    """Return simulated cash and remaining positions after conditional accessible exits."""
    quantity = np.where(mask, np.minimum(np.abs(current), book.cap), 0)
    impact = book.execution.slippage + book.execution.impact * np.maximum(0, quantity - 1)
    unadjusted = np.where(current < 0, 1 - np.nan_to_num(book.ask, nan=1.), np.nan_to_num(book.bid))
    sale = np.clip(unadjusted - impact, 0, 1)
    fee_out = fee(book.execution.fee_rate, quantity, sale)
    return (quantity * sale - fee_out).sum(axis=-1), current - np.sign(current) * quantity


def checkpoint_value(scenarios, execution, reference, primary, checkpoint, policy, discount, stop, profit):
    idx = HORIZONS.index(primary)
    main = checkpoint_book(scenarios, execution, idx)
    early = None
    if checkpoint is not None:
        j = HORIZONS.index(checkpoint)
        early = checkpoint_book(scenarios, execution, j)

    def value(target, projection):
        cash = projection.cash_change[:, None]
        remaining = np.broadcast_to(target[:, None, :], (len(target), len(scenarios.terminal), target.shape[1]))
        if early is not None:
            signs = np.sign(target[:, None, :])
            delta = (early.mark[None] - reference.mark[None, None, :]) * signs
            if policy == "threshold":
                mask = (delta <= -stop) | (delta >= profit)
            else:
                mask = np.ones_like(delta, dtype=bool) if policy == "early" else np.zeros_like(delta, dtype=bool)
            proceeds, remaining = liquidation(remaining, early, mask)
            cash = cash + proceeds
        if policy != "hold" and policy != "early":
            # Scheduled horizon liquidation; accessible quantities only.
            proceeds, remaining = liquidation(remaining, main)
            cash = cash + proceeds
        terminal = np.sum(np.where(remaining >= 0, remaining * scenarios.terminal,
                                   -remaining * (1 - scenarios.terminal)), axis=-1)
        reference_value = payoff_matrix(reference.inventory[None], reference.mark[None]).item()
        return cash + discount * terminal - reference_value

    return value


def checkpoint_book(scenarios, execution, index):
    book = execution.scenario_book(scenarios.price[:, :, index], scenarios.spread[:, :, index],
                                   scenarios.liquidity[:, :, index])
    if scenarios.access is not None:
        return replace(book, cap=np.where(scenarios.access[:, :, index], book.cap, 0))
    return book


@dataclass(frozen=True)
class Reference:
    inventory: np.ndarray
    mark: np.ndarray


def discounted_settlement(outcomes, reference, discount):
    def value(target, projection):
        return discount * payoff_matrix(target, outcomes) + projection.cash_change[:, None] - reference
    return value


def shortlist(state, book, limits, scenarios, horizon, settlement_target):
    """Generate feasible-sized moves from expected quote markouts before full scenario scoring."""
    j = HORIZONS.index(horizon)
    future = scenarios.price[:, :, j]
    spread = 0. if book.execution.name == "frictionless" else scenarios.spread[:, :, j] / 2
    future_bid = np.clip(future - spread, 0, 1).mean(axis=0)
    future_ask = np.clip(future + spread, 0, 1).mean(axis=0)
    if scenarios.access is not None:
        accessible = scenarios.access[:, :, j]
        # The shortlist uses terminal continuation on inaccessible quotes, like checkpoint scoring.
        future_bid = np.where(accessible, np.clip(future - spread, 0, 1), scenarios.terminal).mean(axis=0)
        future_ask = np.where(accessible, np.clip(future + spread, 0, 1), scenarios.terminal).mean(axis=0)
    edge_yes = future_bid - book.ask
    edge_no = book.bid - future_ask
    edge = np.maximum(edge_yes, edge_no)
    available = np.flatnonzero(book.cap > 0)
    current = state.inventory
    reduce = -np.sign(current) * np.minimum(np.abs(current), np.minimum(book.cap, limits.max_order))
    choices = [settlement_target, current + reduce]
    if len(available):
        best = available[np.argsort(-edge[available], kind="stable")[:2]]
        direction = np.where(edge_yes > edge_no, 1, -1)
        changes = np.eye(len(current), dtype=int)[best] * direction[best, None]
        choices.extend(current + changes)
        choices.extend(current + changes * np.minimum(book.cap[best], limits.max_order)[:, None])
        choices.append(current + changes.sum(axis=0))
    return np.unique(choices, axis=0)


def choose(strategy, state, book, limits, probability, alternate, scenarios, cfg, prior,
           *, hours, minutes_to_close, execution_probability=1., conviction_weights=ConvictionWeights()):
    if strategy.mode == "cash" or not book.cap.any():
        return Order(state.inventory.copy())
    p = np.asarray(probability)
    marks = np.where(np.isfinite(book.mark), book.mark, p)
    ref = payoff_matrix(state.inventory[None], marks[None]).item()
    uncertainty = np.abs(p - alternate)
    outcomes = np.eye(len(p))
    timed = scenarios is not None and strategy.mode in {"fixed", "mpc"}
    mpc = timed and strategy.mode == "mpc"
    discount = cfg["continuation_discount"] if mpc else 1.
    if timed:
        # Use the same terminal distribution and utility scale for each candidate policy.
        outcomes, p = scenarios.terminal, scenarios.weights
    opt = optimize(state, book, limits, discounted_settlement(outcomes, ref, discount), p, hours=hours,
                   uncertainty=uncertainty, allow_multi=not strategy.single_leg, preserve=strategy.mode == "static")
    hold, reason, chosen_checkpoint = None, "settlement", None
    if timed:
        search_limits = replace(limits, beam_steps=1)
        settlement_target = opt.target
        for h in ((cfg["horizon_minutes"],) if mpc else HOLDING_HORIZONS[:-1]):
            if h >= minutes_to_close:
                continue
            j = HORIZONS.index(h)
            if not np.isfinite(scenarios.price[:, :, j]).all():
                continue
            candidates = shortlist(state, book, search_limits, scenarios, h, settlement_target)
            policies = ("scheduled", "threshold", "early", "hold") if mpc else ("scheduled",)
            for policy in policies:
                checkpoint = cfg["checkpoint_minutes"] if mpc and policy in {"threshold", "early"} else None
                value = checkpoint_value(scenarios, book.execution, Reference(state.inventory, marks),
                                         h, checkpoint, policy, discount,
                                         cfg["stop_loss"], cfg["take_profit"])
                candidate = optimize(state, book, search_limits, value, scenarios.weights, hours=hours,
                                     uncertainty=uncertainty, allow_multi=not strategy.single_leg,
                                     shortlist=candidates)
                if candidate.score > opt.score:
                    opt, reason, chosen_checkpoint = candidate, policy, checkpoint
                    hold = h if not mpc or strategy.commit_scenario else None
    incremental = opt.target - state.inventory
    if not np.any(incremental):
        return Order(opt.target)
    prior_sign = np.sign(incremental[np.argmax(np.abs(incremental))])
    original_payoff = state.inventory
    proposed_payoff = incremental
    correlation = (np.corrcoef(original_payoff, proposed_payoff)[0, 1]
                   if np.std(original_payoff) > 0 and np.std(proposed_payoff) > 0 else 0.)
    evidence = Evidence(opt.expected_net_pnl, float(np.std(opt.pnl)),
                        float(np.abs(incremental) @ uncertainty), opt.downside, opt.cost,
                        hours if hold is None else hold / 60, execution_probability, correlation, prior * prior_sign)
    return Order(opt.target, hold, score(evidence, conviction_weights), opt.expected_net_pnl, reason, chosen_checkpoint)
