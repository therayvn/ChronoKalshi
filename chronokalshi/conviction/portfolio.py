"""Cash, collateral and scenario utility for signed integer bucket inventories."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .execution import Book


def payoff(inventory, yes_values):
    """A short signed exposure is a paid-up NO contract, never an uncovered sale."""
    inventory = np.asarray(inventory)
    return np.asarray(yes_values) @ inventory + np.maximum(0, -inventory).sum(axis=-1)


def payoff_matrix(inventory, prices):
    return inventory @ np.asarray(prices).T + np.maximum(0, -inventory).sum(axis=-1, keepdims=True)


def worst_loss(inventory, basis):
    return np.maximum(0., np.asarray(basis).sum(axis=-1) -
                      np.min(inventory, axis=-1) - np.maximum(-inventory, 0).sum(axis=-1))


@dataclass(frozen=True)
class Limits:
    max_contract: int
    max_gross: int
    max_loss: float
    max_order: int
    risk_aversion: float
    cvar_alpha: float
    objective: str
    beam_steps: int = 2
    min_utility: float = .005


@dataclass(frozen=True)
class State:
    inventory: np.ndarray
    basis: np.ndarray
    cash: float
    hours_held: float = 0.
    max_loss_remaining: float | None = None
    gross_remaining: int | None = None
    realized_pnl: float = 0.
    unrealized_pnl: float = 0.
    contract_limits: np.ndarray | None = None

    @property
    def average_entry(self):
        return np.divide(self.basis, np.abs(self.inventory), out=np.zeros_like(self.basis),
                         where=self.inventory != 0)

    @property
    def maximum_loss(self):
        return float(worst_loss(self.inventory, self.basis))

    @property
    def payoff_distribution(self):
        return payoff(self.inventory, np.eye(len(self.inventory)))


@dataclass(frozen=True)
class Projection:
    valid: np.ndarray
    cash_change: np.ndarray
    basis: np.ndarray
    entry_cost: np.ndarray


def project(state, target, book, limits):
    delta = target - state.inventory
    close, entry, out, into, fee_out, fee_in = book.legs(state.inventory, delta)
    paid = entry * into + fee_in
    cash = (close * out - fee_out - paid).sum(axis=-1)
    remain = np.abs(state.inventory) - close
    basis = remain * state.average_entry + paid
    # Reductions can always be proposed when a historical shock leaves a book over a configured limit.
    gross_limit = limits.max_gross if state.gross_remaining is None else state.gross_remaining
    loss_limit = limits.max_loss if state.max_loss_remaining is None else state.max_loss_remaining
    configured = limits.max_contract if state.contract_limits is None else state.contract_limits
    position_limit = np.maximum(configured, np.abs(state.inventory))
    valid = ((np.abs(delta) <= np.minimum(book.cap, limits.max_order)).all(axis=-1)
             & (np.abs(target) <= position_limit).all(axis=-1)
             & (np.abs(target).sum(axis=-1) <= max(gross_limit, np.abs(state.inventory).sum()))
             & (state.cash + cash >= -1e-9)
             & (worst_loss(target, basis) <= max(loss_limit, state.maximum_loss) + 1e-9))
    return Projection(valid, cash, basis, paid.sum(axis=-1))


def weighted_cvar(loss, weights, alpha):
    if np.ptp(weights) < 1e-12:
        observations = loss.shape[-1]
        tail = alpha * observations
        whole = min(int(tail), observations - 1)
        ordered = np.partition(-loss, whole, axis=-1)
        return -(ordered[..., :whole].sum(axis=-1) + (tail - whole) * ordered[..., whole]) / tail
    ranked = np.argsort(-loss, axis=-1)
    w = weights[ranked]
    taken = np.clip(alpha - (np.cumsum(w, axis=-1) - w), 0, w)
    return (np.take_along_axis(loss, ranked, axis=-1) * taken).sum(axis=-1) / alpha


def utility(pnl, weights, limits, capital=0., hours=1., model_uncertainty=0.):
    avg = pnl @ weights
    if limits.objective == "expected_pnl":
        return avg
    if limits.objective == "mean_variance":
        return avg - limits.risk_aversion * (((pnl - avg[..., None]) ** 2) @ weights)
    if limits.objective == "cvar":
        return avg - limits.risk_aversion * np.maximum(0, weighted_cvar(-pnl, weights, limits.cvar_alpha))
    if limits.objective == "model_uncertainty":
        return avg - limits.risk_aversion * model_uncertainty
    if limits.objective == "capital_time":
        return avg / np.maximum(1., np.asarray(capital)) / max(.0833, hours)
    raise ValueError(f"Unknown objective {limits.objective}")


@dataclass(frozen=True)
class Allocation:
    target: np.ndarray
    score: float
    expected_net_pnl: float
    downside: float
    cost: float
    pnl: np.ndarray


ScenarioValue = Callable[[np.ndarray, Projection], np.ndarray]


def optimize(state: State, book: Book, limits: Limits, value: ScenarioValue, weights,
             *, hours=1., uncertainty=None, allow_multi=True, preserve=False, comparator=None, shortlist=None):
    """Bounded discrete neighborhood search. No-trade is always an admissible immediate action."""
    current = state.inventory
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    initial = current[None, :]
    initial_pnl = value(initial, project(state, initial, book, limits))[0]
    keep_score = utility(initial_pnl[None, :], weights, limits, state.basis.sum(), hours, 0.)[0]
    baseline = keep_score if comparator is None else comparator
    best = Allocation(current.copy(), float(keep_score - baseline), 0., 0., 0., initial_pnl)
    leg = np.eye(len(current), dtype=int)
    orders = np.arange(-limits.max_order, limits.max_order + 1)
    neighbors = (orders[:, None, None] * leg[None]).reshape(-1, len(current))
    neighbors = neighbors[np.any(neighbors, axis=1)]
    tradable = np.flatnonzero(book.cap)
    i, j = np.triu_indices(len(tradable), k=1)
    left, right = leg[tradable[i]], leg[tradable[j]]
    pairs = np.concatenate((left + right, left - right, right - left, -left - right))
    if not book.cap.any():
        return best
    for step in range(limits.beam_steps if allow_multi else 1):
        origin = best.target
        shifts = np.concatenate((neighbors, pairs)) if allow_multi and step == 0 else neighbors
        candidates = origin + shifts if shortlist is None else shortlist
        pr = project(state, candidates, book, limits)
        admissible = pr.valid
        if preserve:
            admissible &= ((current == 0) | ((candidates - current) * current >= 0)).all(axis=1)
        if not allow_multi:
            admissible &= np.count_nonzero(candidates, axis=1) <= 1
        if not admissible.any():
            break
        candidates = candidates[admissible]
        pr = Projection(pr.valid[admissible], pr.cash_change[admissible], pr.basis[admissible],
                        pr.entry_cost[admissible])
        pnl = value(candidates, pr)
        risk = 0. if uncertainty is None else np.abs(candidates - current) @ uncertainty
        score = utility(pnl, weights, limits, pr.basis.sum(axis=1), hours, risk) - baseline
        idx = int(np.argmax(score))
        if score[idx] <= best.score + limits.min_utility:
            break
        incremental = pnl[idx] - initial_pnl
        best = Allocation(candidates[idx].copy(), float(score[idx]), float(incremental @ weights),
                          float(weighted_cvar(-incremental, weights, limits.cvar_alpha)),
                          float(pr.entry_cost[idx]), incremental)
        if shortlist is not None:
            break
    return best


def terminal_value(yes_values, reference=None):
    def value(target, projection):
        result = payoff_matrix(target, yes_values) + projection.cash_change[:, None]
        return result if reference is None else result - reference
    return value
