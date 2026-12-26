"""Action-conditional scenario value, bounded portfolio search, and benchmarks."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..conviction.execution import Book, Execution, fee
from ..conviction.portfolio import payoff_matrix, project, weighted_cvar, worst_loss
from . import HORIZONS
from .execution import Action, MINUTE
from .probability import basket_screen


@dataclass(frozen=True)
class Policy:
    name: str
    valuation: str = "market"
    transition: str | None = None
    profile: str = "base"
    fixed: int | None = None
    portfolio: bool = False
    dynamic: bool = False
    mpc: bool = False
    passive: bool = False
    basket: bool = False
    unit: bool = False
    minimum_edge: float | None = None
    random: bool = False


def policies(settings, selected, sensitivities=True):
    edge = settings["portfolio"]["fixed_edge"]
    transition, calibration = selected
    primary = Policy("MIOE-3", calibration, transition, portfolio=True, dynamic=True,
                     mpc=transition is not None, passive=True, basket=True)
    candidates = [
        Policy("No trade"), Policy("Matched random", random=True),
        Policy("Market fair value", unit=True), Policy("Fixed EV threshold", unit=True, minimum_edge=edge),
        Policy("Crazy 8 minus Kalshi", "crazy8", unit=True),
        Policy("Static liquidity provision", "market", passive=True, unit=True),
        Policy("Momentum", "momentum", fixed=60, unit=True),
        Policy("Mean reversion", "reversion", fixed=60, unit=True),
        Policy("Hold to settlement", unit=True),
        Policy("MIOE-0", portfolio=True, passive=True, basket=True),
        Policy("MIOE-0 independent", portfolio=False),
        Policy("MIOE-0 joint", portfolio=True),
        Policy("MIOE-0 structural", profile="atomic_basket", basket=True),
        Policy("MIOE-1", transition="all"),
        Policy("MIOE-1 market only", transition="market"),
        Policy("MIOE-1 plus Crazy 8", transition="crazy8"),
        Policy("MIOE-2", "logit_all"),
        Policy("MIOE-2 GAM", "gam_all"),
        Policy("MIOE-2 LightGBM", "lightgbm_all"),
        Policy("MIOE-2 neural", "neural_all"),
        primary,
        Policy("MIOE-3 candidate", "logit_all", "all", portfolio=True, dynamic=True, mpc=True, passive=True),
        Policy("MIOE-3 without calibration", "market", "all", portfolio=True, dynamic=True, mpc=True, passive=True),
        Policy("MIOE-3 without transitions", "logit_all", portfolio=True, dynamic=True, passive=True),
        Policy("MIOE-3 without portfolio", "logit_all", "all", dynamic=True, mpc=True, passive=True),
        Policy("MIOE-3 without dynamic exits", "logit_all", "all", portfolio=True, passive=True),
        Policy("MIOE-3 without passive", "logit_all", "all", portfolio=True, dynamic=True, mpc=True),
        Policy("MIOE-3 without MPC", "logit_all", "all", portfolio=True, dynamic=True, passive=True),
        Policy("MIOE-3 without execution model", "logit_all", "all", profile="theoretical",
               portfolio=True, dynamic=True, mpc=True),
        *[Policy(f"Market hold {h}m", fixed=h, unit=True) for h in HORIZONS],
        *[Policy(f"Calibration features {group}", f"logit_{group}")
          for group in ("market", "crazy8", "forecasts", "stations", "fundamentals")],
    ]
    if sensitivities:
        for profile in ("conservative", "optimistic", "quote_one_lot", "zero_cost", "high_fees",
                        "slow", "high_impact", "low_fill"):
            candidates.append(Policy(primary.name, primary.valuation, primary.transition, profile,
                                     portfolio=True, dynamic=True, mpc=primary.mpc, passive=True))
        for profile in ("conservative", "optimistic", "quote_one_lot"):
            candidates.append(Policy("MIOE-0", profile=profile, portfolio=True, passive=True))
            candidates.append(Policy("Static liquidity provision", profile=profile, unit=True, passive=True))
            candidates.append(Policy("MIOE-1", transition="all", profile=profile))
            candidates.append(Policy("MIOE-2", "logit_all", profile=profile))
    return candidates


def marginal_pnl(state, targets, values, cash):
    return payoff_matrix(targets, values) - payoff_matrix(state.inventory[None, :], values) + cash[:, None]


def candidate_moves(state, cap, quantities, allow_exit, dynamic, pending_exit):
    n = len(cap)
    pairs = np.tile(np.arange(n), len(quantities) * 2)
    sizes = np.repeat([direction * q for q in quantities for direction in (-1, 1)], n)
    current = state.inventory[pairs]
    closing = current * sizes < 0
    valid = (abs(sizes) <= cap[pairs]) & (np.where(closing, abs(sizes) <= abs(current), True))
    valid &= (current == 0) | (closing & allow_exit) | (~closing & dynamic)
    valid &= ~pending_exit[pairs]
    pairs, sizes = pairs[valid], sizes[valid]
    delta = np.zeros((len(pairs), n), dtype=int)
    delta[np.arange(len(delta)), pairs] = sizes
    return delta, pairs


def outcomes(probability, draws, rng):
    ranks = (np.arange(draws) + rng.random(draws)) / draws
    return np.eye(len(probability))[np.searchsorted(np.cumsum(probability), rng.permutation(ranks)).clip(
        max=len(probability) - 1)]


class Decision:
    def __init__(self, frame, predictions, forecasts, transitions, config, at, close, rng):
        self.frame, self.predictions, self.forecasts = frame, predictions, forecasts
        self.transitions, self.config, self.at, self.close, self.rng = transitions, config, at, close, rng
        self.n = len(frame)
        self.identity = np.eye(self.n)
        self.mark = frame.reference.fillna(frame.p_market).to_numpy(float)
        self.probability = frame.p_market.to_numpy(float)
        self.raw_bid = frame.exec_bid.to_numpy(float)
        self.raw_ask = frame.exec_ask.to_numpy(float)
        self.volume = frame.volume_15.to_numpy(float)
        self.scenarios = {}
        self.terminal = {}
        self.books = {}

    def probability_for(self, policy):
        if policy.valuation == "crazy8":
            probability = self.frame.p_crazy8.to_numpy(float) * self.frame.possible.to_numpy()
            return probability / probability.sum() if np.isfinite(probability).all() and probability.sum() else None
        if policy.valuation in ("momentum", "reversion"):
            # The baseline forms a bounded liquidation forecast from recent market moves.
            return self.probability
        return self.predictions.get(policy.valuation, self.probability)

    def book(self, profile):
        if profile.name not in self.books:
            bid, ask = self.raw_bid, self.raw_ask
            if profile.mode == "theoretical_mark":
                bid = ask = np.where(self.frame.reference.notna(), self.mark, np.nan)
            self.books[profile.name] = profile.book(bid, ask, self.volume)
        return self.books[profile.name]

    def future_book(self, variant, horizon):
        key = variant, horizon
        if key not in self.scenarios:
            if variant in ("momentum", "reversion"):
                drift = self.frame.history_change_30.to_numpy(float)
                sign = 1 if variant == "momentum" else -1
                spread = self.raw_ask - self.raw_bid
                mid = (self.mark + sign * np.nan_to_num(drift)).clip(0, 1)[None, :]
                bid, ask = (mid - spread / 2).clip(0, 1), (mid + spread / 2).clip(0, 1)
                self.scenarios[key] = bid, ask, np.isfinite(spread + drift)[None, :]
            else:
                model = self.transitions[variant]
                predictions = self.forecasts.get(variant, {})
                self.scenarios[key] = (model.scenarios(predictions, slice(None), self.frame, horizon, self.rng)
                                       if horizon in predictions else None)
        return self.scenarios[key]

    def score(self, state, limits, profile, deltas, pairs, probability, policy, horizon,
              passive=False, passive_offset=0, book_override=None):
        book = self.book(profile) if book_override is None else book_override
        targets = state.inventory + deltas
        if not len(deltas):
            return None
        eligibility = project(state, targets, book, limits)
        closed, entry, exit_price, open_price, exit_fee, entry_fee = book.legs(state.inventory, deltas)
        cost = (entry * (open_price - np.where(deltas > 0, self.mark, 1 - self.mark))
                + closed * (np.where(deltas > 0, 1 - self.mark, self.mark) - exit_price)
                + exit_fee + entry_fee).sum(axis=1)
        terminal = marginal_pnl(state, targets, self.identity, eligibility.cash_change)
        effects = terminal
        weights = probability
        costs = cost.copy()
        exposure = np.sign(deltas[np.arange(len(deltas)), pairs])
        maker_probability = np.ones(len(deltas))
        adverse = np.zeros(len(deltas))
        target_exit_probability = np.full(len(deltas), np.nan)
        variant = policy.transition or (policy.valuation if policy.valuation in ("momentum", "reversion") else None)
        scenario_horizon = horizon if horizon is not None else (
            self.config["portfolio"]["mpc_checkpoint_minutes"] if policy.mpc else None)
        future = self.future_book(variant, scenario_horizon) if scenario_horizon and variant else None
        if horizon is not None and (future is None or self.at + horizon * MINUTE >= self.close
                                    or horizon * MINUTE <= 2 * profile.latency):
            return None
        if horizon is None and scenario_horizon and self.at + scenario_horizon * MINUTE >= self.close:
            future = None
        if future is not None:
            b, a, available = future
            if policy.valuation not in self.terminal:
                self.terminal[policy.valuation] = outcomes(probability, len(b), self.rng)
            final = self.terminal[policy.valuation]
            # New positions can be liquidated at a future checkpoint; unsold
            # positions retain the same joint official settlement scenario.
            units = entry[np.arange(len(deltas)), pairs]
            sell = np.where(exposure > 0, b[:, pairs], 1 - a[:, pairs]).T
            sell = (sell - profile.slippage - profile.impact * np.maximum(0, units[:, None] - 1)).clip(0, 1)
            sell_fee = fee(profile.taker_rate, units[:, None], sell)
            liquid = sell * units[:, None] - sell_fee
            possible = available[:, pairs].T & (eligibility.valid[:, None])
            if policy.mpc and horizon is None:
                # Receding-horizon policy. The checkpoint decision uses its
                # simulated quote and the current conditional continuation value.
                hold_value = np.where(exposure > 0, probability[pairs], 1 - probability[pairs])
                possible &= liquid >= units[:, None] * hold_value[:, None] - .005
            settle_side = np.where(exposure > 0, final[:, pairs], 1 - final[:, pairs]).T
            effects = marginal_pnl(state, targets, final, eligibility.cash_change)
            effects += np.where(possible, liquid - units[:, None] * settle_side, 0.)
            weights = np.full(len(b), 1 / len(b))
            entry_capital = (entry * open_price + entry_fee).sum(axis=1)
            target_exit_probability = ((liquid > entry_capital[:, None]) & possible) @ weights
            end_mark = np.where(exposure > 0, (b[:, pairs] + a[:, pairs]) / 2,
                                1 - (b[:, pairs] + a[:, pairs]) / 2).T
            costs += (np.where(possible, units[:, None] * (end_mark - sell) + sell_fee, 0.) @ weights)
        if passive:
            # This is a queue scenario, informed by prior printed volume.
            # A small conditional markout haircut tests adverse selection.
            opportunity = np.nan_to_num(self.volume[pairs]) * profile.passive_minutes / 15
            queue = profile.passive_queue_fraction * np.exp(passive_offset / .02)
            maker_probability = profile.passive_fill_chance * (1 - np.exp(
                -queue * opportunity / np.maximum(1, abs(deltas).sum(axis=1))))
            drift = self.frame.history_change_5.fillna(0.).to_numpy()[pairs]
            adverse = (.01 + np.maximum(0., -exposure * drift) / 2).clip(max=.12) * abs(deltas).sum(axis=1)
            effects = effects - adverse[:, None]
        avg = (effects @ weights) * maker_probability
        variance = ((effects - avg[:, None]) ** 2 @ weights) * maker_probability + (
            1 - maker_probability) * avg ** 2
        tail = np.maximum(0., weighted_cvar(-effects, weights, limits.cvar_alpha))
        holding_payoff = payoff_matrix(state.inventory[None, :], self.identity)[0] - state.basis.sum()
        new_payoff = payoff_matrix(targets, self.identity) - eligibility.basis.sum(axis=1, keepdims=True)
        old_risk = float(np.maximum(0., weighted_cvar(-holding_payoff, probability, limits.cvar_alpha)))
        new_risk = np.maximum(0., weighted_cvar(-new_payoff, probability, limits.cvar_alpha))
        risk_change = new_risk - old_risk
        portfolio_risk = risk_change if not horizon else np.maximum(-old_risk, tail)
        if limits.objective == "mean_variance":
            risk = variance
        elif limits.objective == "expected_pnl":
            risk = np.zeros(len(avg))
        else:
            risk = portfolio_risk
        value = avg - limits.risk_aversion * risk * maker_probability - (
            self.config["portfolio"]["capital_penalty"] * eligibility.entry_cost)
        # Reductions can release capital or reduce risk at a small expected cost.
        value[~eligibility.valid] = -np.inf
        return dict(value=value, net=avg, gross=avg + costs * maker_probability,
                    positive=((effects > 0) @ weights) * maker_probability,
                    uncertainty=np.sqrt(np.maximum(variance, 0)), cvar=tail, costs=costs * maker_probability,
                    fill=maker_probability, adverse=adverse * maker_probability, capital=eligibility.entry_cost,
                    marginal_risk=risk_change, max_loss=worst_loss(targets, eligibility.basis),
                    target_exit_probability=target_exit_probability,
                    passive_offset=np.full(len(avg), passive_offset))

    def choices(self, policy, replay, event, surface=False, matched=None):
        state = replay.state(event.event)
        profile, limits = replay.profile, replay.limits
        book = self.book(profile)
        probability = self.probability_for(policy)
        if policy.name == "No trade" or probability is None or event.event in replay.busy:
            return None, []
        if self.frame.price_coverage.iloc[0] < self.config["market"]["minimum_reference_fraction"]:
            return None, []
        quantities = (1,) if policy.unit else range(1, limits.max_order + 1)
        locked = np.array([not policy.dynamic and held != 0 for held in state.inventory])
        deltas, pairs = candidate_moves(state, book.cap, quantities, policy.dynamic, policy.dynamic, locked)
        closing = state.inventory[pairs] * deltas[np.arange(len(deltas)), pairs] < 0
        if policy.random:
            if matched is None:
                return None, []
            desired = matched.delta[np.flatnonzero(matched.delta)[0]]
            reference = np.flatnonzero(matched.delta)[0]
            mask = (deltas[np.arange(len(deltas)), pairs] == desired)
            if mask.any():
                choices = np.flatnonzero(mask)
                prices = book.ask if desired > 0 else 1 - book.bid
                distance = abs(prices[pairs[choices]] - prices[reference])
                nearest = choices[np.argsort(np.nan_to_num(distance, nan=1.))[:3]]
                return Action(deltas[replay.rng.choice(nearest)], holding=matched.holding, reason="matched_random",
                              planning_horizon=matched.planning_horizon), []
            return None, []
        if policy.name == "MIOE-0 structural":
            return self.basket(event, replay), []
        threshold = (self.config["portfolio"]["minimum_edge"] if policy.minimum_edge is None
                     else policy.minimum_edge)
        best = self.basket(event, replay) if policy.basket else None
        best_score = best.expected if best is not None else threshold
        rows = []
        if surface:
            rows.append(dict(action="hold" if np.any(state.inventory) else "no_trade",
                             net=0., gross=0., costs=0., fill=1., value=0., capital=0.,
                             marginal_risk=0., horizon="settlement", quantity=0))
        fixed = policy.fixed
        simple_hold = policy.name.startswith("MIOE-1")
        horizons = ((fixed,) if fixed and policy.valuation in ("momentum", "reversion") else
                    HORIZONS if simple_hold else (None, *HORIZONS) if policy.transition else (None,))
        for horizon in (() if policy.name == "Static liquidity provision" else horizons):
            shortlist = ~closing if horizon is not None else np.ones(len(pairs), dtype=bool)
            moves, indices = deltas[shortlist], pairs[shortlist]
            stats = self.score(state, limits, profile, moves, indices, probability, policy, horizon)
            if stats is None:
                continue
            current_best = int(stats["value"].argmax())
            edge = stats["value"][current_best]
            if edge > best_score:
                review = self.config["model"]["decision_minutes"]
                holding = fixed or horizon
                if policy.dynamic and (horizon is None or horizon >= review):
                    holding = None
                reason = "reduce" if np.any(moves[current_best] * state.inventory < 0) else "entry"
                best = Action(moves[current_best], holding, reason=reason,
                              expected=stats["net"][current_best], fill_probability=1.,
                              planning_horizon=horizon if fixed is None else None)
                best_score = edge
            if horizon is None and policy.portfolio:
                top = np.argsort(stats["value"])[-6:]
                first, second = np.triu_indices(len(top), k=1)
                first, second = top[first], top[second]
                different = indices[first] != indices[second]
                combined = moves[first[different]] + moves[second[different]]
                if len(combined):
                    joint = self.score(state, limits, profile, combined, indices[first[different]],
                                       probability, replace(policy, mpc=False), None)
                    choice = joint["value"].argmax()
                    if joint["value"][choice] > best_score:
                        reason = "rebalance" if np.any(state.inventory * combined[choice] < 0) else "joint"
                        best = Action(combined[choice], reason=reason, expected=joint["net"][choice],
                                      fill_probability=1.)
                        best_score = joint["value"][choice]
            if surface:
                rows.extend(self.surface_rows(moves, indices, stats, horizon, "aggressive", state, book))
        if policy.passive and profile.passive_fill_chance:
            passive_cap = np.where(np.isfinite(book.mark), profile.quote_capacity, 0)
            moves, indices = candidate_moves(state, passive_cap, quantities, policy.dynamic, policy.dynamic, locked)
            offsets = (0.,) if policy.name == "Static liquidity provision" else (-.01, 0., .01)
            if surface:
                offsets = (-.02, -.01, 0., .01)
            for offset in offsets:
                for direction in (-1, 1):
                    for reducing in (False, True):
                        level = (book.ask if reducing else book.bid) if direction > 0 else (
                            1 - book.bid if reducing else 1 - book.ask)
                        limit = level + offset * (-1 if reducing else 1)
                        matching = (moves[np.arange(len(indices)), indices] * direction > 0)
                        matching &= ((state.inventory[indices] * direction < 0) == reducing)
                        matching &= (limit[indices] > 0) & (limit[indices] < 1)
                        opposite = (book.bid if reducing else book.ask) if direction > 0 else (
                            1 - book.ask if reducing else 1 - book.bid)
                        resting = (limit > opposite + 1e-9) if reducing else (limit < opposite - 1e-9)
                        matching &= resting[indices]
                        if not matching.any():
                            continue
                        yes = limit if (direction > 0) != reducing else 1 - limit
                        maker = Book(yes, yes, book.mark, passive_cap,
                                     Execution(fee_rate=profile.maker_rate, slippage=0., impact=0.))
                        stats = self.score(state, limits, profile, moves[matching], indices[matching],
                                           probability, policy, None, passive=True,
                                           passive_offset=offset, book_override=maker)
                        pick = stats["value"].argmax()
                        if stats["value"][pick] > best_score:
                            best_score = stats["value"][pick]
                            best = Action(moves[matching][pick], passive=True, limit=limit[indices[matching][pick]],
                                          reason="passive_reduce" if reducing else "provide_liquidity",
                                          expected=stats["net"][pick], fill_probability=stats["fill"][pick])
                        if surface:
                            rows.extend(self.surface_rows(moves[matching], indices[matching], stats,
                                                          None, "passive", state, maker))
        return best, rows

    def basket(self, event, replay):
        state = replay.state(event.event)
        if not replay.profile.allow_basket or np.any(state.inventory):
            return None
        profile = replay.profile
        book = self.book(profile)
        candidates = basket_screen(book.bid, book.ask, self.frame.quote_time_ns.to_numpy(),
                                   profile.taker_rate, buffer=profile.slippage)
        side = (1, -1)[np.nan_to_num(candidates, nan=-np.inf).argmax()]
        edge = candidates[0 if side > 0 else 1]
        delta = np.full(self.n, side)
        if edge > 0 and project(state, delta[None, :], book, replay.limits).valid[0]:
            return Action(delta, basket=True, reason="structural_basket", expected=edge, fill_probability=1.)
        return None

    def surface_rows(self, deltas, pairs, stats, horizon, execution, state, book):
        result = []
        for j in np.flatnonzero(np.isfinite(stats["value"])):
            i, delta = pairs[j], deltas[j, pairs[j]]
            reducing = state.inventory[i] * delta < 0
            side = -np.sign(delta) if reducing else np.sign(delta)
            price = (book.bid[i] if side > 0 else 1 - book.ask[i]) if reducing else (
                book.ask[i] if side > 0 else 1 - book.bid[i])
            result.append(dict(**{key: value[j] for key, value in stats.items()},
                               ticker=self.frame.ticker.iloc[i], action="reduce" if reducing else "buy",
                               side="YES" if side > 0 else "NO", method=execution, quantity=abs(delta),
                               expected_holding_minutes=(horizon if horizon is not None else
                                                         self.frame.expected_settlement_minutes.iloc[i]),
                               order_price=price, horizon=str(horizon) if horizon is not None else "settlement"))
        return result
