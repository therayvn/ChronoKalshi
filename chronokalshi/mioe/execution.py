"""Event-clock replay with observed quotes and explicitly modeled fills."""

from dataclasses import dataclass, field, replace
import heapq
from itertools import count

import numpy as np
import pandas as pd

from ..conviction.execution import Book, Execution
from ..conviction.portfolio import State, payoff, project, worst_loss
from .data import valid_quotes

MINUTE = pd.Timedelta(minutes=1)


@dataclass(frozen=True)
class Profile:
    name: str
    taker_rate: float
    maker_rate: float
    latency_seconds: int
    slippage: float
    impact: float
    quote_capacity: int
    volume_fraction: float
    passive_queue_fraction: float
    passive_fill_chance: float
    passive_minutes: int
    mode: str = "quote_scenario"
    allow_basket: bool = False

    @property
    def latency(self):
        return pd.Timedelta(seconds=self.latency_seconds)

    def book(self, bid, ask, volume):
        valid = valid_quotes(bid, ask)
        cap = np.full(len(bid), self.quote_capacity)
        if self.volume_fraction > 0:
            cap = np.minimum(cap, np.floor(np.nan_to_num(volume) * self.volume_fraction).astype(int))
        mark = np.where(valid, (bid + ask) / 2, np.nan)
        settings = Execution(name=self.name, fee_rate=self.taker_rate, slippage=self.slippage,
                             impact=self.impact)
        return Book(bid, ask, mark, np.where(valid, cap, 0), settings)


def profiles(settings):
    base = Profile("base", **settings)
    return {p.name: p for p in [
        base,
        replace(base, name="conservative", taker_rate=base.taker_rate * 1.5, maker_rate=.0175,
                latency_seconds=base.latency_seconds * 2, quote_capacity=2, slippage=base.slippage * 2,
                impact=base.impact * 2, volume_fraction=base.volume_fraction / 2,
                passive_queue_fraction=base.passive_queue_fraction / 2,
                passive_fill_chance=base.passive_fill_chance / 2),
        replace(base, name="optimistic", latency_seconds=15, slippage=0., impact=0., volume_fraction=0.,
                passive_queue_fraction=.35, passive_fill_chance=.85),
        replace(base, name="quote_one_lot", quote_capacity=1, volume_fraction=0.,
                passive_fill_chance=0., mode="observed_quote_one_lot"),
        replace(base, name="zero_cost", taker_rate=0., maker_rate=0., slippage=0., impact=0.),
        replace(base, name="high_fees", taker_rate=base.taker_rate * 2, maker_rate=.0175),
        replace(base, name="slow", latency_seconds=base.latency_seconds + 240),
        replace(base, name="high_impact", impact=base.impact * 4, slippage=base.slippage * 2),
        replace(base, name="low_fill", quote_capacity=2, passive_fill_chance=.25, passive_queue_fraction=.06),
        replace(base, name="atomic_basket", allow_basket=True, mode="hypothetical_atomic"),
        replace(base, name="theoretical", taker_rate=0., maker_rate=0., latency_seconds=0,
                slippage=0., impact=0., quote_capacity=4, volume_fraction=0.,
                passive_fill_chance=0., mode="theoretical_mark"),
    ]}


@dataclass(frozen=True)
class Action:
    delta: np.ndarray
    holding: int | None = None
    passive: bool = False
    limit: float | None = None
    basket: bool = False
    reason: str = "signal"
    expected: float = np.nan
    fill_probability: float = np.nan
    planning_horizon: int | None = None


@dataclass
class Inventory:
    event: object
    tickers: np.ndarray
    size: np.ndarray = field(init=False)
    basis: np.ndarray = field(init=False)
    mark: np.ndarray = field(init=False)
    opened_ns: np.ndarray = field(init=False)
    clock: pd.Timestamp | None = None
    capital_hours: float = 0.
    peak_capital: float = 0.
    net: float = 0.
    costs: float = 0.

    def __post_init__(self):
        self.size = np.zeros(len(self.tickers), dtype=int)
        self.basis = np.zeros(len(self.tickers))
        self.mark = np.full(len(self.tickers), .5)
        self.opened_ns = np.zeros(len(self.tickers), dtype="int64")

    def advance(self, at):
        if self.clock is not None:
            if at < self.clock:
                raise ValueError("Inventory clock moved backward")
            self.capital_hours += self.basis.sum() * (at - self.clock).total_seconds() / 3600
        self.clock = at


class Replay:
    def __init__(self, strategy, profile, limits, cash, max_quote_age, seed):
        self.strategy, self.profile, self.limits = strategy, profile, limits
        self.cash, self.initial_cash, self.max_quote_age = cash, cash, max_quote_age
        self.rng = np.random.default_rng(seed)
        self.inventory, self.queue, self.sequence = {}, [], count()
        self.orders, self.fills, self.pnl, self.equity, self.positions = [], [], [], [], []
        self.busy = set()

    def identity(self, event):
        return dict(strategy=self.strategy, execution=self.profile.name,
                    evidence=self.profile.mode, day=event.day, event=event.event)

    def register(self, event, tickers):
        self.inventory[event.event] = Inventory(event, tickers)
        self.schedule(event.settled_at, "settle", event.event, None)

    def schedule(self, at, kind, event, payload):
        heapq.heappush(self.queue, (at, next(self.sequence), kind, event, payload))

    def state(self, key):
        inventory = self.inventory[key]
        other = [item for name, item in self.inventory.items() if name != key]
        return State(inventory.size, inventory.basis, self.cash,
                     max_loss_remaining=self.limits.max_loss - sum(
                         worst_loss(item.size, item.basis) for item in other),
                     gross_remaining=self.limits.max_gross - sum(abs(item.size).sum() for item in other))

    def drain(self, at, tapes):
        while self.queue and self.queue[0][0] <= at:
            time, _, kind, key, payload = heapq.heappop(self.queue)
            inventory = self.inventory[key]
            if kind == "settle":
                self.settle(time, inventory)
            elif kind == "exit":
                i, side, quantity = payload
                if inventory.size[i] * side > 0:
                    delta = np.zeros_like(inventory.size)
                    delta[i] = -side * min(quantity, abs(inventory.size[i]))
                    self.submit(time, inventory.event, Action(delta, reason="fixed_exit"), exclusive=False)
            elif kind == "expire":
                self.busy.discard(key)
            elif kind == "passive_fill":
                order, i, quantity, price = payload
                self.passive_fill(time, inventory, tapes, order, i, quantity, price)
            else:
                self.arrive(time, inventory, tapes, payload)

    def submit(self, at, event, action, exclusive=True):
        if exclusive and event.event in self.busy:
            return
        if not np.any(action.delta):
            return
        arrived = at + self.profile.latency
        order = dict(self.identity(event), order_id=len(self.orders), submitted_at=at, arrived_at=arrived,
                     requested=int(abs(action.delta).sum()), filled=0, reason=action.reason,
                     method="passive" if action.passive else "basket" if action.basket else "aggressive",
                     limit=action.limit, horizon=action.holding, planning_horizon=action.planning_horizon,
                     predicted_ev=action.expected,
                     predicted_fill=action.fill_probability, status="pending", hour=at.tz_convert(
                         "America/New_York").hour)
        self.orders.append(order)
        if arrived >= min(event.trading_close, event.settled_at):
            order["status"] = "closed"
            return
        if exclusive:
            self.busy.add(event.event)
        self.schedule(arrived, "arrival", event.event, (action, order))

    def observed_book(self, inventory, tapes, at):
        bids, asks, volumes, stamps = [], [], [], []
        for ticker in inventory.tickers:
            tape = tapes[ticker]
            quote, stamp = tape.quotes([at.value], self.max_quote_age)
            bid, ask, volume, _ = quote[0]
            if self.profile.mode == "theoretical_mark":
                mark = (bid + ask) / 2 if valid_quotes(bid, ask) else tape.last(np.array([at.value]))[0][0]
                bid = ask = mark
            bids.append(bid)
            asks.append(ask)
            volumes.append(volume)
            stamps.append(stamp[0])
        return self.profile.book(np.array(bids), np.array(asks), np.array(volumes)), np.array(stamps)

    def arrive(self, at, inventory, tapes, payload):
        action, order = payload
        key = inventory.event.event
        book, clock = self.observed_book(inventory, tapes, at)
        if action.passive:
            self.rest(at, inventory, tapes, book, action, order)
            return
        self.busy.discard(key)
        delta = action.delta.copy()
        if action.basket:
            if not self.profile.allow_basket or np.any(book.cap < abs(delta)) or np.ptp(clock) != 0:
                order["status"] = "basket_unavailable"
                return
            _, _, _, into, _, fees = book.legs(inventory.size, delta)
            guaranteed = payoff(inventory.size + delta, np.eye(len(delta))).min()
            if np.any(inventory.size) or guaranteed <= (abs(delta) * into + fees).sum():
                order["status"] = "basket_edge_lost"
                return
            self.apply(at, inventory, book, delta, action, order)
        else:
            for i in np.argsort(inventory.size * delta >= 0, kind="stable"):
                desired = min(abs(delta[i]), book.cap[i], self.limits.max_order)
                if not desired:
                    continue
                leg = np.zeros_like(delta)
                for quantity in range(desired, 0, -1):
                    leg[i] = np.sign(delta[i]) * quantity
                    if action.limit is not None:
                        close, _, out, into, _, _ = book.legs(inventory.size, leg)
                        if (close[i] and out[i] < action.limit) or (not close[i] and into[i] > action.limit):
                            continue
                    if self.apply(at, inventory, book, leg, action, order):
                        break
        order["status"] = ("filled" if order["filled"] == order["requested"] else
                           "partial" if order["filled"] else "no_quote_or_capacity")

    def rest(self, at, inventory, tapes, book, action, order):
        key = inventory.event.event
        i = np.flatnonzero(action.delta).item()
        side = np.sign(action.delta[i])
        closing = inventory.size[i] * side < 0
        outcome = -side if closing else side
        direction = -1 if closing else 1
        limit = action.limit
        bid, ask = (book.bid[i], book.ask[i]) if outcome > 0 else (1 - book.ask[i], 1 - book.bid[i])
        # Post-only. A marketable limit at arrival is canceled.
        if not np.isfinite(bid) or not np.isfinite(ask) or (limit <= bid if closing else limit >= ask):
            order["status"] = "post_only_cancel"
            self.busy.discard(key)
            return
        expire = min(at + self.profile.passive_minutes * MINUTE, inventory.event.trading_close)
        tape = tapes[inventory.tickers[i]]
        first, last = np.searchsorted(tape.trade_at, [at.value, expire.value], side="left")
        price = tape.trade_price[first:last]
        side_prices = price if outcome > 0 else 1 - price
        through = direction * (limit - side_prices) > 1e-9
        eligible = through & (tape.trade_side[first:last] == -direction * outcome)
        printed = np.where(eligible, np.nan_to_num(tape.trade_size[first:last]), 0.)
        model_capacity = np.floor(np.cumsum(printed) * self.profile.passive_queue_fraction).astype(int)
        order["status"] = "no_through_print" if not eligible.any() else "queue_unfilled"
        self.schedule(expire, "expire", key, None)
        if model_capacity.size and model_capacity[-1] >= 1 and self.rng.random() < self.profile.passive_fill_chance:
            capacity = model_capacity.clip(max=min(abs(action.delta[i]), self.limits.max_order))
            increments = np.diff(capacity, prepend=0)
            for pos in np.flatnonzero(increments):
                self.schedule(pd.Timestamp(tape.trade_at[first + pos], tz="UTC"), "passive_fill", key,
                              ((action, order), i, increments[pos], limit))

    def passive_fill(self, at, inventory, tapes, payload, i, quantity, price):
        action, order = payload
        market, _ = self.observed_book(inventory, tapes, at)
        side = np.sign(action.delta[i])
        closing = inventory.size[i] * side < 0
        yes_price = price if (side > 0) != closing else 1 - price
        bid = market.bid.copy()
        ask = market.ask.copy()
        bid[i] = ask[i] = yes_price
        cap = np.zeros(len(bid), dtype=int)
        cap[i] = quantity
        maker = Execution(fee_rate=self.profile.maker_rate, slippage=0., impact=0.)
        book = Book(bid, ask, market.mark, cap, maker)
        for q in range(quantity, 0, -1):
            delta = np.zeros_like(inventory.size)
            delta[i] = side * q
            if self.apply(at, inventory, book, delta, action, order):
                order["status"] = "filled" if order["filled"] == order["requested"] else "partial"
                break

    def apply(self, at, inventory, book, delta, action, order):
        state = self.state(inventory.event.event)
        target = state.inventory + delta
        projection = project(state, target[None, :], book, self.limits)
        if not projection.valid[0]:
            return False
        close, entry, out, into, fee_out, fee_in = book.legs(inventory.size, delta)
        inventory.advance(at)
        self.cash += float(projection.cash_change[0])
        for i in np.flatnonzero(delta):
            removed = close[i] * state.average_entry[i]
            pnl = close[i] * out[i] - fee_out[i] - removed
            inventory.net += pnl
            center = book.mark[i] if np.isfinite(book.mark[i]) else inventory.mark[i]
            in_mark = center if delta[i] > 0 else 1 - center
            spread_cost = close[i] * (1 - in_mark - out[i]) + entry[i] * (into[i] - in_mark)
            fees = fee_out[i] + fee_in[i]
            inventory.costs += spread_cost + fees
            exposure = np.sign(inventory.size[i]) if close[i] else np.sign(delta[i])
            price = out[i] if close[i] else into[i]
            side_mark = center if exposure > 0 else 1 - center
            hold_minutes = ((at.value - inventory.opened_ns[i]) / 60e9 if close[i] else np.nan)
            if entry[i] and not inventory.size[i]:
                inventory.opened_ns[i] = at.value
            order["filled"] += int(abs(delta[i]))
            self.fills.append(dict(self.identity(inventory.event), order_id=order["order_id"], at=at,
                                   submitted_at=order["submitted_at"], ticker=inventory.tickers[i],
                                   position=target[i], delta=delta[i], side=exposure, open_qty=entry[i],
                                   close_qty=close[i], price=price, mark=side_mark, fees=fees,
                                   spread_cost=spread_cost, effective_spread=2 * spread_cost / abs(delta[i]),
                                   slippage=(price - (book.ask[i] if exposure > 0 else 1 - book.bid[i])
                                             if entry[i] else (book.bid[i] if exposure > 0 else 1 - book.ask[i]) - price),
                                   net_pnl=pnl, reason=action.reason, method=order["method"],
                                   holding_minutes=hold_minutes))
            if action.holding is not None and entry[i]:
                due = (order["submitted_at"] + action.planning_horizon * MINUTE - self.profile.latency
                       if action.planning_horizon is not None else at + action.holding * MINUTE)
                if due + self.profile.latency < inventory.event.trading_close:
                    self.schedule(due, "exit", inventory.event.event, (i, np.sign(delta[i]), int(entry[i])))
        inventory.size[:] = target
        inventory.basis[:] = projection.basis[0]
        inventory.peak_capital = max(inventory.peak_capital, inventory.basis.sum())
        return True

    def mark(self, at, event, price, probability):
        inventory = self.inventory[event.event]
        inventory.mark[:] = np.where(np.isfinite(price), price, probability)
        equity = self.cash + sum(payoff(v.size, v.mark) for v in self.inventory.values())
        self.equity.append(dict(self.identity(event), at=at, equity=equity, cash=self.cash,
                                deployed=sum(v.basis.sum() for v in self.inventory.values())))
        if np.any(inventory.size):
            payout = payoff(inventory.size, np.eye(len(inventory.size)))
            self.positions.extend(dict(self.identity(event), at=at, winning_ticker=ticker, payoff=value,
                                       net_if_settled=value - inventory.basis.sum())
                                  for ticker, value in zip(inventory.tickers, payout, strict=True))

    def settle(self, at, inventory):
        inventory.advance(at)
        result = (inventory.tickers == inventory.event.winner).astype(float)
        if result.sum() != 1:
            raise ValueError("Official winning ticker missing")
        payout = payoff(inventory.size, result)
        inventory.net += payout - inventory.basis.sum()
        self.cash += payout
        for i in np.flatnonzero(inventory.size):
            size = inventory.size[i]
            value = result[i] if size > 0 else 1 - result[i]
            self.fills.append(dict(self.identity(inventory.event), at=at, ticker=inventory.tickers[i],
                                   position=0, delta=-size, side=np.sign(size), open_qty=0,
                                   close_qty=abs(size), price=value, market_mark=np.nan, fees=0.,
                                   spread_cost=0., net_pnl=abs(size) * value - inventory.basis[i],
                                   reason="official_settlement", method="settlement",
                                   holding_minutes=(at.value - inventory.opened_ns[i]) / 60e9))
        self.pnl.append(dict(self.identity(inventory.event), settled_at=at, net_pnl=inventory.net,
                             gross_pnl=inventory.net + inventory.costs, costs=inventory.costs,
                             deployed_capital=inventory.peak_capital, capital_hours=inventory.capital_hours))
        del self.inventory[inventory.event.event]
