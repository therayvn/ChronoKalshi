"""Historical event replay. The strategy receives current state; fills use delayed tape rows."""

from dataclasses import dataclass, field, replace
import heapq
from zlib import crc32

import numpy as np
import pandas as pd

from .conviction import ConvictionWeights, regime
from .controller import Order, choose, liquidation
from .models import Forecast
from .portfolio import State, payoff, project, worst_loss


@dataclass
class Holding:
    tickers: np.ndarray
    centers: np.ndarray
    size: np.ndarray = field(init=False)
    basis: np.ndarray = field(init=False)
    entry_clock: np.ndarray = field(init=False)
    mark: np.ndarray = field(init=False)
    due: pd.Timestamp | None = None
    costs: float = 0.
    realized: float = 0.
    peak_capital: float = 0.
    capital_hours: float = 0.
    clock: pd.Timestamp | None = None
    liquidation_value: float = 0.
    checkpoint: pd.Timestamp | None = None
    exit_policy: str | None = None
    reference: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.tickers)
        self.size = np.zeros(n, dtype=int)
        self.basis = np.zeros(n)
        self.entry_clock = np.zeros(n)
        self.mark = np.full(n, .5)

    def advance(self, at):
        if self.clock is not None and at < self.clock:
            raise ValueError("Backtest clock moved backward")
        if self.clock is not None:
            self.capital_hours += self.basis.sum() * (at - self.clock).total_seconds() / 3600
        self.clock = at

    @property
    def value(self):
        return payoff(self.size, self.mark)


class Replay:
    def __init__(self, strategy, execution, limits, cash, cfg, seed, contract_limits=None,
                 conviction_weights=ConvictionWeights()):
        self.strategy, self.execution, self.limits = strategy, execution, limits
        self.initial_cash = self.cash = cash
        self.config, self.seed = cfg, seed
        self.contract_limits = contract_limits or {}
        self.conviction_weights = conviction_weights
        self.holdings, self.pending_settlement = {}, []
        self.fills, self.days, self.positions, self.orders, self.equity = [], [], [], [], []
        self._settlements = {}
        self.realized_pnl = 0.

    def state(self, event, at):
        holding = self.holdings[event]
        others = [h for e, h in self.holdings.items() if e != event]
        live = holding.size != 0
        held = float(np.max(at.timestamp() - holding.entry_clock[live], initial=0.)) / 3600
        limits = np.array([self.contract_limits.get(t, self.limits.max_contract) for t in holding.tickers])
        if self.strategy.fixed_quantity:
            limits = np.minimum(limits, 1)
        return State(holding.size.copy(), holding.basis.copy(), self.cash, held,
                     self.limits.max_loss - sum(worst_loss(h.size, h.basis) for h in others),
                     self.limits.max_gross - sum(np.abs(h.size).sum() for h in others),
                     self.realized_pnl, float(sum(h.value - h.basis.sum() for h in self.holdings.values())), limits)

    def fill(self, event, at, book, order, submitted):
        row = self._settlements[event]
        if not submitted <= at < min(row.trading_close, row.settled_at):
            raise ValueError("Execution must follow submission and precede trading close and settlement")
        holding = self.holdings[event]
        holding.advance(at)
        requested = order.target - holding.size
        left = np.minimum(np.abs(requested), book.cap)
        # Release cash from reductions first. Independently reject any partial fill that
        # would leave the portfolio outside its limits.
        ordering = np.argsort((holding.size * requested >= 0).astype(int), kind="stable")
        filled = 0
        for i in ordering:
            quantity = int(left[i])
            if not quantity:
                continue
            old = holding.size[i]
            state = self.state(event, at)
            while quantity:
                delta = np.zeros_like(holding.size)
                delta[i] = np.sign(requested[i]) * quantity
                target = state.inventory + delta
                projection = project(state, target[None], book, self.limits)
                if projection.valid[0]:
                    break
                quantity -= 1
            if not quantity:
                continue
            close, entry, out, into, fee_out, fee_in = book.legs(state.inventory, delta)
            self.cash += projection.cash_change[0]
            removed = close[i] * state.average_entry[i]
            realized = close[i] * out[i] - fee_out[i] - removed if close[i] else 0.
            center = float(book.mark[i]) if np.isfinite(book.mark[i]) else float(holding.mark[i])
            side_mark = center if delta[i] > 0 else 1 - center
            trading_cost = (close[i] * (1 - side_mark - out[i]) + entry[i] * (into[i] - side_mark)
                            + fee_out[i] + fee_in[i])
            held = (at.timestamp() - holding.entry_clock[i]) / 3600 if close[i] else np.nan
            holding.costs += trading_cost
            holding.realized += realized
            self.realized_pnl += realized
            remaining = abs(old) - close[i]
            if entry[i]:
                holding.entry_clock[i] = (remaining * holding.entry_clock[i] + entry[i] * at.timestamp()) / (
                    remaining + entry[i])
            holding.basis[:] = projection.basis[0]
            holding.size[:] = target
            holding.mark[i] = center
            holding.peak_capital = max(holding.peak_capital, holding.basis.sum())
            filled += quantity
            self.fills.append(dict(day=self._settlements[event].day, event=event, at=at, submitted_at=submitted,
                                   ticker=holding.tickers[i], center=holding.centers[i], mark=center, delta=delta[i],
                                   inventory=target[i], entry=int(entry[i]), closed=int(close[i]), fees=fee_out[i] + fee_in[i],
                                   entry_price=into[i], exit_price=out[i], entry_fee=fee_in[i], exit_fee=fee_out[i],
                                   cost=trading_cost, cash_change=projection.cash_change[0], realized_pnl=realized,
                                   holding_hours=held, reason=order.reason, conviction=order.conviction,
                                   expected_net_pnl=order.expected_net_pnl))
        if filled:
            holding.liquidation_value = float(liquidation(holding.size, book)[0])
            self.snapshot(event, at)
        return filled

    def snapshot(self, event, at):
        h = self.holdings[event]
        for ticker, center, quantity, basis, mark in zip(h.tickers, h.centers, h.size, h.basis, h.mark, strict=True):
            self.positions.append(dict(day=self._settlements[event].day, event=event, at=at, ticker=ticker,
                                       center=center, quantity=quantity, basis=basis, mark=mark,
                                       cash=self.cash, capital=h.basis.sum(), risk=worst_loss(h.size, h.basis)))

    def mark_equity(self, at, day):
        holdings = self.holdings.values()
        self.equity.append(dict(day=day, at=at, cash=self.cash,
                                equity=self.cash + sum(h.value for h in holdings),
                                liquidation_lower_bound=self.cash + sum(h.liquidation_value for h in holdings),
                                committed=sum(h.basis.sum() for h in holdings),
                                realized_pnl=self.realized_pnl,
                                unrealized_pnl=sum(h.value - h.basis.sum() for h in holdings)))

    def settle(self, at):
        while self.pending_settlement and self.pending_settlement[0][0] <= at:
            clock, event = heapq.heappop(self.pending_settlement)
            h, row = self.holdings[event], self._settlements[event]
            h.advance(clock)
            win = (h.tickers == row.winner).astype(float)
            if win.sum() != 1:
                raise ValueError("There must be exactly one official YES winner")
            for i in np.flatnonzero(h.size):
                received = abs(h.size[i]) * (win[i] if h.size[i] > 0 else 1 - win[i])
                pnl = received - h.basis[i]
                self.cash += received
                h.realized += pnl
                self.realized_pnl += pnl
                self.fills.append(dict(day=row.day, event=event, at=clock, submitted_at=pd.NaT,
                                       ticker=h.tickers[i], center=h.centers[i], mark=win[i], delta=-h.size[i],
                                       inventory=0, entry=0, closed=abs(h.size[i]), fees=0., cost=0.,
                                       entry_price=0., exit_price=float(win[i] if h.size[i] > 0 else 1 - win[i]),
                                       entry_fee=0., exit_fee=0.,
                                       cash_change=received, realized_pnl=pnl,
                                       holding_hours=(clock.timestamp() - h.entry_clock[i]) / 3600,
                                       reason="official_settlement", conviction=np.nan, expected_net_pnl=np.nan))
            self.days.append(dict(day=row.day, event=event, net_pnl=h.realized, gross_pnl=h.realized + h.costs,
                                  costs=h.costs, committed_capital=h.peak_capital, capital_hours=h.capital_hours))
            h.size[:] = 0
            h.basis[:] = 0
            self.snapshot(event, clock)
            del self.holdings[event]
            self.mark_equity(clock, row.day)

    def replay_day(self, row, frame, tape, forecast, alternative, scenario_source, prior, decision_minutes,
                   *, policy=None):
        count = row.buckets
        event = row.event
        self._settlements[event] = row
        first = frame.iloc[:count]
        self.holdings[event] = Holding(first.ticker.to_numpy(), first.bucket_center.to_numpy())
        heapq.heappush(self.pending_settlement, (row.settled_at, event))
        holding = self.holdings[event]
        if not frame[["event", "decision_at", "ticker"]].equals(tape[["event", "decision_at", "ticker"]]):
            raise ValueError("Execution tape keys differ from decision keys")
        fields = ["bid", "ask", "price", "volume_15", "quote_age"]
        current, future = (x[fields].to_numpy(dtype=float).reshape(-1, count, len(fields)) for x in (frame, tape))
        clocks = frame.decision_at.iloc[::count].tolist()
        fills_at = tape.fill_at.iloc[::count].tolist()
        context = frame.iloc[::count].reindex(columns=["hour", "market_entropy", "market_variance", "wx_regime_heating",
                                                       "wx_KNYC_temperature"]).to_numpy(dtype=float)
        spread = frame.spread.to_numpy(dtype=float).reshape(-1, count)
        settled_eta = frame.expected_settlement_minutes.iloc[::count].to_numpy()
        close_eta = frame.scheduled_close_minutes.iloc[::count].to_numpy()
        p = forecast.probability.reshape(-1, count)
        alt = alternative.probability.reshape(-1, count)
        lo = first.bucket_low.fillna(-np.inf).to_numpy()
        hi = first.bucket_high.fillna(np.inf).to_numpy()
        last_attempt = None
        for ix, (at, fill_at, quotes, execution) in enumerate(zip(clocks, fills_at, current, future, strict=True)):
            self.settle(at)
            if event not in self.holdings:
                break
            holding.advance(at)
            b, a, price, volume, age = quotes.T
            holding.mark = np.where(np.isfinite(price), price, holding.mark)
            book = self.execution.quote(b, a, price, volume, age)
            holding.liquidation_value = float(liquidation(holding.size, book)[0])
            self.mark_equity(at, row.day)
            if self.strategy.mode == "cash":
                continue
            if fill_at >= min(row.trading_close, row.settled_at):
                continue
            checkpoint = holding.checkpoint is not None and at >= holding.checkpoint
            if checkpoint and at < holding.due:
                holding.checkpoint = None
                if holding.exit_policy == "early":
                    mask = holding.size != 0
                    holding.due = row.trading_close
                else:
                    change = (book.mark - holding.reference) * np.sign(holding.size)
                    mask = (change <= -self.config["stop_loss"]) | (change >= self.config["take_profit"])
                order = Order(np.where(mask, 0, holding.size), reason="planned_checkpoint_exit")
            elif holding.due is not None and at >= holding.due:
                if np.any(holding.size):
                    order = Order(np.zeros(count, dtype=int), reason="fixed_horizon_exit")
                else:
                    holding.due = None
                    continue
            else:
                if holding.due is not None and not self.strategy.rebalance_before_exit:
                    continue
                if last_attempt is not None and (at - last_attempt).total_seconds() < 60 * self.strategy.entry_minutes:
                    continue
                # Comparable strategies evaluate whenever a complete price vector has been observed.
                if not np.isfinite(price).all():
                    continue
                if not book.cap.any() or close_eta[ix] <= (fill_at - at).total_seconds() / 60:
                    continue
                if policy is not None:
                    state = self.state(event, at)
                    order = policy(ix, state, book)
                    last_attempt = at
                else:
                    order = self.choose_order(ix, row, context, spread, volume, price, holding, lo, hi,
                                              p, alt, scenario_source, prior, book, at, settled_eta,
                                              close_eta[ix] - (fill_at - at).total_seconds() / 60)
                    last_attempt = at
            submitted_quantity = int(np.abs(order.target - holding.size).sum())
            if not submitted_quantity:
                continue
            self.settle(fill_at)
            if event not in self.holdings:
                break
            fill_book = self.execution.quote(*execution.T)
            executed = self.fill(event, fill_at, fill_book, order, at)
            if executed:
                self.mark_equity(fill_at, row.day)
            self.orders.append(dict(day=row.day, event=event, at=at, requested=submitted_quantity, filled=executed,
                                    fill_at=fill_at,
                                    conviction=order.conviction, expected_net_pnl=order.expected_net_pnl,
                                    chose_horizon=order.minutes, reason=order.reason,
                                    hour=context[ix, 0], regime=regime(context[ix, 3]), spread=float(
                                        np.nanmean(spread[ix])) if np.isfinite(spread[ix]).any() else np.nan))
            if executed and (self.strategy.mode == "fixed" or self.strategy.commit_scenario) and holding.due is None:
                hold = order.minutes
                holding.due = (fill_at + pd.Timedelta(minutes=hold)
                               if hold is not None and order.reason != "hold"
                               else row.trading_close)
                if self.strategy.commit_scenario and order.checkpoint is not None:
                    holding.checkpoint = fill_at + pd.Timedelta(minutes=order.checkpoint)
                    holding.reference = book.mark.copy()
                    holding.exit_policy = order.reason
            elif order.reason == "fixed_horizon_exit" and not self.strategy.retry_exit:
                holding.due = row.trading_close

    def choose_order(self, ix, row, context, spread, volume, price, holding, lo, hi,
                     p, alt, scenario_source, prior, book, at, settled_eta, close_minutes):
        pred = None
        if self.strategy.mode in {"fixed", "mpc"} and scenario_source is not None:
            pred = scenario_source(ix, row, context[ix], price, spread[ix], volume, holding.centers, lo, hi)
        hour, _, _, trend, _ = context[ix]
        finite_spread = spread[ix][np.isfinite(spread[ix])]
        spread_mean = finite_spread.mean() if len(finite_spread) else .1
        key = (int(hour // 4), regime(trend), int(np.digitize(spread_mean, [.02, .06])))
        limits = replace(self.limits, max_order=1) if self.strategy.fixed_quantity else self.limits
        state = self.state(row.event, at)
        hold_hours = max(.0833, settled_eta[ix] / 60) if np.isfinite(settled_eta[ix]) else 24.
        order = choose(self.strategy, state, book, limits, p[ix], alt[ix], pred, self.config, prior.get(key, 0.),
                       hours=hold_hours, minutes_to_close=close_minutes,
                       conviction_weights=self.conviction_weights)
        if self.strategy.mode == "fixed" and order.minutes is None and np.any(order.target != holding.size):
            return replace(order, reason="fixed_settlement")
        return order
    def finish(self):
        self.settle(pd.Timestamp.max.tz_localize("UTC"))
        pnl = sum(r["net_pnl"] for r in self.days)
        if not np.isclose(self.initial_cash + pnl, self.cash):
            raise AssertionError("Realized PnL does not reconcile to final cash")
        tag = {"strategy": self.strategy.name, "execution": self.execution.name}
        return tuple(pd.DataFrame(values).assign(**tag) for values in (
            self.days, self.fills, self.positions, self.orders, self.equity))


def scenario_factory(bank, forecast, n, seed, scenarios):
    if bank is None or n not in bank.donors or not len(bank.donors[n]["rank"]):
        return None
    def draw(i, row, context, price, spread, volume, center, low, high):
        start, stop = i * n, (i + 1) * n
        def section(values):
            return values[start:stop] if values is not None else None
        current = Forecast(section(forecast.probability), section(forecast.mean), volatility=section(forecast.volatility),
                           liquidity=section(forecast.liquidity))
        rng = np.random.default_rng(np.random.SeedSequence([seed, crc32(row.event.encode()), i]))
        return bank.draw((price, spread, volume, context[4], center, low, high), current, context[:3], rng, scenarios)
    return draw
