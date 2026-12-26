"""One-contract experiments and a fill-ledger audit for the conviction replay."""

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .controller import Order
from .dataset import KEY
from .execution import fee
from .portfolio import project
from .research_features import EVENT_FEATURES, MARKET_FIELDS


def aligned_tape(frame, tape, buckets, stride, delay_steps=0):
    if not frame[KEY].equals(tape[KEY]) or len(frame) % buckets:
        raise ValueError("Decision and execution keys are misaligned")
    steps = np.arange(0, len(frame) // buckets, stride)
    # Drop the same trailing decisions across all variants when a delayed tape has no archived row.
    steps = steps[steps + stride - 1 < len(frame) // buckets]
    at = (steps[:, None] * buckets + np.arange(buckets)).ravel()
    take = frame.iloc[at].reset_index(drop=True)
    book = tape.iloc[at + delay_steps * buckets].reset_index(drop=True).copy()
    book[KEY] = take[KEY]
    return take, book


def quote(execution, frame):
    return execution.quote(*(frame[col].to_numpy() for col in ("bid", "ask", "price", "volume_15", "quote_age")))


def one_contract_values(book, side):
    close = book.legs(side, -side)
    entry = book.legs(np.zeros_like(side), side)
    return entry[3] + entry[5], close[2] - close[4]


def opportunities(frame, tape, row, execution, horizon, labels=True):
    """Build both sides on a common clock. An unfilled entry contributes zero net return."""
    base = frame.loc[:, ["day", "decision_at", "ticker", "bucket", "distribution_coverage", *MARKET_FIELDS,
                         *EVENT_FEATURES, "minutes_to_peak"]].copy()
    # A warmer revision has different implications for buckets below and above the market center.
    direction = np.sign(frame.bucket_center - frame.get("market_mean", frame.bucket_center))
    base["observation_toward_bucket"] = direction * frame.get("observation_change", 0.)
    base["run_toward_bucket"] = direction * frame.get("run_change", 0.)
    data = pd.concat([base.assign(side=side) for side in (1, -1)], ignore_index=True)
    for field in ("observation_toward_bucket", "run_toward_bucket"):
        data[field] *= data.side
    data["repricing_signed"] = data.repricing_event * data.history_change_5 * data.side
    data["peak_interaction"] = (data.minutes_to_peak <= 60) * (
        data.observation_toward_bucket + data.run_toward_bucket)
    current = quote(execution, pd.concat([frame, frame], ignore_index=True))
    side = data.side.to_numpy()
    cost, proceeds = one_contract_values(current, side)
    data["persistence_round_trip"] = proceeds - cost
    data["quote_available"] = current.cap > 0
    if not labels or frame.empty:
        return data
    times = pd.DatetimeIndex(frame.decision_at.iloc[::row.buckets])
    submitted_fill = pd.DatetimeIndex(tape.fill_at.iloc[::row.buckets])
    target = submitted_fill + pd.Timedelta(minutes=horizon)
    future = times.searchsorted(target)
    found = future < len(times)
    near = future.clip(max=len(times) - 1)
    endpoint = (near[:, None] * row.buckets + np.arange(row.buckets)).ravel()
    entry = quote(execution, pd.concat([tape, tape], ignore_index=True))
    exit_tape = tape.iloc[endpoint]
    exit_quote = quote(execution, pd.concat([exit_tape, exit_tape], ignore_index=True))
    entry_cost, _ = one_contract_values(entry, side)
    _, exit_proceeds = one_contract_values(exit_quote, side)
    close = min(row.trading_close, row.settled_at)
    filled = (entry.cap > 0) & np.tile(tape.fill_at.lt(close).to_numpy(), 2)
    can_exit = np.tile(np.repeat(found, row.buckets) & exit_tape.fill_at.lt(close).to_numpy(), 2)
    exited = can_exit & (exit_quote.cap > 0)
    # Eligible candidates have a scheduled exit before close. A missing quote at that exit
    # carries the position to settlement, matching the one-attempt replay.
    win = np.tile(frame.win.to_numpy(), 2)
    settlement = np.where(side > 0, win, 1 - win)
    data["eligible"] = can_exit & data.quote_available & data.distribution_coverage.eq(1)
    data["entry_eligible_proxy"] = filled
    data["exit_eligible_proxy"] = exited
    data["round_trip_proxy"] = filled & exited
    data["settlement_net"] = np.where(filled, settlement - entry_cost, 0.)
    data["net"] = np.where(filled, np.where(exited, exit_proceeds, settlement) - entry_cost, 0.)
    data["expected_fill_at"] = np.tile(tape.fill_at.to_numpy(), 2)
    return data


EXEC_FIELDS = (*MARKET_FIELDS, "side")
EVENT_FIELDS = (*EVENT_FEATURES, "minutes_to_peak", "observation_toward_bucket", "run_toward_bucket",
                "repricing_signed", "peak_interaction")


class ExecutableScreen:
    def fit(self, train):
        rows = train.loc[train.eligible]
        if rows.empty:
            raise ValueError("No matched training opportunities with pre-close exits")
        self.return_models, self.quote_models = {}, {}
        for name, fields in (("market", EXEC_FIELDS), ("events", (*EXEC_FIELDS, *EVENT_FIELDS))):
            design = rows.loc[:, fields]
            self.return_models[name] = (fields, make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                                                               Ridge(alpha=100.)).fit(design, rows.net))
        for target in ("entry_eligible_proxy", "exit_eligible_proxy"):
            values = rows[target]
            if target.startswith("exit"):
                values = values.loc[rows.entry_eligible_proxy]
            self.quote_models[target] = (make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                                                       LogisticRegression(C=.05))
                                         .fit(rows.loc[values.index, EXEC_FIELDS], values)
                                         if values.nunique() > 1 else float(values.mean()) if len(values) else 0.)
        flags = rows[["entry_eligible_proxy", "exit_eligible_proxy"]].astype(float)
        flags["exit_eligible_proxy"] = flags.exit_eligible_proxy.where(rows.entry_eligible_proxy)
        self.group_rates = (self.groups(rows).join(flags)
                            .groupby(["hour_group", "spread_group"], observed=True).mean())
        self.rates = flags.mean().fillna(0.)
        self.uncertainty = 0.
        return self

    @staticmethod
    def groups(rows):
        # Hour sin/cos are model inputs. Group by the exchange-local clock for the simple benchmark.
        hour = rows.decision_at.dt.tz_convert("America/New_York").dt.hour
        return pd.DataFrame({"hour_group": hour // 4, "spread_group": np.digitize(rows.spread, [.02, .06])})

    def predict(self, rows):
        data = rows.copy()
        if data.empty:
            for field in ("market", "events", "entry_probability", "exit_probability", "entry_baseline",
                          "exit_baseline", "persistence"):
                data[field] = np.nan
            return data
        rates = self.group_rates.reindex(pd.MultiIndex.from_frame(self.groups(rows))).fillna(self.rates)
        for name, (fields, model) in self.return_models.items():
            data[name] = model.predict(data.loc[:, fields])
        for side in ("entry", "exit"):
            target = f"{side}_eligible_proxy"
            model = self.quote_models[target]
            data[f"{side}_probability"] = (model.predict_proba(data.loc[:, EXEC_FIELDS])[:, 1]
                                             if hasattr(model, "predict_proba") else model)
            data[f"{side}_baseline"] = rates[target].to_numpy()
        data["persistence"] = data.persistence_round_trip * data.entry_baseline
        return data


def make_policy(candidates, buckets, horizon, limits, score_field, buffer=0., turnover=0., rebalance=False,
                position_cap=1, latest_fill=None, close=None, single_entry=True):
    """One entry on a shared opportunity set, with an optional bounded early exit."""
    size = len(candidates) // 2
    values = np.column_stack([candidates[score_field].to_numpy()[:size].reshape(-1, buckets),
                              candidates[score_field].to_numpy()[size:].reshape(-1, buckets)])
    submitted = False

    def decide(ix, state, book):
        nonlocal submitted
        target = state.inventory.copy()
        scores = values[ix].copy()
        scores[~np.tile(book.cap >= position_cap, 2) | ~np.isfinite(scores)] = -np.inf
        live = np.flatnonzero(target)
        if len(live):
            i = live[0]
            side = int(np.sign(target[i]))
            # A fixed-exit position is allowed one early liquidation; no flips.
            j = ix * buckets + i + (0 if side == 1 else size)
            out = values[ix, i + (0 if side == 1 else buckets)] - candidates.persistence_round_trip.iat[j]
            if rebalance and book.cap[i] >= abs(target[i]) and np.isfinite(out) and out < -buffer - turnover:
                target[i] = 0
                return Order(target, reason="early_reduce")
            return Order(target)
        if (submitted and single_entry) or (latest_fill is not None and latest_fill[ix] >= close):
            return Order(target)
        target_rows = np.concatenate([np.eye(buckets, dtype=int), -np.eye(buckets, dtype=int)]) * position_cap
        scores[~project(state, target_rows, book, limits).valid] = -np.inf
        best = int(scores.argmax())
        if scores[best] <= buffer + turnover:
            return Order(target)
        submitted = True
        return Order(target_rows[best], horizon, expected_net_pnl=position_cap * scores[best], reason="screen_entry")

    return decide


def audit_fills(fills, days, events, initial_cash, execution=None):
    """Rebuild signed inventory, lot basis and cash independently from fill leg prices."""
    events = events.set_index("event")
    cash = initial_cash
    inventory, basis = {}, {}
    realized = dict.fromkeys(days.event, 0.)
    costs = dict.fromkeys(days.event, 0.)
    for fill in fills.itertuples(index=False):
        key = (fill.event, fill.ticker)
        current = inventory.get(key, 0)
        paid = basis.get(key, 0.)
        opened, closed = fill.entry, fill.closed
        row = events.loc[fill.event]
        if fill.reason == "official_settlement":
            expected_exit = float((fill.ticker == row.winner) == (current > 0))
            if fill.at != row.settled_at or opened or closed != abs(current) or fill.exit_price != expected_exit:
                raise AssertionError("Invalid settlement payout or inventory")
        elif not fill.submitted_at <= fill.at < min(row.trading_close, row.settled_at):
            raise AssertionError("Fill outside the executable clock")
        if fill.reason != "official_settlement":
            expected_closed = min(abs(current), abs(fill.delta)) if current * fill.delta < 0 else 0
            if closed != expected_closed or opened + closed != abs(fill.delta):
                raise AssertionError("Fill has inconsistent closing or opening quantity")
            if execution is not None:
                if not (np.isclose(fill.entry_fee, fee(execution.fee_rate, opened, fill.entry_price))
                        and np.isclose(fill.exit_fee, fee(execution.fee_rate, closed, fill.exit_price))):
                    raise AssertionError("Execution fees do not reconcile")
            mark = fill.mark if fill.delta > 0 else 1 - fill.mark
            costs[fill.event] += (closed * (1 - mark - fill.exit_price)
                                  + opened * (fill.entry_price - mark) + fill.entry_fee + fill.exit_fee)
        debited = opened * fill.entry_price + fill.entry_fee
        credited = closed * fill.exit_price - fill.exit_fee
        removed = closed * paid / abs(current) if current else 0.
        change = credited - debited
        cash += change
        inventory[key] = current + fill.delta
        basis[key] = paid - removed + debited
        realized[fill.event] += credited - removed
        if (cash < -1e-7 or inventory[key] != fill.inventory or not np.isclose(change, fill.cash_change)
                or not np.isclose(credited - removed, fill.realized_pnl)):
            raise AssertionError("Fill ledger does not reconcile cash, inventory or realized P&L")
    if (any(inventory.values()) or not np.allclose(days.event.map(realized), days.net_pnl)
            or not np.allclose(days.event.map(costs), days.costs)
            or not np.allclose(days.event.map(realized) + days.event.map(costs), days.gross_pnl)):
        raise AssertionError("Residual inventory or inconsistent event P&L")
    return dict(checked_fills=len(fills), checked_dates=len(days), reconstructed_cash=cash)
