"""Small pre-specified portfolio probes on archived quote endpoints."""

from itertools import combinations

import numpy as np
import pandas as pd

from ..conviction.execution import fee
from ..mioe.probability import basket_timeline
from .models import REGIMES, correlation, regimes


STRATEGIES = {
    "Adjacent residual": "Statistical arbitrage hypothesis",
    "Correlation anomaly": "Statistical arbitrage hypothesis",
    "Factor-hedged residual": "Statistical arbitrage hypothesis",
    "Uncertainty": "Distribution-shape exposure",
    "Random entry": "Control",
}


def portfolios(width):
    eye = np.eye(width)
    neighbors = np.array([eye[i] - eye[i + 1] for i in range(width - 1)])
    # Include two spread pairs with distinct legs for approximate multi-factor hedges.
    spreads = np.array([eye[i] + eye[j] - eye[k] - eye[l]
                        for i, j in combinations(range(width), 2)
                        for k, l in combinations(range(width), 2) if len({i, j, k, l}) == 4])
    return neighbors, spreads


def prices_for(side, bid, ask, stamps, buffer, *, closing=False):
    active = side != 0
    if not active.any() or not (np.isfinite(bid[active]) & np.isfinite(ask[active])).all():
        return None
    # Same archived candle endpoint for every leg. Standing sizes and atomic fills are unobserved.
    if np.unique(stamps[active]).size != 1:
        return None
    if closing:
        price = np.where(side[active] > 0, bid[active], 1 - ask[active]) - buffer
    else:
        price = np.where(side[active] > 0, ask[active], 1 - bid[active]) + buffer
    return price.clip(0, 1)


def execute(side, sample, row, rate, buffer):
    entry = prices_for(side, sample.arrival_bid[row], sample.arrival_ask[row],
                       sample.arrival_quote[row], buffer)
    if entry is None:
        return np.nan, np.nan, np.nan, np.nan
    active = side != 0
    qty = np.abs(side[active])
    cost = (entry * qty + fee(rate, qty, entry)).sum()
    payout = (np.where(side[active] > 0, sample.win[row, active], ~sample.win[row, active]) * qty).sum()
    settlement = payout - cost
    exit_ = prices_for(side, sample.exit_bid[row], sample.exit_ask[row],
                       sample.exit_quote[row], buffer, closing=True)
    markout = np.nan if exit_ is None else (exit_ * qty - fee(rate, qty, exit_)).sum() - cost
    return cost, settlement, markout, markout if np.isfinite(markout) else settlement


def backtest(sample, forecasts, horizon, execution, seed):
    frame = sample.features.reset_index(drop=True)
    n = sample.p.shape[1]
    adjacent, spreads = portfolios(n)
    all_spreads = np.vstack([adjacent, -adjacent, spreads])
    rho = correlation(forecasts["EWMA"])
    baseline = correlation(forecasts["Static"])
    i = np.arange(n - 1)
    anomaly = np.abs(rho[:, i, i + 1] - baseline[:, i, i + 1])
    residual_signal = -(sample.residual @ adjacent.T)
    side_exposure = np.einsum("pi,nif->npf", all_spreads, sample.exposure)
    neutral = -(sample.residual @ all_spreads.T) - .08 * np.linalg.norm(side_exposure, axis=-1)
    # Positive scale exposure, with a cost for first-order location, skew and tail shifts.
    uncertainty = side_exposure[:, :, 1] - .8 * np.linalg.norm(side_exposure[:, :, [0, 2, 3]], axis=-1)
    rng = np.random.default_rng(seed)
    policy_regime = np.asarray(REGIMES)[regimes(sample)]
    rows = []
    for day, index in frame.groupby("day").indices.items():
        base = index[(frame.hour.iloc[index].between(8, 15).to_numpy())
                     & (frame.close_minutes.iloc[index].to_numpy() > horizon + 2)
                     & frame.valid_history.iloc[index].to_numpy()
                     & (frame.coverage.iloc[index].to_numpy() >= 2/3)]
        random_row = rng.choice(base) if len(base) else None
        for name, classification in STRATEGIES.items():
            chosen = None
            for row in ([random_row] if name == "Random entry" and random_row is not None else base):
                live = np.isfinite(sample.ask[row]) & np.isfinite(sample.bid[row])
                if name in ("Adjacent residual", "Correlation anomaly", "Random entry"):
                    live_pair = live[:-1] & live[1:] & (sample.quote[row, :-1] == sample.quote[row, 1:])
                    signal = residual_signal[row]
                    if name == "Random entry" and live_pair.any():
                        side = adjacent[rng.choice(np.flatnonzero(live_pair))] * rng.choice([-1, 1])
                        chosen = (row, side)
                        break
                    mask = live_pair & (np.abs(signal) >= .012)
                    if name == "Correlation anomaly":
                        mask &= anomaly[row] >= .25
                    if mask.any() and name != "Random entry":
                        pair = np.argmax(np.where(mask, np.abs(signal), -np.inf))
                        chosen = (row, adjacent[pair] * np.sign(signal[pair]))
                        break
                else:
                    active = all_spreads != 0
                    first = active.argmax(axis=1)
                    same = np.all(~active | (sample.quote[row] == sample.quote[row, first, None]), axis=1)
                    valid = same & np.all(~active | live, axis=1)
                    score = neutral[row] if name == "Factor-hedged residual" else uncertainty[row]
                    if name == "Factor-hedged residual":
                        valid &= active.sum(axis=1) >= 4
                    if np.any(valid & (score >= .015)):
                        chosen = (row, all_spreads[np.argmax(np.where(valid, score, -np.inf))])
                        break
            if chosen is None:
                rows.append(dict(day=day, horizon=horizon, strategy=name, classification=classification,
                                 attempted=False, filled=False))
                continue
            row, side = chosen
            # One tick of latency is in the panel. One contract per leg, with explicit buffer.
            rate = execution["taker_rate"]
            buffer = execution["slippage"] + execution["impact"]
            capital, settlement, markout, pnl = execute(side, sample, row, rate, buffer)
            _, _, _, stress = execute(side, sample, row, 1.5 * rate, 2 * buffer)
            gross_markout = side @ sample.move[row] if np.isfinite(sample.move[row]).all() else np.nan
            rows.append(dict(day=day, horizon=horizon, strategy=name, classification=classification,
                             attempted=True, filled=np.isfinite(capital), decision_at=frame.at[row, "at"],
                             regime=policy_regime[row], capital=capital, settlement=settlement, markout=markout,
                             pnl=pnl, stress=stress, gross_markout=gross_markout,
                             exposure=float(np.linalg.norm(side @ sample.exposure[row]))))
    return pd.DataFrame(rows)


def complete_sets(path, execution):
    panel = pd.read_parquet(path, columns=["bucket", "exec_bid", "exec_ask", "quote_ns", "reference"])
    n = panel.bucket.nunique()
    bid, ask, timestamp, ref = (panel[name].to_numpy().reshape(-1, n)
                                for name in ("exec_bid", "exec_ask", "quote_ns", "reference"))
    valid = np.isfinite(ref).all(axis=1)
    net = basket_timeline(bid, ask, timestamp, execution["taker_rate"],
                          buffer=execution["slippage"] + execution["impact"])
    # Repeated minute marks for a candle are one opportunity.
    unique = np.r_[True, timestamp[1:, 0] != timestamp[:-1, 0]]
    quotes = np.isfinite(net).all(axis=1) & unique
    return dict(day=path.stem, minute_rows=len(ref), complete_reference=int(valid.sum()),
                reference_outside_1c=int((valid & (np.abs(ref.sum(axis=1) - 1) > .01)).sum()),
                synchronized_sets=int(quotes.sum()), positive_yes=int((quotes & (net[:, 0] > 0)).sum()),
                positive_no=int((quotes & (net[:, 1] > 0)).sum()),
                best_yes=net[quotes, 0].max() if quotes.any() else np.nan,
                best_no=net[quotes, 1].max() if quotes.any() else np.nan)
