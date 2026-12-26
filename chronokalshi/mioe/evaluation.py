"""Date-level financial, execution, and probabilistic comparisons."""

import numpy as np
import pandas as pd


def block_interval(values, config, seed=42):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return np.nan, np.nan, np.nan
    width = min(config["block_days"], n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(config["bootstrap_draws"], int(np.ceil(n / width))))
    ids = ((starts[:, :, None] + np.arange(width)) % n).reshape(len(starts), -1)[:, :n]
    means = values[ids].mean(axis=1)
    centered = means - values.mean()
    pvalue = (1 + (abs(centered) >= abs(values.mean())).sum()) / (len(means) + 1)
    return *np.quantile(means, [.025, .975]), pvalue


def holm(pvalues):
    values = np.asarray(pvalues, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    ordered = valid[np.argsort(values[valid])]
    adjusted = np.full(len(values), np.nan)
    adjusted[ordered] = np.maximum.accumulate(values[ordered] * np.arange(len(ordered), 0, -1)).clip(0, 1)
    return adjusted


def financial(pnl, fills, orders, equity, settings):
    rows = []
    execution = []
    initial = settings["portfolio"]["initial_cash"]
    for (strategy, profile), days in pnl.groupby(["strategy", "execution"]):
        days = days.sort_values("day")
        net = days.net_pnl.to_numpy()
        gross = days.gross_pnl.to_numpy()
        lower, upper, pvalue = block_interval(net, settings["evaluation"])
        negative = net[net < 0]
        tail = max(1, int(np.ceil(.1 * len(net))))
        deploy = days.deployed_capital.sum()
        fill = fills.loc[fills.strategy.eq(strategy) & fills.execution.eq(profile)]
        order = orders.loc[orders.strategy.eq(strategy) & orders.execution.eq(profile)]
        exchange = fill.loc[fill.method.ne("settlement")]
        turnover = float((exchange.open_qty + exchange.close_qty).sum())
        qty = exchange.open_qty.sum()
        curve = equity.loc[equity.strategy.eq(strategy) & equity.execution.eq(profile)].equity.to_numpy()
        nav = np.r_[initial, curve]
        drawdown = nav - np.maximum.accumulate(nav)
        risk = np.std(net, ddof=1) if len(net) > 1 else np.nan
        downside = np.sqrt(np.square(np.minimum(net, 0)).mean())
        rows.append(dict(strategy=strategy, execution=profile, days=len(days),
                         active_days=int(days.deployed_capital.gt(0).sum()), gross_pnl=gross.sum(), net_pnl=net.sum(),
                         costs=days.costs.sum(), net_per_day=net.mean(), lower=lower, upper=upper, pvalue=pvalue,
                         return_on_deployed=net.sum() / deploy if deploy else np.nan, daily_volatility=risk,
                         sharpe=np.sqrt(365) * net.mean() / risk if risk else np.nan,
                         sortino=np.sqrt(365) * net.mean() / downside if downside else np.nan,
                         max_drawdown=drawdown.min(), profit_factor=net[net > 0].sum() / -negative.sum()
                         if len(negative) else np.nan, turnover=turnover, capital_utilization=deploy / len(net) / initial,
                         realized_per_contract=net.sum() / qty if qty else np.nan,
                         mean_predicted_ev=order.predicted_ev.mean(), downside=downside, cvar_10=-np.sort(net)[:tail].mean()))
        for method, subset in order.groupby("method"):
            realized = exchange.loc[exchange.method.eq(method)]
            requested, filled = subset.requested.sum(), subset.filled.sum()
            execution.append(dict(strategy=strategy, execution=profile, method=method, submitted=len(subset),
                                  requested=requested, filled=filled, fill_rate=filled / requested,
                                  fees=realized.fees.sum(), effective_spread=realized.effective_spread.mean(),
                                  spread_capture=-realized.spread_cost.sum(), slippage=realized.slippage.mean(),
                                  markout_15=realized.get("markout_15", pd.Series(dtype=float)).mean(),
                                  adverse_selection=-realized.get("markout_15", pd.Series(dtype=float)).mean()))
    summary = pd.DataFrame(rows)
    if len(summary):
        summary["holm_pvalue"] = holm(summary.pvalue)
    return summary, pd.DataFrame(execution)


def paired(pnl, comparisons, settings):
    rows = []
    for first, second in comparisons:
        data = pnl.loc[pnl.execution.eq("base") & pnl.strategy.isin((first, second))]
        pivot = data.pivot(index="day", columns="strategy", values="net_pnl").sort_index()
        if first not in pivot or second not in pivot:
            continue
        delta = (pivot[first] - pivot[second]).dropna()
        if delta.empty:
            continue
        lower, upper, pvalue = block_interval(delta, settings["evaluation"])
        rows.append(dict(strategy=first, comparator=second, days=len(delta), net_delta=delta.sum(),
                         delta_per_day=delta.mean(), lower=lower, upper=upper, pvalue=pvalue))
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["holm_pvalue"] = holm(frame.pvalue)
    return frame


def select_components(summary, comparisons):
    """Gate both components on prior-date economics and multiplicity."""
    summary = summary.loc[summary.execution.eq("base")].set_index("strategy")
    eligible = comparisons.loc[(comparisons.lower > 0) & (comparisons.holm_pvalue < .05)]
    choices = {}
    for family, names in {
        "transition": {"MIOE-1": "all", "MIOE-1 market only": "market", "MIOE-1 plus Crazy 8": "crazy8"},
        "calibration": {"MIOE-2": "logit_all", "MIOE-2 GAM": "gam_all", "MIOE-2 LightGBM": "lightgbm_all",
                        "MIOE-2 neural": "neural_all"},
    }.items():
        viable = [name for name in names if name in eligible.strategy.values
                  and summary.loc[name, "lower"] > 0 and summary.loc[name, "active_days"] >= 10]
        best = max(viable, key=lambda name: summary.loc[name, "net_pnl"]) if viable else None
        choices[family] = names.get(best)
    return choices["transition"], choices["calibration"] or "market"


def settlement_metrics(frame, probabilities):
    truth = frame.win.to_numpy(float)
    widths = np.diff(frame.bucket_center.to_numpy(float))
    trade_date = frame.day.iloc[0]
    rows = []
    for model, p in probabilities.items():
        if not np.isfinite(p).all():
            continue
        squared = np.square(np.cumsum(p - truth)[:-1])
        rows.append(dict(day=trade_date, decision_at=frame.decision_at.iloc[0], model=model,
                         hour=frame.hour.iloc[0], brier=np.square(p - truth).sum(),
                         rps=squared.sum(), crps_bucket_centers_f=squared @ widths,
                         log_loss=-np.log(np.clip(p[truth.astype(bool)].item(), 1e-12, 1))))
    return rows


def transition_metrics(frame, predictions):
    ref = frame.reference.to_numpy(float)
    rows = []
    for group, horizons in predictions.items():
        for h, prediction in horizons.items():
            realized = frame[f"y_mark_{h}"].to_numpy(float)
            liquid = frame[f"y_liquid_{h}"].to_numpy(float)
            spread = (frame[f"y_ask_{h}"] - frame[f"y_bid_{h}"]).to_numpy(float)
            volume = frame[f"y_volume_{h}"].to_numpy(float)
            valid = np.isfinite(realized) & np.isfinite(ref)
            available = np.isfinite(liquid)
            has_spread = np.isfinite(spread)
            has_volume = np.isfinite(volume)
            if not (valid.any() or available.any()):
                continue
            rows.append(dict(day=frame.day.iloc[0], decision_at=frame.decision_at.iloc[0], group=group, horizon=h,
                             observations=int(valid.sum()), mae=mean_or_nan(abs(prediction.mark - realized)[valid]),
                             persistence_mae=mean_or_nan(abs(ref - realized)[valid]),
                             direction_accuracy=mean_or_nan((np.sign(prediction.mark - ref) ==
                                                            np.sign(realized - ref))[valid]),
                             coverage_80=mean_or_nan(((realized >= prediction.lower) &
                                                      (realized <= prediction.upper))[valid & np.isfinite(
                                                          prediction.lower)]),
                             availability_brier=mean_or_nan((prediction.available - liquid)[available] ** 2),
                             spread_mae=mean_or_nan(abs(prediction.spread - spread)[has_spread]),
                             volume_mae=mean_or_nan(abs(prediction.volume - volume)[has_volume])))
    return rows


def mean_or_nan(values):
    return values.mean() if len(values) else np.nan


def ev_calibration(orders, fills):
    """Settlement/exit PnL attribution by FIFO lot, including unfilled orders."""
    if orders.empty or fills.empty:
        return pd.DataFrame()
    identifiers = ["strategy", "execution", "day", "order_id"]
    pnl = {}
    trades = fills.sort_values("at", kind="stable")
    for _, group in trades.groupby(["strategy", "execution", "day", "ticker"], sort=False):
        lots = []
        for row in group.itertuples(index=False):
            price = float(row.price)
            if row.open_qty:
                key = tuple(getattr(row, field) for field in identifiers)
                lots.append([row.open_qty, price + row.fees / row.open_qty, key])
            if row.close_qty:
                close_fee = row.fees / row.close_qty
                remaining = row.close_qty
                while remaining and lots:
                    qty = min(remaining, lots[0][0])
                    _, basis, order = lots[0]
                    pnl[order] = pnl.get(order, 0.) + qty * (price - close_fee - basis)
                    lots[0][0] -= qty
                    remaining -= qty
                    if not lots[0][0]:
                        lots.pop(0)
    base = orders.loc[orders.predicted_ev.notna()].copy()
    base["realized_pnl"] = [pnl.get(key, 0.) for key in base[identifiers].itertuples(index=False, name=None)]
    base["attribution"] = np.where(base.reason.isin(("reduce", "passive_reduce")), "exit", "entry")
    # An exit's realized action value requires a counterfactual hold, and is
    # intentionally excluded from an order-entry PnL calibration.
    return base.loc[base.attribution.eq("entry")]
