"""Forecast and economic metrics with settlement-date level uncertainty."""

import numpy as np
import pandas as pd

from . import HORIZONS
from .models import Q, estimated_round_trip


def forecast_tables(frame, forecast, name, execution, *, settlement_only=False, complete_only=True):
    base = frame[["day", "decision_at", "ticker", "bucket", "hour", "win", "price", "market_probability",
                  "distribution_coverage", "execution_source"]].copy()
    base["forecast"] = forecast.probability
    base["model"] = name
    common = base.distribution_coverage.eq(1)
    selected = (base.loc[common] if complete_only else base).copy()
    selected["brier"] = (selected.forecast - selected.win) ** 2
    selected["log_loss"] = -selected.win * np.log(selected.forecast.clip(1e-12, 1))
    grp = selected.groupby("decision_at", sort=False)
    difference = grp.forecast.cumsum() - grp.win.cumsum()
    selected["crps"] = (difference ** 2) * frame.bucket_center.diff().shift(-1).clip(lower=0).where(
        ~frame.decision_at.ne(frame.decision_at.shift(-1)), 0.)
    scores = (selected.groupby(["day", "decision_at", "hour"], as_index=False)
              .agg(brier=("brier", "sum"), log_loss=("log_loss", "sum"), crps=("crps", "sum"))
              .assign(model=name))
    if settlement_only:
        return base, scores, pd.DataFrame()
    mark = []
    cost = estimated_round_trip(frame, execution["fee_rate"], execution["slippage"])
    for i, h in enumerate(HORIZONS):
        y = frame[f"markout_{h}"].to_numpy()
        mean = forecast.mean[:, i]
        valid = common.to_numpy() & np.isfinite(y) & np.isfinite(mean)
        data = base.loc[valid, ["day", "decision_at", "ticker", "price", "model"]].copy()
        data["horizon"] = h
        data["actual"] = y[valid]
        data["predicted"] = mean[valid]
        data["future_price"] = frame.loc[valid, f"price_{h}"].to_numpy()
        data["predicted_price"] = (data.price + data.predicted).clip(0, 1)
        data["error"] = data.predicted - data.actual
        data["direction_correct"] = np.sign(data.predicted) == np.sign(data.actual)
        data["break_even_cost"] = cost[valid]
        data["positive_net_actual"] = data.actual > data.break_even_cost
        if forecast.quantiles is not None:
            for q, pred in zip(Q, forecast.quantiles[valid, i].T, strict=True):
                data[f"q{round(q * 100)}"] = pred
            data["positive_after_cost"] = forecast.positive_after_cost[valid, i]
            data["conditional_uncertainty"] = forecast.uncertainty[valid, i]
        if forecast.volatility is not None:
            data["predicted_volatility"] = forecast.volatility[valid, i]
            data["actual_volatility"] = frame.loc[valid, f"volatility_{h}"].to_numpy()
        if forecast.liquidity is not None:
            data["predicted_volume"] = forecast.liquidity[valid, i]
            data["actual_volume"] = frame.loc[valid, f"volume_15_{h}"].to_numpy()
        mark.append(data)
    return selected.drop(columns=["brier", "log_loss", "crps"]), scores, pd.concat(mark, ignore_index=True)


def forecast_summary(scores, markouts):
    metrics = scores.groupby("model", as_index=False).agg(
        settlement_days=("day", "nunique"), decisions=("brier", "size"), brier=("brier", "mean"),
        crps=("crps", "mean"), log_loss=("log_loss", "mean"))
    mark = markouts.assign(abs_error=markouts.error.abs(), sq_error=markouts.error ** 2,
                            abs_persistence=markouts.actual.abs(), sq_persistence=markouts.actual ** 2)
    for q in (10, 50, 90):
        key = f"q{q}"
        if key in mark:
            mark[f"coverage_{q}"] = (mark.actual <= mark[key]).where(mark[key].notna())
    agg = dict(days=("day", "nunique"), observations=("day", "size"), mae=("abs_error", "mean"),
               mse=("sq_error", "mean"), persistence_mae=("abs_persistence", "mean"),
               persistence_mse=("sq_persistence", "mean"), direction=("direction_correct", "mean"))
    if "positive_after_cost" in mark:
        mark["positive_net_sq_error"] = (mark.positive_after_cost - mark.positive_net_actual) ** 2
        agg["positive_net_brier"] = ("positive_net_sq_error", "mean")
        agg.update({f"coverage_{q}": (f"coverage_{q}", "mean") for q in (10, 50, 90)})
    for label in ("volatility", "volume"):
        if f"predicted_{label}" in mark:
            mark[f"{label}_error"] = (mark[f"predicted_{label}"] - mark[f"actual_{label}"]).abs()
            agg[f"{label}_mae"] = (f"{label}_error", "mean")
    by_h = mark.groupby(["model", "horizon"], as_index=False).agg(**agg)
    by_h["rmse"] = np.sqrt(by_h.mse)
    by_h["persistence_rmse"] = np.sqrt(by_h.persistence_mse)
    by_h["mae_skill"] = 1 - by_h.mae / by_h.persistence_mae.replace(0, np.nan)
    return metrics, by_h


def aggregate_markouts(daily):
    keys = ["model", "horizon"]
    fields = [k for k in daily.select_dtypes(include="number") if k not in {*keys, "days", "observations"}]
    aggregates = {k: (k, "mean") for k in fields if k not in {"rmse", "persistence_rmse", "mae_skill"}}
    result = daily.groupby(keys, as_index=False).agg(days=("day", "nunique"), observations=("observations", "sum"),
                                                      **aggregates)
    result["rmse"] = np.sqrt(result.mse)
    result["persistence_rmse"] = np.sqrt(result.persistence_mse)
    result["mae_skill"] = 1 - result.mae / result.persistence_mae.replace(0, np.nan)
    return result


def block_interval(daily, draws, rng, block_days=1):
    values = np.asarray(daily, dtype=float)
    if len(values) < 2:
        return (np.nan, np.nan)
    width = min(block_days, len(values))
    count = (len(values) + width - 1) // width
    starts = rng.integers(0, len(values), size=(draws, count, 1))
    indices = (starts + np.arange(width)) % len(values)
    sample = values[indices.reshape(draws, -1)[:, :len(values)]].mean(axis=1)
    return tuple(np.quantile(sample, [.025, .975]))


def paired_intervals(scores, markouts, draws, seed):
    rng = np.random.default_rng(seed)
    data = []
    settlement = scores.groupby(["day", "model"])[["brier", "crps", "log_loss"]].mean()
    for key in settlement:
        comparison = settlement[key].unstack("model")
        for name in comparison:
            errors = (comparison[name] - comparison["consensus"]).dropna()
            lower, upper = block_interval(errors, draws, rng)
            data.append(dict(model=name, metric=key, horizon="settlement", days=len(errors),
                             delta=errors.mean(), lower=lower, upper=upper))
    mark = markouts.assign(delta=markouts.mae - markouts.persistence_mae)
    group = mark.set_index(["model", "horizon", "day"]).delta
    for (name, h), errors in group.groupby(level=[0, 1]):
        lower, upper = block_interval(errors, draws, rng)
        data.append(dict(model=name, metric="mae", horizon=str(h), days=len(errors),
                         delta=errors.mean(), lower=lower, upper=upper))
    return pd.DataFrame(data)


def attribution(days, scores, markouts, draws, seed):
    rng = np.random.default_rng(seed)
    market = scores.groupby(["day", "model"]).brier.mean().unstack()
    price = markouts.groupby(["day", "model"]).mae.mean().unstack()
    finance = days.loc[days.execution.eq("bid_ask")].pivot(index="day", columns="strategy", values="net_pnl")
    pairs = [
        (market, "settlement_brier", "market calibration", "calibration", "consensus"),
        (market, "settlement_brier", "market history", "residual_market", "residual_market_snapshot"),
        (market, "settlement_brier", "central weather and NWP", "residual_local", "residual_market"),
        (market, "settlement_brier", "nearby stations", "residual_full", "residual_local"),
        (price, "markout_mae", "fundamental markouts", "markout_full", "markout_market"),
        (finance, "net_pnl", "position sizing", "static_single_leg", "static_unit"),
        (finance, "net_pnl", "portfolio shape", "static_gru", "static_single_leg"),
        (finance, "net_pnl", "entry timing", "static_gru", "static_hourly"),
        (finance, "net_pnl", "fixed-horizon exits", "fixed_gru", "static_gru"),
        (finance, "net_pnl", "stochastic MPC and rebalancing", "mpc_gru", "fixed_gru"),
    ]
    for strategy in ("static_gru", "fixed_gru", "mpc_gru"):
        scenarios = days.loc[days.strategy.eq(strategy)].pivot(index="day", columns="execution", values="net_pnl")
        for execution in set(scenarios) - {"bid_ask"}:
            pairs.append((scenarios, "net_pnl", f"{strategy} execution sensitivity", execution, "bid_ask"))
    rows = []
    for table, metric, component, changed, control in pairs:
        if changed not in table or control not in table:
            continue
        delta = (table[changed] - table[control]).dropna()
        lower, upper = block_interval(delta, draws, rng)
        rows.append(dict(component=component, metric=metric, treatment=changed, control=control,
                         days=len(delta), mean_delta=delta.mean(), lower=lower, upper=upper))
    return pd.DataFrame(rows)


def financial(days, fills, orders, equity, initial_cash, draws, seed):
    rng = np.random.default_rng(seed)
    rows, curves = [], []
    for (strategy, execution), daily in days.groupby(["strategy", "execution"], sort=False):
        daily = daily.sort_values("day").copy()
        positions = fills.loc[fills.strategy.eq(strategy) & fills.execution.eq(execution)] if len(fills) else fills
        requests = orders.loc[orders.strategy.eq(strategy) & orders.execution.eq(execution)] if len(orders) else orders
        p = daily.net_pnl.to_numpy()
        daily["equity"] = initial_cash + np.cumsum(p)
        high = np.maximum.accumulate(np.r_[initial_cash, daily.equity])[1:]
        daily["drawdown"] = daily.equity - high
        marks = equity.loc[equity.strategy.eq(strategy) & equity.execution.eq(execution)].sort_values("at", kind="stable")
        marked = marks.equity
        intraday_drawdown = marked.to_numpy() - np.maximum.accumulate(np.r_[initial_cash, marked])[1:]
        liquidation = marks.get("liquidation_lower_bound", marked).to_numpy()
        liquidation_drawdown = liquidation - np.maximum.accumulate(np.r_[initial_cash, liquidation])[1:]
        r = p / np.r_[initial_cash, daily.equity.to_numpy()[:-1]]
        downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
        std = r.std(ddof=1) if len(r) > 1 else 0.
        losses = p[p < 0]
        cap, hours = daily.committed_capital.sum(), daily.capital_hours.sum()
        lower, upper = block_interval(p, draws, rng)
        closes = positions.loc[positions.closed.gt(0)] if len(positions) else positions
        executed = requests.loc[requests.filled.gt(0)] if len(requests) else requests
        trade_days = executed.day.nunique() if len(executed) else 0
        filled_legs = positions.loc[positions.reason.ne("official_settlement")] if len(positions) else positions
        traded = closes.closed.sum() if len(closes) else 0
        rows.append(dict(strategy=strategy, execution=execution, days=len(daily), gross_pnl=daily.gross_pnl.sum(),
                         net_pnl=p.sum(), pnl_per_day_ci_lower=lower, pnl_per_day_ci_upper=upper,
                         pnl_per_committed=p.sum() / cap if cap else np.nan,
                         pnl_per_capital_hour=p.sum() / hours if hours else np.nan,
                         max_drawdown=min(0., np.min(intraday_drawdown, initial=0.)),
                         liquidation_proxy_drawdown=min(0., np.min(liquidation_drawdown, initial=0.)),
                         realized_close_drawdown=daily.drawdown.min(),
                         daily_sharpe=np.sqrt(252) * r.mean() / std if std else np.nan,
                         daily_sortino=np.sqrt(252) * r.mean() / downside if downside else np.nan,
                         profit_factor=p[p > 0].sum() / -losses.sum() if len(losses) else np.nan,
                         cvar_10=-np.sort(p)[:max(1, int(np.ceil(.1 * len(p))))].mean(),
                         submitted_orders=len(requests), filled_orders=len(executed), trading_days=trade_days,
                         filled_legs=len(filled_legs),
                         turnover=filled_legs.delta.abs().sum() if len(filled_legs) else 0,
                         fees=filled_legs.fees.sum() if len(filled_legs) else 0.,
                         transaction_costs=daily.costs.sum(),
                         average_holding_hours=(closes.holding_hours * closes.closed).sum() / traded if traded else np.nan,
                         win_rate=(closes.realized_pnl > 0).mean() if traded else np.nan,
                         trade_coverage=trade_days / len(daily), capital_utilization=hours / (24 * len(daily) * initial_cash),
                         fill_rate=requests.filled.sum() / requests.requested.sum() if len(requests) else np.nan))
        curves.append(daily)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def energy_check(draw, actual, actual_settlement, rng):
    """Joint energy score using all available dimensions of the same realized event path."""
    prediction = draw.price.transpose(0, 2, 1).reshape(len(draw.price), -1)
    y = np.asarray(actual).reshape(-1)
    valid = np.isfinite(y) & np.isfinite(prediction).all(axis=0)
    if valid.sum() < 2:
        return None
    x = np.column_stack((prediction[:, valid], draw.terminal))
    terminal = np.eye(draw.terminal.shape[1])[actual_settlement]
    y = np.r_[y[valid], terminal]
    distances = np.linalg.norm(x - y, axis=1)
    paired = np.linalg.norm(x - x[rng.permutation(len(x))], axis=1)
    lower, upper = np.quantile(x, [.1, .9], axis=0)
    return dict(energy=distances.mean() - .5 * paired.mean(),
                central_80_coverage=((y[:valid.sum()] >= lower[:valid.sum()])
                                     & (y[:valid.sum()] <= upper[:valid.sum()])).mean(),
                dimensions=int(valid.sum()), terminal_brier=np.sum((draw.terminal.mean(axis=0) - terminal) ** 2))
