"""Build the checked-in Conviction Engine report. Execute with --execute after the holdout."""

from argparse import ArgumentParser
import os
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "17_kalshi_conviction_engine.ipynb"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


def execute(report):
    """Capture cell outputs in-process without starting a separate Jupyter server."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    for index, cell in enumerate((cell for cell in report.cells if cell.cell_type == "code"), start=1):
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=False)
        result.raise_error()
        cell.execution_count = index
        cell.outputs = [nbf.v4.new_output("display_data", data=output.data, metadata=output.metadata)
                        for output in captured.outputs]
        for channel in ("stdout", "stderr"):
            value = getattr(captured, channel)
            if value:
                cell.outputs.append(nbf.v4.new_output("stream", name=channel, text=value))


md("""
# Kalshi Conviction Engine: Baselines and Architecture Evaluation

This report compares causal forecasts and offline portfolio replays for New York City daily-high temperature buckets. Forecast accuracy and economic returns use the same held-out settlement dates where each metric is observable. All fills are simulated against the archived market. Published quantities and quote sizes are unavailable, so returns depend on the stated execution assumptions.

The comparison includes market consensus and persistence, calibration, residual XGBoost variants, multi-horizon markouts, the GRU, and its conditional scenario generator. The economic comparison includes cash, settlement, fixed horizons, and stochastic MPC. The station graph is an architecture interface pending an independent training run.
""")
code("""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
from IPython.display import display

pio.templates.default = "plotly_white"
pio.renderers.default = "plotly_mimetype"
DATA = Path(os.environ.get("CONVICTION_DATASET", "data/conviction/dataset"))
RUN = Path(os.environ.get("CONVICTION_RUN", "data/conviction/holdout"))
if not (RUN / "financial_summary.parquet").exists():
    raise FileNotFoundError("Build the dataset and run the holdout using the commands in docs/conviction_engine.md.")

def load(name):
    return pd.read_parquet(RUN / f"{name}.parquet")

def prediction(name, **kwargs):
    return pd.read_parquet(RUN / "predictions" / f"{name}.parquet", **kwargs)

meta = json.loads((RUN / "experiment.json").read_text(encoding="utf-8"))
splits = load("splits")
display(splits.groupby("split").agg(first=("day", "min"), last=("day", "max"), independent_dates=("day", "nunique")))
display(splits.groupby(["split", "provider"]).day.nunique().rename("independent_dates").unstack(fill_value=0))
""")
md("""
## Data coverage

Coverage counts observations at the five-minute decision clock. Market coverage uses contract rows and weather coverage uses timestamps. A source-month without an eligible value contributes zero coverage. The lake retains one-minute weather, one-minute market candles, timestamped trades, and the archived lead times for each forecast run.
""")
code("""
coverage = pd.read_parquet(DATA / "coverage.parquet")
events = pd.read_parquet(DATA / "events.parquet")
monthly = events.assign(month=events.day.str[:7]).groupby("month").agg(
    independent_dates=("day", "nunique"), weather_denominator=("decision_rows", "sum"),
    candle_rows=("minute_candle_rows", "sum"), trades=("trade_rows", "sum"))
market_denominator = events.assign(contract_rows=events.decision_rows * events.buckets).groupby(
    events.day.str[:7]).contract_rows.sum()
models = meta["settings"]["data"]["models"]
weather_keys = [f"nwp_{m}_remaining_max" for m in models] + [
    "wx_KNYC_minute_temp_f", "wx_KNYC_metar_cloud_fraction", "wx_KNYC_minute_wind_kt", "wx_KNYC_minute_rh_pct"]
market_keys = ["price", "midpoint", "last_trade", "bid", "ask", "spread", "volume_15", "open_interest",
               "trade_imbalance", "depth"]
shown = coverage.loc[coverage.variable.isin(weather_keys + market_keys)].copy()
shown["month"] = shown.day.str[:7]
heat = shown.pivot_table(index="variable", columns="month", values="present", aggfunc="sum").reindex(
    index=weather_keys + market_keys, columns=monthly.index).fillna(0).astype(float)
heat.loc[weather_keys] /= monthly.weather_denominator
heat.loc[market_keys] /= market_denominator
px.imshow(heat, aspect="auto", zmin=0, zmax=1, color_continuous_scale="Blues",
          labels={"color": "Fraction observed"}, height=630).show()
px.bar(monthly.reset_index(), x="month", y="independent_dates").show()
station = coverage.loc[coverage.variable.str.fullmatch(r"wx_K[A-Z]+_(minute|metar|noaa_minute)_temp_f")].groupby(
    "variable", as_index=False).present.sum()
station["missing_fraction"] = 1 - station.present / events.decision_rows.sum()
px.bar(station, x="missing_fraction", y="variable", orientation="h", height=580).show()
display(monthly[["independent_dates", "candle_rows", "trades"]].tail(12))
""")
md("""
## Forecast performance

Settlement scores use complete observed market distributions and verified outcomes. The temperature CRPS integrates over representative ordered bucket temperatures. Markout skill uses each model's observed target rows and compares against persistence on those same rows. Markouts require a new observation from the same price source at the endpoint. Day bootstrap intervals preserve intraday dependence.
""")
code("""
settle = prediction("settlement_scores")
by_hour = settle.assign(hour=settle.hour.astype(int)).groupby(["model", "hour"], as_index=False)[["crps", "brier"]].mean()
for metric in ("crps", "brier"):
    px.line(by_hour, x="hour", y=metric, color="model", labels={"hour":"New York hour"}, markers=True).show()
mark = load("markout_summary")
px.line(mark, x="horizon", y="mae_skill", color="model", markers=True,
        labels={"horizon":"Minutes ahead", "mae_skill":"MAE skill versus persistence"}).add_hline(y=0).show()

cal = prediction("settlement_predictions", columns=["model", "forecast", "win"])
cal["bin"] = pd.cut(cal.forecast, np.linspace(0, 1, 11), include_lowest=True)
calibration = cal.groupby(["model", "bin"], observed=True).agg(
    mean_prediction=("forecast", "mean"), frequency=("win", "mean"), count=("win", "size")).reset_index()
px.scatter(calibration, x="mean_prediction", y="frequency", color="model", size="count",
           range_x=[0, 1], range_y=[0, 1]).add_shape(type="line", x0=0, y0=0, x1=1, y1=1).show()
display(mark.loc[mark.model.isin(["markout_market", "markout_full", "gru"]),
                 ["model", "horizon", "mae", "rmse", "direction", "coverage_10", "coverage_50", "coverage_90",
                  "positive_net_brier", "volatility_mae", "volume_mae"]].round(4))
scenario = load("scenario_scores")
if not scenario.empty:
    display(scenario[["energy", "central_80_coverage", "terminal_brier", "dimensions"]].mean().to_frame("test_mean"))
""")
md("""
## Conviction on held-out dates

The chart uses the first filled order with finite conviction for each strategy and event. The outcome is the event portfolio's realized net PnL divided by peak committed capital. Later actions may contribute to that PnL. Expected and realized PnL share dollar units, while the modeled expectation describes the first action and the realized value covers the event portfolio.
""")
code("""
pnl = load("pnl")
orders = load("orders")
fills = load("fills")
positions = load("positions")
finance = load("financial_summary")
if "filled" in orders:
    selected = orders.loc[orders.execution.eq("bid_ask") & orders.filled.gt(0) & orders.conviction.notna()]
    first = selected.sort_values("at").drop_duplicates(["strategy", "day"])
    conviction = first.merge(pnl[["strategy", "execution", "day", "net_pnl", "committed_capital"]],
                             on=["strategy", "execution", "day"])
    if not conviction.empty:
        conviction["net_return"] = conviction.net_pnl / conviction.committed_capital.replace(0, np.nan)
        conviction["decile"] = conviction.groupby("strategy").conviction.transform(
            lambda s: pd.qcut(s.rank(method="first"), min(10, len(s)), labels=False) + 1)
        bands = conviction.groupby(["strategy", "decile"], as_index=False).agg(
            realized_return=("net_return", "mean"), daily_sigma=("net_return", "std"), events=("day", "size"))
        bands["return_to_volatility"] = bands.realized_return / bands.daily_sigma.replace(0, np.nan)
        for metric in ("realized_return", "return_to_volatility"):
            px.line(bands, x="decile", y=metric, color="strategy", markers=True, hover_data=["events"]).show()
        display(pd.DataFrame([
            {"strategy": strategy, "event_count": len(events),
             "conviction_return_spearman": events.conviction.corr(events.net_return, method="spearman")}
            for strategy, events in conviction.groupby("strategy") if len(events) >= 3
        ]).round(4))
        px.scatter(conviction, x="expected_net_pnl", y="net_pnl", color="strategy", hover_data=["day"]).show()
        conviction["weather_regime"] = conviction.regime.map({-1:"Missing", 0:"Cooling", 1:"Steady", 2:"Heating"})
        conviction["liquidity"] = pd.cut(conviction.spread, [-np.inf, .02, .06, np.inf],
                                         labels=["≤2¢", "2–6¢", ">6¢"])
        conviction["hour"] = conviction.hour.astype(int)
        for key in ("weather_regime", "hour", "liquidity"):
            view = conviction.groupby(["strategy", key], observed=True, as_index=False).agg(
                net_return=("net_return", "mean"), events=("day", "size"))
            px.bar(view, x=key, y="net_return", color="strategy", barmode="group", hover_data=["events"]).show()
    else:
        print("The bid/ask replay produced no eligible filled conviction observations.")
""")
md("""
## Historical event and portfolio evolution

The example uses the earliest date with a bid/ask MPC fill. When no MPC fill exists, it uses the earliest filled date for another bid/ask strategy. The price curve distinguishes observed marks from delayed execution marks. The payoff chart shows the GRU's probability-weighted gross settlement proceeds for an observed inventory snapshot.
""")
code("""
example = fills.loc[fills.execution.eq("bid_ask") & fills.reason.ne("official_settlement")] if "reason" in fills else fills
if len(example):
    preferred = example.loc[example.strategy.eq("mpc_gru")]
    event = (preferred if len(preferred) else example).sort_values("at").iloc[0]
    inv = positions.loc[positions.day.eq(event.day) & positions.strategy.eq(event.strategy) & positions.execution.eq("bid_ask")]
    actions = fills.loc[fills.day.eq(event.day) & fills.strategy.eq(event.strategy) & fills.execution.eq("bid_ask")]
    market = pd.read_parquet(DATA / "days" / f"{event.day}.market.parquet")
    chart = px.line(market, x="decision_at", y="price", color="ticker",
                    title=f"{event.day} observed market and {event.strategy} actions")
    for reason, part in actions.loc[actions.reason.ne("official_settlement")].groupby("reason"):
        chart.add_scatter(x=part["at"], y=part.mark, mode="markers", name=reason,
                          text=part.ticker + " size change " + part.delta.astype(str),
                          marker={"size":9, "symbol":"diamond"})
    chart.show()
    px.line(inv, x="at", y="quantity", color="ticker", line_shape="hv",
            labels={"quantity":"Signed contracts"}, title="Inventory over time").show()
    selected = inv.loc[inv.quantity.ne(0)]
    if len(selected):
        stamped = inv.loc[inv["at"].eq(selected["at"].iloc[0])].sort_values("center")
        distribution = prediction("settlement_predictions", filters=[("day", "=", event.day), ("model", "=", "gru")])
        candidates = distribution.loc[distribution.decision_at.le(stamped["at"].iloc[0])]
        if len(candidates):
            forecast = candidates.loc[candidates.decision_at.eq(candidates.decision_at.max())]
            shape = stamped.merge(forecast[["ticker", "forecast"]], on="ticker")
            px.bar(shape, x="center", y="quantity", hover_data=["ticker", "basis"],
                   labels={"center":"Bucket representative temperature (°F)"}).show()
            shape["proceeds"] = shape.quantity + np.maximum(0, -shape.quantity).sum()
            px.bar(shape.groupby("proceeds", as_index=False).forecast.sum(), x="proceeds", y="forecast",
                   labels={"proceeds":"Gross settlement proceeds ($)", "forecast":"Probability"}).show()
    trades = prediction("markout_predictions", filters=[("day", "=", event.day), ("model", "=", "gru"),
                                                        ("horizon", "=", 60), ("ticker", "=", event.ticker)])
    if len(trades):
        trades["target_at"] = trades.decision_at + pd.Timedelta(minutes=60)
        px.line(trades.sort_values("target_at"), x="target_at", y=["future_price", "predicted_price"],
                title=f"{event.ticker} realized and predicted 60-minute prices").show()
    px.bar(actions.groupby("ticker", as_index=False).realized_pnl.sum(), x="ticker", y="realized_pnl").show()
else:
    print("No bid/ask fills are available for a portfolio example.")
""")
md("""
## Financial performance and controlled comparisons

The baseline uses delayed bid/ask candle proxies and position-dependent costs. The liquidity variant also limits fills using recent printed volume. The stress variant raises costs and tightens fill caps. The trade proxy extends the modeled spread to recent trades when fresh bid/ask data is unavailable. Frictionless results estimate theoretical opportunity.

Economic intervals resample settlement dates. The attribution table reports paired day differences. Lower Brier and MAE values are better. Higher net PnL values are better. Fixed and MPC strategies differ in both exit and rebalancing rules, so their difference measures that combined change.

A filled order is one portfolio instruction that executes at least one contract. One order can fill multiple contract legs. Trading days are settlement dates with at least one filled order. Turnover counts the number of contracts bought or sold, excluding settlement.
""")
code("""
primary = pnl.loc[pnl.execution.eq("bid_ask")].sort_values("day").copy()
primary["cumulative_pnl"] = primary.groupby("strategy").net_pnl.cumsum()
px.line(primary, x="day", y="cumulative_pnl", color="strategy").show()
equity = load("equity")
marked = equity.loc[equity.execution.eq("bid_ask")].sort_values("at").copy()
marked["drawdown"] = marked.equity - marked.groupby("strategy").equity.cummax().clip(
    lower=meta["settings"]["portfolio"]["initial_cash"])
low = marked.groupby(["day", "strategy"], as_index=False).drawdown.min()
px.line(low, x="day", y="drawdown", color="strategy").show()
px.bar(finance.loc[finance.execution.eq("bid_ask")], x="strategy", y="capital_utilization").show()
if "holding_hours" in fills:
    closes = fills.loc[fills.execution.eq("bid_ask") & fills.closed.gt(0)]
    if len(closes):
        px.histogram(closes, x="holding_hours", y="closed", histfunc="sum", color="strategy",
                     barmode="overlay", opacity=.55).show()
major = finance.loc[finance.strategy.isin(["static_gru", "fixed_gru", "mpc_gru"])]
px.bar(major, x="strategy", y="net_pnl", color="execution", barmode="group", hover_data=["transaction_costs"]).show()
risk = finance.loc[finance.execution.eq("bid_ask") & finance.strategy.str.startswith("static_gru")]
px.scatter(risk, x="cvar_10", y="net_pnl", text="strategy").show()
dynamic = primary.pivot(index="day", columns="strategy", values="net_pnl")
if {"static_gru", "fixed_gru", "mpc_gru"}.issubset(dynamic):
    incremental = dynamic[["fixed_gru", "mpc_gru"]].sub(dynamic.static_gru, axis=0).cumsum()
    px.line(incremental, labels={"value":"Cumulative PnL difference versus static GRU ($)"}).show()
display(load("attribution").round(4))
display(finance[["strategy", "execution", "days", "trading_days", "filled_orders", "filled_legs",
                 "turnover", "net_pnl"]].rename(columns={"days": "evaluated_days",
                                                         "turnover": "contracts_traded"}).round(2))
""")
md("""
## Summary of evaluated versions
""")
code("""
display(load("forecast_summary").merge(mark.groupby("model", as_index=False).agg(
    mean_markout_mae_skill=("mae_skill", "mean")), on="model", how="left").round(4))
display(finance.loc[finance.execution.eq("bid_ask")].round(4))
display(load("forecast_intervals").query("model in ['calibration','residual_full','markout_full','gru']").round(4))
""")
md("""
Archived quotes supply no depth, queue position, or proof of accessible size. NWP and weather observation publication delays are conservative assumptions where exact receipts are absent. Low-price tails, thin markets, provider changes, and missing model runs merit separate sensitivity analysis. Architecture, acquisition commands, and limitations are documented in [the research guide](docs/conviction_engine.md).
""")

for number, cell in enumerate(cells, start=1):
    cell.id = f"conviction-{number:02d}"

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    nbf.write(notebook, PATH)
    if args.execute:
        execute(notebook)
        output = ROOT / os.environ.get("CONVICTION_RUN", "data/conviction/holdout") / PATH.name
        nbf.write(notebook, output)
        print(output)
