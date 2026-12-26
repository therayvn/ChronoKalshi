"""Write the four Plotly research notebooks from the study's Parquet tables."""

import argparse
from pathlib import Path

import nbformat as nbf

START = """import os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import display

study = Path(os.environ.get("MIOE_STUDY", "data/mioe/study"))
dataset = Path(os.environ.get("MIOE_DATASET", "data/mioe/dataset"))
pio.templates.default = "plotly_white"
pio.renderers.default = "plotly_mimetype"

def read(name, split="test"):
    return pd.read_parquet(study / split / f"{name}.parquet")

def panel(columns):
    days = read("market_diagnostics").day.unique()
    return pd.concat([pd.read_parquet(dataset / "days" / f"{day}.parquet", columns=columns)
                      for day in days], ignore_index=True)
"""

NOTEBOOKS = {
    "18_mioe_market_efficiency": (
        "Market Efficiency and Opportunity Analysis",
        "Daily NYC high markets and the original archived evidence. Simultaneous quotes share a candle clock. "
        "Candle endpoints do not record size or queue. Calibration calculations weight daily markets equally.",
        [
            """display(pd.read_parquet(dataset / "inventory.parquet"))
folds = pd.read_parquet(study / "folds.parquet")
display(folds)
diag = read("market_diagnostics")
display(diag[["reference_coverage", "mean_spread", "volume", "basket_yes", "basket_no"]].describe())
""",
            """rows = panel(["day", "hour", "p_market", "price_coverage", "win", "exec_bid", "exec_ask",
              "volume_15", "reference", "y_mark_15", "y_mark_60", "crazy8_disagreement"])
reliable = rows.loc[rows.price_coverage.ge(.5)].copy()
reliable["probability_band"] = (reliable.p_market * 10).astype(int).clip(upper=9) / 10
by_day = reliable.groupby(["day", "probability_band"], observed=True).agg(
    forecast=("p_market", "mean"), observed=("win", "mean")).reset_index()
reliability = by_day.groupby("probability_band", observed=True).mean(numeric_only=True).reset_index()
fig = px.scatter(reliability, x="forecast", y="observed", hover_data=["probability_band"],
                 title="Market probability versus official settlement frequency")
fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dash")
fig.show()
scores = read("settlement_scores").query('model == "market"')
hourly = scores.groupby(["day", "hour"]).brier.mean().reset_index().groupby("hour").brier.mean()
px.line(hourly.reset_index(), x="hour", y="brier", title="Market calibration by Eastern hour").show()
""",
            """raw = diag.assign(difference=diag.price_sum - 1)
px.histogram(raw, x="difference", nbins=80, title="Sum of raw reference prices minus one").show()
bundle = raw.melt(id_vars=["day", "hour"], value_vars=["basket_yes", "basket_no"],
                  var_name="basket", value_name="net_floor").dropna()
if len(bundle):
    px.box(bundle, x="basket", y="net_floor", title="Synchronized basket payoff after modeled costs").show()
quotes = rows.assign(spread=rows.exec_ask - rows.exec_bid)
px.histogram(quotes.dropna(subset=["spread"]), x="spread", nbins=60, title="Fresh quote spreads").show()
px.histogram(quotes, x="volume_15", log_y=True, nbins=60, title="Printed 15-minute volume").show()
""",
            """changes = rows.assign(move_15=rows.y_mark_15 - rows.reference, move_60=rows.y_mark_60 - rows.reference)
px.histogram(changes[["move_15", "move_60"]], barmode="overlay",
             title="Subsequent 15- and 60-minute market repricing").show()
paired = changes.dropna(subset=["crazy8_disagreement", "move_60"]).copy()
if len(paired):
    paired["disagreement_band"] = pd.cut(paired.crazy8_disagreement, bins=np.linspace(-1, 1, 21))
    grouped = paired.groupby(["day", "disagreement_band"], observed=True).agg(
        disagreement=("crazy8_disagreement", "mean"), later_move=("move_60", "mean")).reset_index()
    chart = grouped.groupby("disagreement_band", observed=True).mean(numeric_only=True).reset_index(drop=True)
    px.scatter(chart, x="disagreement", y="later_move", title="Crazy 8 disagreement and subsequent market moves").show()
""",
        ]),
    "19_mioe_model_comparison": (
        "MIOE Model Comparison",
        "The final period is scored after validation-based selection. Base, one-lot quote replay and "
        "hypothetical execution profiles are identified in the results. Legacy results have their own replay assumptions.",
        [
            """summary = read("financial")
cols = ["strategy", "execution", "days", "active_days", "net_pnl", "gross_pnl", "sharpe",
        "sortino", "max_drawdown", "lower", "upper", "holm_pvalue"]
display(summary[cols].sort_values(["execution", "net_pnl"], ascending=[True, False]))
pnl = read("pnl").sort_values("day")
main = ["No trade", "MIOE-0", "MIOE-1", "MIOE-2", "MIOE-3", "Market fair value",
        "Matched random", "Crazy 8 minus Kalshi"]
base = pnl.loc[pnl.execution.eq("base") & pnl.strategy.isin(main)].copy()
base["cumulative_net"] = base.groupby("strategy").net_pnl.cumsum()
base["drawdown"] = base.cumulative_net - base.groupby("strategy").cumulative_net.cummax().clip(lower=0)
px.line(base, x="day", y="cumulative_net", color="strategy", title="Cumulative official-date net PnL").show()
px.line(base, x="day", y="drawdown", color="strategy", title="Official-date drawdown").show()
px.box(base, x="strategy", y="net_pnl", title="Daily net PnL distribution").show()
""",
            """fixed = summary.loc[summary.strategy.str.startswith("Market hold ")]
px.bar(fixed, x="strategy", y="net_pnl", hover_data=["sharpe", "active_days"],
       title="Fixed holding period returns").show()
costs = summary.loc[summary.execution.eq("base") & summary.strategy.isin(main)]
px.bar(costs, x="strategy", y=["gross_pnl", "net_pnl"], barmode="group",
       title="Gross versus net performance after modeled execution costs").show()
intervals = costs.assign(error_plus=costs.upper - costs.net_per_day, error_minus=costs.net_per_day - costs.lower)
px.scatter(intervals, y="strategy", x="net_per_day", error_x="error_plus", error_x_minus="error_minus",
           title="Circular settlement-date block intervals").show()
""",
            """trades = read("ev_calibration")
if len(trades):
    dynamic_holding = trades.loc[trades.strategy.eq("MIOE-1") & trades.execution.eq("base")]
    traded_horizon = dynamic_holding.groupby("planning_horizon").realized_pnl.agg(["sum", "count"]).reset_index()
    if len(traded_horizon):
        px.bar(traded_horizon, x="planning_horizon", y="sum", hover_data=["count"],
               title="Realized MIOE-1 lot PnL by selected horizon in minutes").show()
    hourly = (trades.loc[trades.strategy.isin(main) & trades.execution.eq("base")]
              .groupby(["hour", "strategy"]).realized_pnl.agg(["sum", "count"]).reset_index())
    px.line(hourly, x="hour", y="sum", color="strategy", hover_data=["count"],
            title="Realized lot PnL by Eastern entry hour").show()
legacy = read("legacy_benchmarks")
if len(legacy):
    display(legacy.groupby(["strategy", "execution"]).net_pnl.agg(["sum", "size"]))
display(read("comparisons").sort_values("net_delta", ascending=False))
""",
        ]),
    "20_mioe_expected_value_surface": (
        "Expected Value Surface and Trade Analysis",
        "Action surfaces use the full dynamic candidate at sampled decision times, including prices, sizes, "
        "holding periods, and the option to keep the position or do nothing.",
        [
            """files = sorted((study / "test/surfaces").glob("*.parquet"))
if files:
    surface = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    usable = surface.dropna(subset=["ticker"])
    if len(usable):
        session = usable.groupby("decision_at").ticker.count().idxmax()
        one = usable.loc[usable.decision_at.eq(session) & usable.action.eq("buy") & usable.side.eq("YES")]
        grid = one.groupby(["ticker", "horizon"]).net.max().unstack()
        px.imshow(grid, aspect="auto", color_continuous_scale="RdBu", color_continuous_midpoint=0,
                  title=f"Net EV by contract and holding horizon at {session}").show()
        passive = one.loc[one.method.eq("passive")]
        sample = passive if len(passive) else one
        if len(sample):
            ticker = sample.ticker.mode().iloc[0]
            surface_grid = sample.loc[sample.ticker.eq(ticker)].pivot_table(
                index="quantity", columns="order_price", values="net", aggfunc="max")
            fig = go.Figure(go.Surface(x=surface_grid.columns, y=surface_grid.index, z=surface_grid.to_numpy()))
            fig.update_layout(title=f"Net EV by entry price and size for {ticker}",
                              scene=dict(xaxis_title="Order price", yaxis_title="Contracts", zaxis_title="Net EV"))
            fig.show()
""",
            """lots = read("ev_calibration")
if len(lots):
    sample = lots.loc[lots.strategy.eq("MIOE-3 candidate") & lots.execution.eq("base")].copy()
    if len(sample):
        sample["ev_decile"] = pd.qcut(sample.predicted_ev.rank(method="first"), min(10, len(sample)), labels=False)
        sample["any_fill"] = sample.filled.gt(0)
        sample["ev_per_requested_contract"] = sample.predicted_ev / sample.requested
        bins = sample.groupby("ev_decile").agg(
            predicted=("predicted_ev", "mean"), realized=("realized_pnl", "mean"),
            modeled_fill=("predicted_fill", "mean"), realized_fill=("any_fill", "mean")).reset_index()
        px.scatter(sample, x="predicted_ev", y="realized_pnl", color="method", hover_data=["day"],
                   title="Submitted EV versus attributed lot PnL").show()
        px.line(bins, x="ev_decile", y=["predicted", "realized"], markers=True, title="EV calibration").show()
        display(sample.groupby("method").ev_per_requested_contract.agg(["mean", "count"]))
        passive = sample.loc[sample.method.eq("passive")].copy()
        if len(passive):
            passive["fill_bin"] = pd.cut(passive.predicted_fill, np.linspace(0, 1, 11), include_lowest=True)
            fill_curve = passive.groupby("fill_bin", observed=True).agg(
                predicted=("predicted_fill", "mean"), realized=("any_fill", "mean"), orders=("any_fill", "size"))
            px.scatter(fill_curve, x="predicted", y="realized", size="orders",
                       title="Modeled passive fills versus replay fills").show()
display(read("execution_metrics").query('strategy == "MIOE-3 candidate"'))
""",
            """fills, positions = read("fills"), read("positions")
if len(lots) and len(fills):
    traded = lots.loc[lots.filled.gt(0)]
    if len(traded):
        order_cases = pd.concat([traded.nsmallest(1, "realized_pnl"), traded.nlargest(1, "realized_pnl")])
        for case in order_cases.itertuples():
            selection = fills.loc[fills.day.eq(case.day) & fills.strategy.eq(case.strategy)
                                  & fills.execution.eq(case.execution)]
            entry = selection.loc[selection.order_id.eq(case.order_id)]
            day = pd.read_parquet(dataset / "days" / f"{case.day}.parquet")
            if len(entry):
                ticker = entry.ticker.iloc[0]
                market = day.loc[day.ticker.eq(ticker)]
                fig = px.line(market, x="decision_at", y=["reference", "p_market", "p_crazy8", "exec_bid", "exec_ask"],
                              title=f"{case.day} {ticker} market and archived weather forecast")
                trade = selection.loc[selection.ticker.eq(ticker) & selection.method.ne("settlement")]
                yes_price = np.where(trade.side.gt(0), trade.price, 1 - trade.price)
                fig.add_scatter(x=trade["at"], y=yes_price, mode="markers", name="Entry or exit")
                fig.show()
                weather = [x for x in ("wx_KNYC_temperature", "wx_KNYC_minute_max_so_far") if x in market]
                if weather:
                    px.line(market, x="decision_at", y=weather, title="Available Central Park observations").show()
if len(positions):
    last = positions.iloc[-1]
    payoff = positions.loc[positions.strategy.eq(last.strategy) & positions.execution.eq(last.execution)
                           & positions["at"].eq(last["at"])]
    px.bar(payoff, x="winning_ticker", y="net_if_settled", title="Whole-portfolio settlement payoff").show()
if files and len(usable):
    avoid = usable.loc[usable.value.le(0) & usable.action.eq("buy")].nsmallest(5, "net")
    display(avoid[["day", "decision_at", "ticker", "method", "net", "value"]])
""",
        ]),
    "21_mioe_sources_of_alpha": (
        "Sources of Alpha",
        "Each ablation holds the evaluation dates fixed. Component effects may interact. Positive basket screens "
        "and passive replay results are conditional on the stated execution assumptions.",
        [
            """comparisons = read("comparisons")
ablation = comparisons.loc[comparisons.comparator.str.startswith("MIOE-3 without")].copy()
ablation["plus"] = ablation.upper - ablation.delta_per_day
ablation["minus"] = ablation.delta_per_day - ablation.lower
px.scatter(ablation, x="delta_per_day", y="comparator", error_x="plus", error_x_minus="minus",
           hover_data=["holm_pvalue"], title="Controlled marginal effects on net daily PnL").show()
display(comparisons)
""",
            """financial = read("financial")
profiles = financial.loc[financial.strategy.isin(["MIOE-0 structural", "MIOE-0", "MIOE-3",
                                                 "Static liquidity provision"])]
px.bar(profiles, x="execution", y="net_pnl", color="strategy", barmode="group",
       title="Structural and liquidity results by execution evidence").show()
costs = read("execution_metrics")
costs = costs.loc[costs.strategy.isin(["MIOE-0", "MIOE-1", "MIOE-3", "MIOE-3 candidate"])]
display(costs)
""",
            """dynamics = read("transition_scores")
if len(dynamics):
    daily = dynamics.groupby(["day", "group", "horizon"])[["mae", "persistence_mae", "coverage_80"]].mean()
    effect = daily.assign(delta=daily.mae - daily.persistence_mae).groupby(["group", "horizon"]).mean().reset_index()
    px.line(effect, x="horizon", y="delta", color="group", markers=True,
            title="Market transition error relative to persistence").show()
calibration = read("settlement_scores").groupby(["day", "model"])[["brier", "rps", "log_loss"]].mean()
display(calibration.groupby("model").agg(["mean", "size"]))
display(read("financial").query('strategy.str.startswith("Calibration features")', engine="python"))
""",
        ]),
}


def execute(notebook):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    shell.reset(new_session=False)
    for index, cell in enumerate((cell for cell in notebook.cells if cell.cell_type == "code"), start=1):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--executed-out", type=Path, default=Path("data/mioe/study/notebooks"))
    args = parser.parse_args()
    for name, (title, description, cells) in NOTEBOOKS.items():
        notebook = nbf.v4.new_notebook(cells=[
            nbf.v4.new_markdown_cell(f"# {title}\n\n{description}"), nbf.v4.new_code_cell(START),
            *[nbf.v4.new_code_cell(cell) for cell in cells],
        ])
        for index, cell in enumerate(notebook.cells, start=1):
            cell.id = f"{name[:2]}-{index:02d}"
        notebook.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python")
        nbf.write(notebook, f"{name}.ipynb")
        if args.execute:
            args.executed_out.mkdir(parents=True, exist_ok=True)
            execute(notebook)
            nbf.write(notebook, args.executed_out / f"{name}.executed.ipynb")


if __name__ == "__main__":
    main()
