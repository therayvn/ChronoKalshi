"""Summarize the frozen test period and its execution evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def dollars(amount):
    value = float(amount)
    return f"${value:,.2f}" if value >= 0 else f"−${abs(value):,.2f}"


def report(study):
    selected = json.loads((study / "selection.json").read_text(encoding="utf-8"))
    if selected["smoke_days"]:
        raise ValueError("A smoke replay cannot support the final research report")

    def table(name):
        return pd.read_parquet(study / "test" / f"{name}.parquet")

    pnl = table("pnl")
    fin = table("financial")
    base = fin.loc[fin.execution.eq("base")].set_index("strategy")
    comparisons = table("comparisons").set_index(["strategy", "comparator"])
    market = table("market_diagnostics")
    folds = pd.read_parquet(study / "folds.parquet")
    model = table("transition_scores")
    settlement = table("settlement_scores")
    executions = table("execution_metrics")
    legacy = table("legacy_benchmarks")
    active = base.loc[base.active_days.gt(0)]
    robust = active.loc[active.lower.gt(0) & active.holm_pvalue.lt(.05)]
    one_lot = fin.loc[fin.execution.eq("quote_one_lot")].set_index("strategy")
    conservative = fin.loc[fin.execution.eq("conservative")].set_index("strategy")

    def result(name):
        row = base.loc[name]
        return (f"{dollars(row.net_pnl)} across {int(row.active_days)} active dates "
                f"with a 95% interval of [{dollars(row.lower)}, {dollars(row.upper)}] per test date")

    def contrast(first, second):
        row = comparisons.loc[first, second]
        return (f"{dollars(row.net_delta)} total, with a paired 95% interval of "
                f"[{dollars(row.lower)}, {dollars(row.upper)}] per date")

    qualifying = (robust.index.intersection(one_lot.index).intersection(conservative.index))
    qualifying = [name for name in qualifying if one_lot.loc[name, "lower"] > 0 and conservative.loc[name, "lower"] > 0]
    if qualifying:
        verdict = ("Positive simulated edge survived the declared statistical and execution checks for "
                   f"{', '.join(qualifying)}. Archive quotes still leave displayed size and actual fills unverified.")
    else:
        verdict = ("The replay did not establish a statistically defensible positive net edge that also survived "
                   "the conservative and one-lot quote checks. A small edge remains possible within the intervals.")
    lines = [
        "# MIOE final research report", "",
        f"The final chronological period covers **{pnl.day.nunique()} settlement dates** from "
        f"**{pnl.day.min()}** through **{pnl.day.max()}**. {verdict}", "",
        f"Validation selected **{selected['calibration']}** for settlement valuation and "
        f"**{selected['transition'] or 'no learned transition component'}** for the frozen MIOE-3 policy. "
        "The candidate dynamic policy was evaluated separately. The block bootstrap uses complete settlement "
        "dates and includes days with zero trades.",
        ("The neural residual model remained below its training-date threshold."
         if not folds.neural_fitted.any() else "The sample-size gate admitted the neural residual model."), "",
        "| Strategy | Gross PnL | Net PnL | Active dates | 95% interval per date |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("No trade", "MIOE-0", "MIOE-0 independent", "MIOE-0 joint", "MIOE-1", "MIOE-2",
                 "MIOE-3", "MIOE-3 candidate", "Crazy 8 minus Kalshi", "Static liquidity provision", "Matched random"):
        row = base.loc[name]
        lines.append(f"| {name} | {dollars(row.gross_pnl)} | {dollars(row.net_pnl)} | {int(row.active_days)} "
                     f"| [{dollars(row.lower)}, {dollars(row.upper)}] |")
    theoretical_baskets = int(market[["basket_yes", "basket_no"]].gt(0).to_numpy().sum())
    atomic = fin.loc[fin.strategy.eq("MIOE-0 structural")].iloc[0]
    fixed = active.loc[active.index.str.startswith("Market hold ") & active.sharpe.notna()]
    preferred = fixed.sharpe.idxmax() if len(fixed) else None
    orders = table("ev_calibration")
    m1 = orders.loc[orders.strategy.eq("MIOE-1") & orders.execution.eq("base") & orders.planning_horizon.notna()]
    daily_holding = m1.pivot_table(index="day", columns="planning_horizon", values="realized_pnl",
                                  aggfunc="sum", fill_value=0).reindex(sorted(pnl.day.unique()), fill_value=0)
    horizon_sharpe = (np.sqrt(365) * daily_holding.mean() / daily_holding.std().replace(0, np.nan)).dropna()
    strongest_horizon = horizon_sharpe.idxmax() if len(horizon_sharpe) else None
    transition_diff = (model.assign(delta=model.mae - model.persistence_mae)
                       .groupby(["group", "horizon", "day"]).delta.mean()
                       .groupby(["group", "horizon"]).mean()) if len(model) else pd.Series(dtype=float)
    futures_wins = [str(h) for (group, h), delta in transition_diff.items() if group == "all" and delta < 0]
    settle_mean = (settlement.groupby(["day", "model"])[["brier", "crps_bucket_centers_f", "log_loss"]]
                   .mean().groupby("model").mean())
    episode = executions.loc[executions.strategy.eq("MIOE-3 candidate") & executions.execution.eq("base")]
    passive = episode.loc[episode.method.eq("passive")]
    calibration = base.loc["MIOE-2"]
    calibration_cost = (f" MIOE-2 retained {calibration.net_pnl / calibration.gross_pnl:.1%} of its "
                        "positive gross PnL under the base execution profile."
                        if calibration.gross_pnl > 0 and calibration.net_pnl > 0 else "")
    reduction = table("fills")
    reductions = reduction.loc[reduction.strategy.eq("MIOE-3 candidate") & reduction.execution.eq("base")
                               & reduction.reason.isin(("reduce", "passive_reduce", "rebalance"))]
    lines.extend([
        "", "## Research questions", "",
        f"1. **Can positive EV be extracted with market settlement probabilities?** MIOE-0 returned "
        f"{result('MIOE-0')}. The raw pre-normalization screen found {theoretical_baskets} positive synchronized "
        f"basket observations across the quote tape at the replay cadence. Hypothetical atomic fills produced "
        f"{dollars(atomic.net_pnl)}. Historical simultaneous depth was unavailable.",
        f"2. **Do market dynamics add economic value?** MIOE-1 returned {result('MIOE-1')}. The paired "
        f"comparison with MIOE-0 independent was {contrast('MIOE-1', 'MIOE-0 independent')}. "
        f"The comparison with its matched random control was {contrast('MIOE-1', 'Matched random')}. "
        f"The all-feature mark model beat persistence on date-averaged MAE at "
        f"{', '.join(futures_wins) + ' minutes' if futures_wins else 'zero evaluated horizons'}.",
        f"3. **Does Crazy 8 add information beyond market prices?** Adding Crazy 8 to market transition features "
        f"changed simulated net PnL by {contrast('MIOE-1 plus Crazy 8', 'MIOE-1 market only')}. The settlement "
        f"calibration feature comparison returned {contrast('Calibration features crazy8', 'Calibration features market')}. "
        "Forecast coverage varies by date and issue time. The direct Crazy 8 benchmark also carries a "
        "settlement-provider mismatch on Weather Company contracts.",
        f"4. **Is market miscalibration systematic?** MIOE-2 returned {result('MIOE-2')}. The market and "
        f"regularized logit recorded mean date-weighted Brier scores of "
        f"{settle_mean.loc['market', 'brier']:.4f} and {settle_mean.loc['logit_all', 'brier']:.4f}. "
        f"The conservative replay returned {dollars(conservative.loc['MIOE-2', 'net_pnl'])}. "
        "These results leave economically useful conditional miscalibration unresolved.",
        f"5. **Which holding periods had the strongest risk-adjusted returns?** "
        + (f"{preferred} ranked highest among active fixed-horizon strategies by daily Sharpe "
           f"({base.loc[preferred, 'sharpe']:.2f}). It returned {result(preferred)}."
           if preferred else "The fixed-horizon market fair-value controls stayed in cash.")
        + (f" Among MIOE-1's selected orders, the {strongest_horizon:g}-minute group had the highest "
           f"date-level Sharpe ({horizon_sharpe.loc[strongest_horizon]:.2f}). The horizons were selected "
           "by the strategy, so this comparison is descriptive."
           if strongest_horizon is not None else ""),
        f"6. **How much gross alpha survives costs?** The frozen MIOE-3 policy earned "
        f"{dollars(base.loc['MIOE-3', 'gross_pnl'])} gross with {dollars(base.loc['MIOE-3', 'costs'])} "
        f"in net modeled trading costs. Gross PnL uses the replay reference mark before "
        "spread, slippage, impact and fees. The quote one-lot and conservative profiles returned "
        f"{dollars(one_lot.loc['MIOE-3', 'net_pnl'])} and {dollars(conservative.loc['MIOE-3', 'net_pnl'])}."
        + calibration_cost,
        f"7. **Does joint construction outperform independent selection?** The paired result was "
        f"{contrast('MIOE-0 joint', 'MIOE-0 independent')}. "
        + ("Both controls stayed in cash, so the comparison cannot estimate a trading advantage."
           if base.loc[["MIOE-0 joint", "MIOE-0 independent"], "active_days"].sum() == 0
           else "Both controls use the same joint settlement payoff to calculate risk."),
        f"8. **When does the model exit early?** The candidate compares liquidation proceeds with the current "
        f"continuation distribution and aggregate portfolio risk. It recorded {len(reductions)} modeled "
        f"reduction fills. Compared with fixed exit commitments, the dynamic version returned "
        f"{contrast('MIOE-3 candidate', 'MIOE-3 without dynamic exits')}.",
        f"9. **When is no trade optimal?** A new order needs enough expected net value to clear the risk "
        f"and minimum-edge threshold and comply with cash, position, and quote constraints. The frozen "
        f"MIOE-3 policy deployed zero capital on {int(base.loc['MIOE-3', 'days'] - base.loc['MIOE-3', 'active_days'])} "
        "test dates.",
        f"10. **Which sources of alpha are robust?** "
        + (f"{', '.join(qualifying)} met the combined checks. " if qualifying
           else "No source established robust economically executable net alpha in this replay. ")
        + ("The full candidate's passive fill rate in the scenario replay was "
           f"{passive.filled.sum() / passive.requested.sum():.1%}. " if len(passive) else "")
        + "The ablation intervals preserve interaction effects and use the same test dates.",
        "", "## Evidence limits", "",
        "Aggressive fills replay archived minute quote endpoints with modeled capacity, fees, latency and slippage. "
        "The passive profiles require correctly sided prints past the limit and apply queue and participation "
        "scenarios. Actual queue position, displayed depth, and counterfactual fill or impact observations "
        "are absent. Intraday weather observations retain source receipt times or modeled release delays. "
        "The retrospective test period was held out for MIOE fitting and selection. Some dates also appeared in "
        "earlier repository studies.", "",
    ])
    if len(legacy):
        lines.extend(["The saved conviction-engine and stochastic MPC comparisons use their original execution "
                      "settings on overlapping dates.", "",
                      "| Legacy strategy | Dates | Net PnL |", "| --- | ---: | ---: |"])
        for name, result_ in legacy.groupby("strategy"):
            lines.append(f"| {name} | {result_.day.nunique()} | {dollars(result_.net_pnl.sum())} |")
        lines.append("")
    lines.extend(["[Reproduction and methods](mioe.md)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("data/mioe/study"))
    parser.add_argument("--output", type=Path, default=Path("docs/mioe_research_report.md"))
    args = parser.parse_args()
    args.output.write_text(report(args.study), encoding="utf-8")


if __name__ == "__main__":
    main()
