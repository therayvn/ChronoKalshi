"""Day-weighted summaries used by the research notebook."""

import numpy as np
import pandas as pd

from .evaluation import block_interval, holm


def forecasts(scores, sign_scores, days):
    scores = scores.assign(raw_pair_loss=scores.raw_loss_sum / scores.raw_pairs.replace(0, np.nan),
                           raw_pair_count=scores.raw_pairs * scores.n)
    model = (scores.groupby(["horizon", "model"])
             .agg(loss=("loss", "mean"), days=("day", "nunique"), origins=("n", "sum"),
                  raw_pairs=("raw_pair_count", "sum"), raw_pair_loss=("raw_pair_loss", "mean"))
             .reset_index())
    if not sign_scores.empty:
        terms = sign_scores.groupby(["horizon", "model"]).sum(numeric_only=True)
        terms["sign_accuracy"] = terms.correct / terms.pairs
        terms["sign_balanced"] = (terms[[f"correct_{label}" for label in ("negative", "flat", "positive")]].to_numpy()
                                  / terms[[f"actual_{label}" for label in ("negative", "flat", "positive")]]
                                  .replace(0, np.nan).to_numpy()).mean(axis=1)
        model = model.merge(terms[["sign_accuracy", "sign_balanced"]].reset_index(), how="left")
    rows = []
    for horizon, group in scores.groupby("horizon"):
        matrix = group.pivot(index="day", columns="model", values="loss").reindex(days)
        for name in matrix.columns:
            reference = ("Matched weather" if name == "Matched Crazy 8" else
                         "Matched market" if name == "Matched weather" else "Static")
            left, right = matrix[name], matrix[reference]
            common = left.notna() & right.notna()
            if name == reference or not common.any():
                continue
            baseline = right[common].mean()
            ratio = (right - left) / baseline
            lo, hi, p = block_interval(ratio.to_numpy())
            rows.append(dict(horizon=horizon, model=name, reference=reference, matched_days=common.sum(),
                             skill=ratio.mean(), skill_lo=lo, skill_hi=hi, p=p))
    comparisons = pd.DataFrame(rows)
    comparisons["holm_p"] = holm(comparisons.p)
    model = model.merge(comparisons, on=["horizon", "model"], how="left")
    if not sign_scores.empty:
        daily_sign = sign_scores.groupby(["horizon", "model", "day"], as_index=False)[["correct", "pairs"]].sum()
        daily_sign["accuracy"] = daily_sign.correct / daily_sign.pairs
        tests = []
        for horizon, group in daily_sign.groupby("horizon"):
            matrix = group.pivot(index="day", columns="model", values="accuracy").reindex(days)
            if "Static" not in matrix:
                continue
            for name in matrix.columns.drop("Static"):
                diff = matrix[name] - matrix.Static
                lo, hi, p = block_interval(diff.to_numpy())
                tests.append(dict(horizon=horizon, model=name, sign_gain=diff.mean(),
                                  sign_lo=lo, sign_hi=hi, sign_p=p))
        if tests:
            tests = pd.DataFrame(tests)
            tests["sign_holm_p"] = holm(tests.sign_p)
            model = model.merge(tests, on=["horizon", "model"], how="left")
    return model


def negative_sign_benchmark(sign_scores, days):
    """Compare three-way sign predictions against a fixed negative-sign rule."""
    common = sign_scores.loc[~sign_scores.model.str.startswith("Matched")]
    rows = []
    for (horizon, model), group in common.groupby(["horizon", "model"]):
        columns = ["correct", "actual_negative", "pairs"]
        daily = group.groupby("day")[columns].sum().reindex(days)
        difference = (daily.correct - daily.actual_negative) / daily.pairs
        lo, hi, p = block_interval(difference.to_numpy())
        totals = group[columns].sum()
        rows.append(dict(horizon=horizon, model=model, model_accuracy=totals.correct / totals.pairs,
                         always_negative=totals.actual_negative / totals.pairs, daily_gain=difference.mean(),
                         gain_lo=lo, gain_hi=hi, p=p))
    result = pd.DataFrame(rows)
    result["holm_p"] = holm(result.p)
    return result


def strategies(trades, days):
    rows = []
    for (horizon, strategy), group in trades.groupby(["horizon", "strategy"]):
        daily = group.set_index("day").reindex(days)
        pnl = daily.pnl.fillna(0.)
        equity = pnl.cumsum()
        drawdown = (equity.cummax().clip(lower=0) - equity).max()
        lo, hi, p = block_interval(pnl.to_numpy())
        control = trades.loc[trades.horizon.eq(horizon) & trades.strategy.eq("Random entry")]
        random = control.set_index("day").pnl.reindex(days).fillna(0.)
        relative = pnl - random
        rel_lo, rel_hi, rel_p = block_interval(relative.to_numpy())
        filled = group.loc[group.filled]
        capital = filled.capital.sum()
        rows.append(dict(horizon=horizon, strategy=strategy, classification=group.classification.iloc[0],
                         attempted=int(group.attempted.sum()), fills=len(filled), markouts=filled.markout.count(),
                         mean_markout=filled.markout.mean(), net_pnl=pnl.sum(),
                         settlement_pnl=filled.settlement.sum(), stress_pnl=filled.stress.sum(),
                         max_drawdown=drawdown, max_entry_cost=filled.capital.max(),
                         return_on_deployed_capital=pnl.sum() / capital if capital else np.nan,
                         pnl_per_day=pnl.mean(), daily_lo=lo, daily_hi=hi,
                         p=p if len(filled) else np.nan, gain_vs_random=relative.mean(),
                         random_lo=rel_lo, random_hi=rel_hi,
                         random_p=rel_p if len(filled) and strategy != "Random entry" else np.nan))
    result = pd.DataFrame(rows)
    result["holm_p"] = holm(result.p)
    result["random_holm_p"] = holm(result.random_p)
    return result


def signed_surface(table, grouping, minimum_days=10):
    values = ["cross", "square_i", "square_j", "projected_cross", "projected_i", "projected_j"]
    days = table.groupby([*grouping, "day"], observed=True)[values].mean()
    stats = days.groupby(level=list(range(len(grouping))), observed=True)
    cell = stats.mean()
    cell["days"] = stats.size()
    cell["realized"] = cell.cross / np.sqrt(cell.square_i * cell.square_j)
    cell["forecast"] = cell.projected_cross / np.sqrt(cell.projected_i * cell.projected_j)
    return cell.loc[cell.days >= minimum_days].reset_index()


def transition_rates(clock, minimum_days=10):
    actual = clock.loc[clock.series.eq("Realized") & (clock.i < clock.j)].sort_values(
        ["horizon", "day", "i", "j", "band"]).copy()
    actual["state"] = np.select([actual.rho < -.1, actual.rho > .1], [-1, 1], 0).astype(float)
    actual.loc[actual.rho.isna(), "state"] = np.nan
    groups = actual.groupby(["horizon", "day", "i", "j"])
    actual["previous"] = groups.state.shift()
    valid = actual.loc[(actual.band - groups.band.shift()).eq(1) & actual.previous.notna()
                       & actual.state.notna()]
    daily = (valid.assign(flip=valid.state * valid.previous == -1, changed=valid.state != valid.previous)
             .groupby(["horizon", "day", "band", "i", "j"], as_index=False)
             .agg(flip=("flip", "mean"), changed=("changed", "mean")))
    result = (daily.groupby(["horizon", "band", "i", "j"], as_index=False)
              .agg(flip=("flip", "mean"), changed=("changed", "mean"), days=("day", "nunique")))
    return result.loc[result.days >= minimum_days]
