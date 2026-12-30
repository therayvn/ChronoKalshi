"""Matched probabilistic scores, conditional attribution, and held-out market blends."""

import numpy as np
import pandas as pd

from .blending import day_weights
from .market_models import CORE, KEY, OPERATIONAL, forecasts

MARKET = "Kalshi"
METRICS = ["crps", "midpoint_crps", "rps", "brier", "log_loss", "abs_error", "sq_error", "error",
           "std", "entropy", "winning_probability"]
EPS = 1e-12
NEAR_ZERO = .01


def distribution_stats(support, mass, actual):
    """Exact CRPS of a discrete distribution on the supplied, sorted support."""
    mean = float(mass @ support)
    std = np.sqrt(mass @ (support - mean) ** 2)
    cumulative = mass.cumsum()
    quantiles = support[np.searchsorted(cumulative, np.array([.05, .25, .5, .75, .95])).clip(max=len(support) - 1)]
    crps = mass @ np.abs(support - actual) - (mass * support) @ (2 * cumulative - mass - 1)
    return mean, std, quantiles, max(0., crps)


def contract_scores(p, centers, winner, actual):
    observed = np.eye(len(p))[winner]
    cumulative = p.cumsum()
    midpoint_crps = distribution_stats(centers, p, actual)[3]
    individual = (p - observed) ** 2
    rps = np.square(cumulative[:-1] - observed.cumsum()[:-1]).sum()
    entropy = -p @ np.log(np.where(p > 0, p, 1.))
    return (midpoint_crps, rps, individual.sum(), -np.log(max(p[winner], EPS)),
            entropy, p[winner], individual)


def summarize_distribution(support, mass, p, centers, winner, actual):
    mean, std, quantiles, crps = distribution_stats(support, mass, actual)
    common_crps, rps, bs, logloss, entropy, wp, individual = contract_scores(p, centers, winner, actual)
    error = mean - actual
    return dict(mean=mean, std=std, quantiles=quantiles, crps=crps, midpoint_crps=common_crps,
                rps=rps, brier=bs, log_loss=logloss, abs_error=abs(error), sq_error=error**2, error=error,
                entropy=entropy, winning_probability=wp, contract_brier=individual,
                p=p, support=support, native_mass=mass)


def prepare_market(hours, contracts):
    """Prepare vector-valued contract metadata and a one-row-per-hour Kalshi benchmark."""
    if hours.empty:
        raise ValueError("Market history has no eligible hours. Review the settlement audit and archive coverage.")
    hours = hours.loc[hours.complete].copy().reset_index(drop=True)
    if hours.empty:
        raise ValueError("No complete market forecast is available with the selected quality settings.")
    bounds = (contracts[["event_ticker", "ticker", "high", "midpoint_f", "winning"]]
              .drop_duplicates(["event_ticker", "ticker"]).sort_values(["event_ticker", "high"]))
    mappings = {}
    for event, group in bounds.groupby("event_ticker", sort=False):
        mappings[event] = (group.high.to_numpy(), group.midpoint_f.to_numpy(), group.ticker.to_numpy(),
                           int(np.flatnonzero(group.winning)[0]))
    records = []
    for row in hours.itertuples(index=True):
        _, centers, tickers, winner = mappings[row.event_ticker]
        probability = np.array(row.probabilities, dtype=float)
        stats = summarize_distribution(centers, probability, probability, centers, winner, row.actual)
        records.append(dict(**stats, market_quantile_05=stats["quantiles"][0],
                            market_quantile_25=stats["quantiles"][1], market_quantile_50=stats["quantiles"][2],
                            market_quantile_75=stats["quantiles"][3], market_quantile_95=stats["quantiles"][4],
                            mode=centers[probability.argmax()], cdf=probability.cumsum(),
                            tickers=tickers.tolist(), centers=centers, winner_index=winner))
    return hours.drop(columns="probabilities").join(pd.DataFrame(records)), mappings


def _valid_distributions(frame):
    size = frame.mass.str.len()
    matching = size.where(size.eq(frame.support.str.len()) & size.gt(0))
    valid = np.zeros(len(frame), dtype=bool)
    for ids in matching.groupby(matching).indices.values():
        p = np.stack(frame.mass.iloc[ids])
        x = np.stack(frame.support.iloc[ids])
        valid[ids] = (np.isfinite(x).all(axis=1) & np.isfinite(p).all(axis=1) & (p >= 0).all(axis=1)
                      & np.isclose(p.sum(axis=1, dtype=float), 1., rtol=1e-5, atol=1e-7))
    return valid


def _dense_batch(values, width, *, repeat_last=False):
    out = np.zeros((len(values), width))
    for i, source in enumerate(values):
        out[i, :len(source)] = source
        if repeat_last:
            out[i, len(source):] = source[-1]
    return out


def _score_batch(rows, mappings):
    width = int(rows.mass.str.len().max())
    if rows.mass.str.len().eq(width).all():
        x, p = np.stack(rows.support), np.stack(rows.mass).astype(float)
    else:
        x = _dense_batch(rows.support, width, repeat_last=True)
        p = _dense_batch(rows.mass, width)
    order = np.argsort(x, axis=1)
    x, p = np.take_along_axis(x, order, axis=1), np.take_along_axis(p, order, axis=1)
    p /= p.sum(axis=1, keepdims=True)
    high, centers, _, winner = zip(*(mappings[event] for event in rows.event_ticker))
    high, centers, winner = np.stack(high), np.stack(centers), np.array(winner)
    actual = rows.actual.to_numpy()[:, None]
    bucket = (np.floor(x[:, :, None] + .5) > high[:, None, :]).sum(axis=2)
    ids = np.arange(len(rows))
    probabilities = np.zeros(high.shape)
    np.add.at(probabilities, (ids[:, None], bucket), p)
    outcome = np.zeros(high.shape)
    outcome[ids, winner] = 1.
    cdf, common_cdf = p.cumsum(axis=1), probabilities.cumsum(axis=1)
    crps = np.sum(p * (np.abs(x - actual) - x * (2 * cdf - p - 1)), axis=1)
    common_crps = np.sum(probabilities * (np.abs(centers - actual) - centers * (2 * common_cdf - probabilities - 1)), axis=1)
    individual = (probabilities - outcome) ** 2
    mean = (p * x).sum(axis=1)
    quantiles = x[ids[:, None], (cdf[:, :, None] < np.array([.05, .25, .5, .75, .95])).sum(axis=1)]
    error = mean - rows.actual.to_numpy()
    win_p = probabilities[ids, winner]
    return pd.DataFrame(dict(mean=mean, std=np.sqrt((p * (x - mean[:, None]) ** 2).sum(axis=1)),
        quantiles=list(quantiles), crps=np.maximum(0, crps), midpoint_crps=np.maximum(0, common_crps),
        rps=((common_cdf[:, :-1] - outcome.cumsum(axis=1)[:, :-1]) ** 2).sum(axis=1),
        brier=individual.sum(axis=1), log_loss=-np.log(np.maximum(win_p, EPS)), abs_error=np.abs(error),
        sq_error=error**2, error=error, entropy=-(probabilities * np.log(np.where(probabilities > 0, probabilities, 1))).sum(axis=1),
        winning_probability=win_p, contract_brier=list(individual), p=list(probabilities)), index=rows.index)


def score_distributions(rows, mappings):
    """Score aligned support and mass arrays against the listed market strikes."""
    if rows.empty:
        return pd.DataFrame(index=rows.index)
    counts = rows.event_ticker.map({name: len(values[0]) for name, values in mappings.items()})
    return pd.concat([_score_batch(group, mappings) for _, group in rows.groupby(counts)])


def align_and_score(entry, market, mappings):
    if entry.frame.empty:
        return pd.DataFrame(), 0
    forecast = entry.frame
    forecast = forecast.loc[forecast.day.isin(market.day)]
    valid = _valid_distributions(forecast)
    dropped = int((~valid).sum())
    right = forecast.loc[valid, [*KEY, "available_at", "lookahead", "support", "mass"]]
    right = right.rename(columns={"issue_at": "model_issue_at"}).sort_values("available_at")
    left = market.loc[market.day.isin(right.day), [*KEY, "event_ticker", "actual"]].reset_index(names="market_id")
    # Pandas requires global time order for merge_asof, even with by=day.
    matched = pd.merge_asof(left.sort_values("issue_at"), right, by="day", left_on="issue_at",
                            right_on="available_at").dropna(subset=["model_issue_at"])
    if matched.empty:
        return matched, dropped
    scores = score_distributions(matched, mappings)
    model_age = (matched.issue_at - matched.model_issue_at).dt.total_seconds() / 60
    assert model_age.ge(0).all()
    return (matched[["market_id", "day", "issue_at", "model_issue_at", "available_at", "lookahead"]]
            .join(scores).assign(model=entry.model, run=entry.run, model_age=model_age)), dropped


def score_models(lake, market, mappings, *, replay_boosted=False, nwp_controls=False, historical=False):
    frames, inventory = [], []
    for entry in forecasts(lake, market, replay_boosted=replay_boosted, nwp_controls=nwp_controls, historical=historical):
        frame, dropped = align_and_score(entry, market, mappings)
        eligible = frame.loc[frame.lookahead.isin(OPERATIONAL)] if not frame.empty else frame
        inventory.append(dict(model=entry.model, run=entry.run, representation=entry.representation,
                              archive_issues=len(entry.frame), matched_issues=len(frame),
                              matched_days=frame.day.nunique() if not frame.empty else 0,
                              pit_issues=len(eligible), rejected_pmfs=dropped,
                              status=" / ".join(sorted(frame.lookahead.unique())) if not frame.empty else "No overlap",
                              note=entry.note))
        if not frame.empty:
            frames.append(frame)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), pd.DataFrame(inventory)


def paired_data(scores, market):
    """Join benchmark metrics to the identical market keys, retaining vector forecasts for diagnostics."""
    fields = [*METRICS, "mean", "contract_brier", "p", "actual", "winner_index", "tickers", "centers",
              "hour", "local_hour", "offset_et", "label_at", "actual_available_at", "provider",
              "market_age", "spread", "raw_sum", "stale_contracts", "trade_fallbacks", "wide_or_empty",
              "hours_to_close", "candle_volume", "open_interest", "open_interest_coverage", "contract_count",
              "observed_high", "temp_now", "temp_change_3h", "observation_age", "event_ticker"]
    market_measures = {*METRICS, "mean", "contract_brier", "p"}
    context = market[fields].rename(columns={k: f"kalshi_{k}" for k in market_measures})
    paired = scores.join(context, on="market_id", validate="many_to_one")
    paired["delta_t"] = paired["mean"] - paired.kalshi_mean
    paired["confidence_gap"] = paired["std"] - paired.kalshi_std
    paired["observed_gap"] = paired["mean"] - paired.observed_high
    paired["crps_gain"] = paired.kalshi_crps - paired.crps
    paired["brier_gain"] = paired.kalshi_brier - paired.brier
    paired["strict_quality"] = (paired.stale_contracts.eq(0) & paired.wide_or_empty.eq(0) &
                                paired.trade_fallbacks.eq(0) & paired.raw_sum.between(.75, 1.25))
    return paired


def cohorts(paired, core=CORE):
    """Keep the exact all-model intersection and a predefined operational comparison panel."""
    test = paired.loc[paired.lookahead.isin(OPERATIONAL)]
    by_model = dict(tuple(paired.groupby("model", sort=False).market_id))
    sets = {name: set(ids) for name, ids in by_model.items()}
    exact = set.intersection(*sets.values()) if sets else set()
    operational = {name: set(ids) for name, ids in test.groupby("model", sort=False).market_id}
    selected = [name for name in core if name in operational]
    core_ids = set.intersection(*(operational[name] for name in selected)) if selected else set()
    return {"Pairwise PIT": test, "Core common PIT": test.loc[test.model.isin(selected) & test.market_id.isin(core_ids)],
            "Strict-price PIT": test.loc[test.strict_quality], "All scored common": paired.loc[paired.market_id.isin(exact)],
            "Diagnostic only": paired.loc[~paired.lookahead.isin(OPERATIONAL)]}, {
                "core_included": selected, "core_unavailable": [name for name in core if name not in operational],
                "exact_all_common_hours": len(exact), "exact_all_models": len(sets), "core_common_hours": len(core_ids)}


def _bootstrap(frame, columns, *, draws=600, block_days=7, seed=73):
    dates = pd.to_datetime(frame.day)
    blocks = (dates - pd.Timestamp("2000-01-03")).dt.days // block_days
    values = frame[columns].assign(block=blocks.to_numpy(), count=1).groupby("block").sum().to_numpy()
    n = len(values)
    if n < 5 or frame.day.nunique() < 20 or draws <= 0:
        return None, n
    rng = np.random.default_rng(seed)
    group = rng.integers(n, size=(draws, n))
    sums = values[group].sum(axis=1)
    return sums[:, :-1] / sums[:, -1, None], n


def _skill(model, benchmark, floor=NEAR_ZERO):
    return 1 - model / benchmark if benchmark > floor else np.nan


def comparison(frame, *, draws=600, block_days=7):
    model, base = frame.crps.mean(), frame.kalshi_crps.mean()
    bs, base_bs = frame.brier.mean(), frame.kalshi_brier.mean()
    samples, blocks = _bootstrap(frame, ["crps", "kalshi_crps", "brier", "kalshi_brier"],
                                 draws=draws, block_days=block_days)
    intervals = dict(crps_gain_lo=np.nan, crps_gain_hi=np.nan, crps_skill_lo=np.nan, crps_skill_hi=np.nan,
                     brier_skill_lo=np.nan, brier_skill_hi=np.nan, bootstrap_p=np.nan,
                     crps_lo=np.nan, crps_hi=np.nan, brier_lo=np.nan, brier_hi=np.nan,
                     kalshi_crps_lo=np.nan, kalshi_crps_hi=np.nan, kalshi_brier_lo=np.nan, kalshi_brier_hi=np.nan)
    if samples is not None:
        gain = samples[:, 1] - samples[:, 0]
        intervals["crps_gain_lo"], intervals["crps_gain_hi"] = np.quantile(gain, [.025, .975])
        intervals["bootstrap_p"] = min(1., 2 * (min((gain <= 0).sum(), (gain >= 0).sum()) + 1) / (len(gain) + 1))
        for idx, name in [(0, "crps"), (2, "brier")]:
            denom = samples[:, idx + 1]
            intervals[f"{name}_lo"], intervals[f"{name}_hi"] = np.quantile(samples[:, idx], [.025, .975])
            intervals[f"kalshi_{name}_lo"], intervals[f"kalshi_{name}_hi"] = np.quantile(denom, [.025, .975])
            if denom.min() > NEAR_ZERO:
                intervals[f"{name}_skill_lo"], intervals[f"{name}_skill_hi"] = np.quantile(
                    1 - samples[:, idx] / denom, [.025, .975])
    win = frame.groupby("day").crps_gain.mean()
    return dict(crps=model, kalshi_crps=base, brier=bs, kalshi_brier=base_bs,
                crps_gain=base - model, brier_gain=base_bs - bs,
                crps_skill=_skill(model, base), brier_skill=_skill(bs, base_bs),
                crps_unstable=base <= NEAR_ZERO, brier_unstable=base_bs <= NEAR_ZERO,
                pct_days_win=100 * win.gt(1e-10).mean(), pct_days_tied=100 * win.abs().le(1e-10).mean(),
                n_days=len(win), n_issues=len(frame), n_blocks=blocks,
                first_day=frame.day.min(), last_day=frame.day.max(),
                lookahead=" / ".join(sorted(frame.lookahead.unique())),
                **{m: frame[m].mean() for m in METRICS if m not in {"crps", "brier", "sq_error"}},
                rmse=np.sqrt(frame.sq_error.mean()), kalshi_rmse=np.sqrt(frame.kalshi_sq_error.mean()),
                kalshi_bias=frame.kalshi_error.mean(), mean_disagreement=frame.delta_t.mean(), **intervals)


def group_comparisons(frame, by, *, draws=600, block_days=7):
    rows = []
    if frame.empty:
        return pd.DataFrame(columns=[*by, "n_days", "n_issues", "crps_skill", "brier_skill"])
    for keys, group in frame.groupby(by, observed=True, sort=True):
        keys = (keys,) if len(by) == 1 and not isinstance(keys, tuple) else keys
        rows.append(dict(zip(by, keys)) | comparison(group, draws=draws, block_days=block_days))
    return pd.DataFrame(rows)


def final_summary(cohort, hourly, *, draws=4000):
    table = group_comparisons(cohort, ["model"], draws=draws)
    if table.empty:
        return table
    mature = hourly.loc[hourly.n_days.ge(20) & hourly.crps_skill.notna()]
    best = mature.sort_values("crps_skill", ascending=False).groupby("model").hour.apply(lambda x: tuple(x.head(3)))
    worst = mature.sort_values("crps_skill").groupby("model").hour.apply(lambda x: tuple(x.head(3)))
    table["best_hours"] = table.model.map(best)
    table["worst_hours"] = table.model.map(worst)
    # Control the false-discovery rate across model-level comparisons in each displayed cohort.
    ordered = table.bootstrap_p.dropna().sort_values()
    adjusted = ordered * len(ordered) / np.arange(1, len(ordered) + 1)
    table["adjusted_p"] = adjusted.iloc[::-1].cummin().clip(upper=1).iloc[::-1]
    table["significance"] = np.select(
        [table.adjusted_p.lt(.05) & table.crps_gain.gt(0), table.adjusted_p.lt(.05) & table.crps_gain.lt(0),
         table.adjusted_p.isna()], ["Model ahead", "Kalshi ahead", "Insufficient dates"], default="Inconclusive")
    return table.sort_values(["crps_skill", "n_days"], ascending=False, na_position="last")


def regime_data(paired):
    """Fixed, interpretable cutoffs keep the regimes independent of test outcomes."""
    nwp = paired.loc[paired.model.isin(["IFS single run", "HRRR single run", "GFS single run"]) &
                     paired.lookahead.isin(OPERATIONAL)]
    spread = nwp.groupby("market_id")["mean"].agg(["min", "max", "count"])
    nwp_spread = (spread["max"] - spread["min"]).where(spread["count"].ge(2))
    result = paired.copy()
    date = pd.to_datetime(result.day)
    result["month"] = date.dt.month
    result["season"] = result.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                                         6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
    result["phase"] = pd.cut(result.hour, [-np.inf, -1, 5, 10, 16, np.inf],
                             labels=["Prior day", "Overnight", "Morning warming", "Afternoon peak", "Late convergence"])
    result["nwp_spread"] = result.market_id.map(nwp_spread)
    result["abs_delta_t"] = result.delta_t.abs()
    edges = {
        "forecasted_high": ("mean", [-np.inf, 35, 50, 65, 80, 90, np.inf]),
        "realized_high": ("actual", [-np.inf, 35, 50, 65, 80, 90, np.inf]),
        "remaining_time": ("hours_to_close", [0, 2, 6, 12, 24, np.inf]),
        "market_uncertainty": ("kalshi_std", [-np.inf, .75, 1.5, 2.5, np.inf]),
        "market_entropy": ("kalshi_entropy", [-np.inf, .35, .8, 1.2, np.inf]),
        "model_uncertainty": ("std", [-np.inf, .75, 1.5, 2.5, np.inf]),
        "disagreement": ("delta_t", [-np.inf, -4, -2, -1, 1, 2, 4, np.inf]),
        "disagreement_size": ("abs_delta_t", [-np.inf, 1, 2, 4, np.inf]),
        "confidence": ("confidence_gap", [-np.inf, -1, -.35, .35, 1, np.inf]),
        "nwp_disagreement": ("nwp_spread", [-np.inf, 1, 2, 4, np.inf]),
        "observed_gap_regime": ("observed_gap", [-np.inf, 0, 1, 3, 6, np.inf]),
        "spread_regime": ("spread", [-np.inf, .02, .05, .10, .25, np.inf]),
        "staleness": ("market_age", [-np.inf, 15, 60, 120, np.inf]),
        "liquidity": ("open_interest", [-np.inf, 500, 2500, 10000, np.inf]),
    }
    for name, (column, cutoffs) in edges.items():
        values = result[column]
        if name == "liquidity":
            values = values.where(result.open_interest_coverage.eq(result.contract_count))
        result[name] = pd.cut(values, cutoffs).astype("string").fillna("Unavailable")
    result["trajectory"] = pd.cut(result.temp_change_3h, [-np.inf, -6, -2, 2, 6, np.inf],
                                 labels=["Rapid cooling", "Cooling", "Steady", "Warming", "Rapid warming"]
                                 ).astype("string").fillna("Unavailable")
    result["quality"] = np.where(result.strict_quality, "Strict prices", "Lower price quality")
    result["confidence_vs_market"] = np.select(
        [result["std"].le(1.5) & result.kalshi_std.gt(2.5),
         result.kalshi_std.le(1.5) & result["std"].gt(2.5)], ["Model sharp / market dispersed", "Market sharp / model dispersed"],
        default="Neither contrast")
    return result, [*edges, "trajectory", "quality", "confidence_vs_market", "phase", "season", "month", "provider"]


def regime_screen(frame, variables, *, cross_hour=()):
    """Screen all operational forecasts using paired score means and date counts."""
    tables = []
    for field in variables:
        keys = ["model", field] + (["hour"] if field in cross_hour else [])
        grouped = frame.groupby(keys, observed=True, dropna=False)
        table = grouped.agg(n_days=("day", "nunique"), n_issues=("day", "size"),
                            crps=("crps", "mean"), kalshi_crps=("kalshi_crps", "mean"),
                            brier=("brier", "mean"), kalshi_brier=("kalshi_brier", "mean"),
                            rps=("rps", "mean"), model_bias=("error", "mean"),
                            kalshi_bias=("kalshi_error", "mean"), mean_disagreement=("delta_t", "mean"))
        table["crps_gain"] = table.kalshi_crps - table.crps
        table["crps_skill"] = table.crps_gain / table.kalshi_crps.where(table.kalshi_crps.gt(NEAR_ZERO))
        table["brier_skill"] = 1 - table.brier / table.kalshi_brier.where(table.kalshi_brier.gt(NEAR_ZERO))
        table = table.reset_index().rename(columns={field: "group"}).assign(regime=field)
        table["group"] = table.group.astype(str)
        tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def contract_rows(frame, market_only=False):
    vectors = ["p", "contract_brier", "kalshi_p", "kalshi_contract_brier", "tickers"]
    keep = ["day", "market_id", "model", "hour", "winner_index", *vectors]
    if market_only:
        frame = frame.drop_duplicates("market_id").assign(model=MARKET, p=frame.kalshi_p,
                                                         contract_brier=frame.kalshi_contract_brier)
    out = frame[keep].explode(vectors, ignore_index=True)
    out["bucket"] = out.groupby(["model", "market_id"], sort=False).cumcount()
    out["outcome"] = out.bucket.eq(out.winner_index).astype(int)
    for col in vectors[:-1]:
        out[col] = out[col].astype(float)
    out["delta_p"] = out.p - out.kalshi_p
    return out.rename(columns={"tickers": "ticker"})


def calibration(contracts, by=("model", "hour")):
    frame = contracts.assign(probability_bin=pd.cut(contracts.p, np.linspace(0, 1, 11), include_lowest=True))
    table = frame.groupby([*by, "probability_bin"], observed=True).agg(
        predicted=("p", "mean"), observed=("outcome", "mean"), n_contracts=("p", "size"),
        n_days=("day", "nunique")).reset_index()
    table["probability_bin"] = table.probability_bin.astype(str)
    return table


def _blend_metrics(group, weights):
    result = []
    for row, w in zip(group.itertuples(index=False), weights):
        p = np.asarray(row.p) * w + (1 - w) * np.asarray(row.kalshi_p)
        common, rps, bs, logloss, _, wp, _ = contract_scores(
            p, np.asarray(row.centers), row.winner_index, row.actual)
        result.append((common, rps, bs, logloss, wp))
    return pd.DataFrame(result, columns=["crps", "rps", "brier", "log_loss", "winning_probability"], index=group.index)


def _optimal_weight(group):
    """Least-squares optimum of common-midpoint CRPS on the training dates."""
    numerator, denominator = [], []
    for row in group.itertuples(index=False):
        m, k = np.asarray(row.p).cumsum()[:-1], np.asarray(row.kalshi_p).cumsum()[:-1]
        x = np.asarray(row.centers)
        # Preserve the observation as a break point when it lies inside a support interval.
        dx = np.diff(x)
        positive = np.clip(x[1:] - row.actual, 0, dx)
        shift = m - k
        numerator.append(shift @ (positive - k * dx))
        denominator.append((shift ** 2) @ dx)
    w = day_weights(group.day.to_numpy())
    total = w @ denominator
    return float(np.clip((w @ numerator) / total, 0, 1)) if total > EPS else 0.


def blend_experiment(regimes, *, models=None, minimum_days=12, draws=1000):
    """Fit gates on early dates, choose strategy on validation, and score every strategy on untouched dates."""
    operational = regimes.loc[regimes.lookahead.isin(OPERATIONAL)]
    models = set(CORE if models is None else models)
    # Anchor the shared split to the operational history of the prespecified Crazy 8 forecast.
    # Older experimental runs cannot move the blend cutoff before its first eligible issuance.
    anchor = operational.loc[operational.model.eq("Crazy 8")]
    all_days = sorted((anchor if anchor.day.nunique() >= 3 * minimum_days else operational).day.unique())
    if len(all_days) < 3 * minimum_days:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    validation_day = all_days[int(len(all_days) * .5)]
    test_day = all_days[int(len(all_days) * .75)]
    validation_issue = operational.loc[operational.day.ge(validation_day), "issue_at"].min()
    test_issue = operational.loc[operational.day.ge(test_day), "issue_at"].min()
    test_rows, weight_rows, cutoffs, test_results = [], [], [], []
    for model, data in operational.loc[operational.model.isin(models)].groupby("model"):
        training = data.loc[data.day.ge(all_days[0]) & data.day.lt(validation_day) & data.actual_available_at.lt(validation_issue)]
        validation = data.loc[data.day.ge(validation_day) & data.day.lt(test_day) & data.actual_available_at.lt(test_issue)]
        test = data.loc[data.day.ge(test_day)]
        cutoffs.append(dict(model=model, fit_dates=training.day.nunique(), validation_dates=validation.day.nunique(),
                            test_dates=test.day.nunique(), validation_start=validation_day, test_start=test_day,
                            latest_training_outcome=training.actual_available_at.max(),
                            first_validation_issue=validation_issue,
                            latest_validation_outcome=validation.actual_available_at.max(), first_test_issue=test_issue))
        if min(training.day.nunique(), validation.day.nunique(), test.day.nunique()) < minimum_days:
            continue
        fixed = _optimal_weight(training)
        forecasts = {}
        for strategy, feature in [("Fixed", None), ("Hour", "hour"), ("Market uncertainty", "market_uncertainty"),
                                  ("Model uncertainty", "model_uncertainty"), ("Disagreement", "disagreement")]:
            mapping = {}
            if feature is not None:
                for value, group in training.groupby(feature, observed=True):
                    count = group.day.nunique()
                    w = _optimal_weight(group) if count >= minimum_days else fixed
                    mapping[value] = w
                    weight_rows.append(dict(model=model, strategy=strategy, group=str(value), weight=w, fit_dates=count))
            else:
                weight_rows.append(dict(model=model, strategy=strategy, group="All", weight=fixed,
                                        fit_dates=training.day.nunique()))
            val_weight = validation[feature].map(mapping).fillna(fixed).to_numpy() if feature else np.full(len(validation), fixed)
            test_weight = test[feature].map(mapping).fillna(fixed).to_numpy() if feature else np.full(len(test), fixed)
            val_scores = _blend_metrics(validation, val_weight)
            holdout = _blend_metrics(test, test_weight)
            val_loss = val_scores.assign(day=validation.day).groupby("day").crps.mean().mean()
            forecasts[strategy] = (val_loss, holdout, test_weight)
        selected = min(forecasts, key=lambda name: forecasts[name][0])
        for strategy, (val_loss, holdout, weight) in forecasts.items():
            table = test[["day", "market_id", "hour"]].join(holdout).assign(
                model=model, strategy=strategy, weight=weight, selected_on_validation=strategy == selected,
                kalshi_crps=test.kalshi_crps, model_crps=test.midpoint_crps,
                kalshi_brier=test.kalshi_brier, model_brier=test.brier)
            test_rows.append(table)
            boot, _ = _bootstrap(table, ["crps", "kalshi_crps", "model_crps", "brier", "kalshi_brier", "model_brier"],
                                 draws=draws)
            result = dict(model=model, strategy=strategy, selected_on_validation=strategy == selected,
                          validation_crps=val_loss, n_days=table.day.nunique(), n_issues=len(table))
            for metric, i in [("crps", 0), ("brier", 3)]:
                result[metric] = table[metric].mean()
                for source, offset in [("kalshi", 1), ("model", 2)]:
                    name = f"{metric}_gain_vs_{source}"
                    result[name] = table[f"{source}_{metric}"].mean() - result[metric]
                    result[name + "_lo"], result[name + "_hi"] = (np.quantile(
                        boot[:, i + offset] - boot[:, i], [.025, .975]) if boot is not None else (np.nan, np.nan))
            test_results.append(result)
    return (pd.concat(test_rows, ignore_index=True) if test_rows else pd.DataFrame(), pd.DataFrame(weight_rows),
            pd.DataFrame(test_results), pd.DataFrame(cutoffs))
