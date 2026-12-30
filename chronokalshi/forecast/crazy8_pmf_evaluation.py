"""Common-sample scoring, date-paired inference and probability diagnostics."""

import numpy as np
import pandas as pd

from . import crazy8_pmf as pmf
from .crazy8_pmf_data import KEY
from .crazy8_pmf_experiment import (CORE, KALSHI, NO_EMBEDDING, NO_HISTORY, NO_NWP_ERROR, NO_PRIOR,
                                     NO_SHRINKAGE, PRICE_ONLY, grid_baselines, write)
from .clock_blend import CRAZY8
from .crazy8_pmf_quantile import MATCHED_QUANTILE

SCORE_COLUMNS = ["brier", "rps", "log_loss", "crps", "mae", "square_error", "accuracy", "entropy",
                 "variance", "sharpness", "completion_brier", "completion_accuracy"]


def score(name, rows, mass, probability, y, outcome, atom, support):
    winner = np.eye(probability.shape[1])[y]
    target = (np.arange(len(support) - 1)[None, :] >= outcome[:, None])
    moments = pmf.moments(mass, support)
    error = moments[:, 0] - support[outcome]
    q = np.where(atom >= 0, mass[np.arange(len(mass)), atom.clip(0)], np.nan)
    truth_q = atom == outcome
    return rows.assign(
        model=name, brier=np.square(probability - winner).sum(axis=1),
        rps=np.square((probability - winner).cumsum(axis=1)[:, :-1]).sum(axis=1),
        log_loss=-np.log(np.maximum(probability[np.arange(len(y)), y], 1e-12)),
        crps=np.square(mass.cumsum(axis=1)[:, :-1] - target).sum(axis=1),
        mae=np.abs(error), square_error=error**2, accuracy=probability.argmax(axis=1) == y,
        entropy=-(probability * np.log(np.maximum(probability, pmf.EPS))).sum(axis=1),
        variance=moments[:, 1], sharpness=probability.max(axis=1),
        completion_probability=q, completion_brier=(q - truth_q)**2,
        completion_accuracy=np.where(np.isfinite(q), (q >= .5) == truth_q, np.nan),
        predicted_mean=moments[:, 0], mass=list(mass.astype("float32", copy=False)),
        p=list(probability.astype("float32", copy=False)))


def date_interval(differences, dates, *, draws, seed, block_days=1):
    differences = pd.Series(np.asarray(differences), index=np.asarray(dates)).dropna()
    diff = differences.groupby(level=0).mean().to_numpy()
    if not len(diff):
        return dict(delta=np.nan, lo=np.nan, hi=np.nan, n_days=0, n_issues=0)
    rng = np.random.default_rng(seed)
    block = min(len(diff), block_days)
    starts = rng.integers(0, len(diff), size=(draws, int(np.ceil(len(diff) / block))))
    draw_index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :len(diff)] % len(diff)
    boot = diff[draw_index].mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975]) if len(diff) > 1 else (np.nan, np.nan)
    return dict(delta=diff.mean(), lo=lo, hi=hi, n_days=len(diff), n_issues=len(differences))


def paired_difference(left, right, metric, *, draws, seed, block_days=1):
    """Resample entire target dates with paired model and benchmark data."""
    paired = left[[*KEY, metric]].merge(right[[*KEY, metric]], on=KEY, suffixes=("", "_ref"),
                                        validate="one_to_one")
    return date_interval(paired[metric] - paired[f"{metric}_ref"], paired.day,
                         draws=draws, seed=seed, block_days=block_days)


def summarize(scores, training):
    day_means = scores.groupby(["model", "day"], sort=False)[SCORE_COLUMNS].mean()
    overall = day_means.groupby("model", sort=False).mean().reset_index()
    overall["rmse"] = overall.square_error.pow(.5)
    hourly_days = scores.groupby(["model", "hour", "day"], sort=False)[SCORE_COLUMNS].mean()
    hourly = hourly_days.groupby(["model", "hour"], sort=False).mean().reset_index()
    hourly["rmse"] = hourly.square_error.pow(.5)
    for table, keys in ((overall, []), (hourly, ["hour"])):
        counts = scores.groupby(["model", *keys], sort=False).day.agg(n_days="nunique", n_issues="size").reset_index()
        table[["n_days", "n_issues"]] = table[["model", *keys]].merge(
            counts, on=["model", *keys], validate="one_to_one")[["n_days", "n_issues"]]
        if keys:
            reference = table.loc[table.model.eq(KALSHI)].set_index("hour")
            for metric in ("brier", "rps"):
                table[f"{metric}_skill"] = 1 - table[metric] / table.hour.map(reference[metric]).replace(0, np.nan)
        else:
            reference = table.loc[table.model.eq(KALSHI)].iloc[0]
            for metric in ("brier", "rps"):
                table[f"{metric}_skill"] = 1 - table[metric] / reference[metric] if reference[metric] else np.nan
    models = dict(iter(scores.groupby("model", sort=False)))
    comparisons = [(name, KALSHI) for name in models if name != KALSHI]
    comparisons.extend([(pmf.PMF, CRAZY8), (pmf.SETTLEMENT, pmf.PMF), (pmf.MARKET_PLUS, pmf.MARKET),
                        (pmf.WEATHER_PLUS, pmf.SETTLEMENT), (pmf.MARKET, pmf.SIMPLE), (pmf.MARKET, PRICE_ONLY),
                        (pmf.CONSTANT, pmf.PMF), (pmf.PMF, MATCHED_QUANTILE)])
    comparisons.extend((name, pmf.MARKET) for name in [NO_HISTORY, NO_EMBEDDING, NO_NWP_ERROR, NO_SHRINKAGE, NO_PRIOR])
    intervals = []
    metrics = ["brier", "rps", "crps", "log_loss"]
    for name, reference in comparisons:
        left, right = models[name], models[reference]
        paired = left[[*KEY, "hour", *metrics]].merge(right[[*KEY, *metrics]], on=KEY, suffixes=("", "_ref"),
                                                       validate="one_to_one")
        for hour, group in [(None, paired), *paired.groupby("hour")]:
            if hour is not None and name not in CORE:
                continue
            for measure in metrics:
                diff = group[measure] - group[f"{measure}_ref"]
                result = date_interval(diff, group.day, draws=training["bootstrap_draws"], seed=training["seed"])
                sensitivity = {}
                if hour is None:
                    block = date_interval(diff, group.day, draws=training["bootstrap_draws"],
                                          seed=training["seed"], block_days=7)
                    sensitivity = dict(block7_lo=block["lo"], block7_hi=block["hi"])
                intervals.append(dict(model=name, reference=reference, hour=hour, metric=measure, **result, **sensitivity))
    return overall, hourly, pd.DataFrame(intervals)


def contract_reliability(scores):
    n, width = len(scores), len(scores.p.iloc[0])
    p = np.stack(scores.p)
    bucket = np.broadcast_to(np.arange(width), (n, width))
    i, j = np.where(bucket < scores.n_contracts.to_numpy()[:, None])
    flat = scores.iloc[i][["model", "day", "hour", "n_contracts"]].reset_index(drop=True)
    flat["rank"] = j
    flat["forecast"] = p[i, j]
    flat["observed"] = (scores.winner_index.to_numpy()[i] == j).astype(float)
    flat["bin"] = np.minimum((flat.forecast * 10).astype(int), 9)
    flat["error"] = (flat.forecast - flat.observed)**2
    by = ["model", "bin"]

    def bins(keys):
        out = flat.groupby(keys).agg(predicted=("forecast", "mean"), observed=("observed", "mean"),
                                      count=("observed", "size")).reset_index()
        out["calibration_error"] = (out.predicted - out.observed).abs()
        return out

    reliable, hourly = bins(by), bins(["model", "hour", "bin"])
    rows = []
    for model, group in flat.groupby("model", sort=False):
        issue_count = scores.model.eq(model).sum()
        reference = group.groupby(["n_contracts", "rank"])["observed"].mean()
        base = group.groupby(["n_contracts", "rank", "bin"]).agg(p=("forecast", "mean"), o=("observed", "mean"),
                                                                n=("observed", "size")).join(reference.rename("climatology"))
        count = base.n / issue_count
        reliability = (count * (base.p - base.o)**2).sum()
        resolution = (count * (base.o - base.climatology)**2).sum()
        uncertainty = (count * base.climatology * (1 - base.climatology)).sum()
        brier = group.error.sum() / issue_count
        binned = reliable.loc[reliable.model.eq(model)]
        rows.append(dict(model=model, reliability=reliability, resolution=resolution, uncertainty=uncertainty,
                         binning_remainder=brier - reliability + resolution - uncertainty,
                         observed_brier=brier, ece=np.average(binned.calibration_error, weights=binned["count"])))
    return reliable, hourly, pd.DataFrame(rows)


def cut_thirds(values):
    edges = values.quantile([1 / 3, 2 / 3]).to_numpy()
    return np.select([values.le(edges[0]), values.le(edges[1])], ["Low", "Middle"], default="High")


def conditional(scores, training):
    reference = scores.loc[scores.model.eq(KALSHI)]
    comparisons = scores.loc[scores.model.isin([CRAZY8, pmf.PMF, pmf.SETTLEMENT, pmf.SIMPLE, pmf.MARKET, pmf.MARKET_PLUS])]
    records = []
    for column in ("disagreement_group", "entropy_group", "weather_regime", "time_group", "quote_group"):
        for (model, category), group in comparisons.groupby(["model", column], sort=False):
            for metric in ("brier", "rps"):
                result = paired_difference(group, reference, metric, draws=training["bootstrap_draws"], seed=training["seed"])
                records.append(dict(model=model, condition=column, group=category, metric=metric, **result))
    return pd.DataFrame(records)


def case_dates(scores, daily):
    reference = scores.loc[scores.model.eq(KALSHI), [*KEY, "brier"]]
    original = scores.loc[scores.model.eq(CRAZY8)].merge(reference, on=KEY, suffixes=("", "_market"))
    original["brier_delta"] = original.brier - original.brier_market
    days = original.groupby("day").agg(delta=("brier_delta", "mean"), disagreement=("disagreement", "mean"),
                                       issues=("issue_at", "size"))
    days = days.loc[days.issues.ge(4)].join(daily.set_index("day"))

    def characterize(row):
        t, p = np.asarray(row.retro_temp_f), np.asarray(row.retro_pressure_hpa)
        if not np.isfinite(t).any():
            return np.nan, np.nan, np.nan
        changes = t[3:] - t[:-3]
        dp = p[3:] - p[:-3]
        front = np.isfinite(changes) & np.isfinite(dp) & ((changes <= -8) & (dp >= 2) | (changes >= 8) & (dp <= -2))
        severity = np.max(np.where(front, np.abs(changes), -np.inf))
        return int(np.nanargmax(t)), np.nanmax(np.abs(changes)) if np.isfinite(changes).any() else np.nan, severity

    days[["peak_hour_lst", "change", "front"]] = list(days.apply(characterize, axis=1))
    selections = []
    ranks = [
        ("Crazy 8 beats Kalshi", ["delta", "issues"], [True, False]),
        ("Kalshi beats Crazy 8", ["delta", "issues"], [False, False]),
        ("Early observed peak", ["peak_hour_lst", "issues"], [True, False]),
        ("Late observed peak", ["peak_hour_lst", "issues"], [False, False]),
        ("Frontal passage proxy or abrupt temperature shift", ["front", "change"], [False, False]),
        ("Large model–market disagreement", ["disagreement", "issues"], [False, False]),
    ]
    for label, fields, ascending in ranks:
        candidates = days.drop(index=[row["day"] for row in selections]).dropna(subset=fields)
        if candidates.empty:
            continue
        day = candidates.sort_values(fields, ascending=ascending).index[0]
        selections.append(dict(day=day, case=label, brier_delta=days.at[day, "delta"],
                               observed_peak_hour_lst=days.at[day, "peak_hour_lst"]))
    return pd.DataFrame(selections)


def evaluate(root, output, frame, audit, support, buckets, weather, market_buckets, market_integer,
             ids, test, official, winner, atom, listings, group_ids, deltas, training):
    baseline = grid_baselines(root, frame, support, ids[test])
    common = np.logical_and.reduce([values.any(axis=1) for values in baseline.values()])
    if not common.any():
        raise ValueError("The new models and the frozen Crazy 8 archives have no common operational test issues")
    i = test[common]
    use = ids[i]
    base_p = market_buckets[KALSHI][i]
    weather_p = buckets.aggregate(weather[pmf.PMF][use], use)
    rows = frame.iloc[use][[*KEY, "hour", "weather_regime", "observed_extreme",
                            *[name for name in frame if name.startswith("running_high_")],
                            "KNYC__temp_f", "initialization_time_utc", "available_time_utc"]].reset_index(drop=True)
    rows = rows.assign(actual=support[official[use]], winner_index=winner[use], n_contracts=buckets.count[use],
                       observed_atom=np.where(atom[use] >= 0, support[atom[use]], np.nan),
                       completed=atom[use] == official[use], measurement_conflict=(atom[use] > official[use]),
                       stale_contracts=audit.stale_count.to_numpy()[use],
                       disagreement=np.abs(base_p - weather_p).sum(axis=1) / 2,
                       market_entropy=-(base_p * np.log(np.maximum(base_p, pmf.EPS))).sum(axis=1),
                       raw_sum=audit.raw_sum.to_numpy()[use], event_ticker=audit.event_ticker.to_numpy()[use])
    rows["disagreement_group"] = cut_thirds(rows.disagreement)
    rows["entropy_group"] = cut_thirds(rows.market_entropy)
    rows["time_group"] = pd.cut(rows.hour, [-13, -1, 7, 12, 16, 24],
                                 labels=["Previous afternoon/evening", "Overnight", "Morning", "Afternoon", "Evening"])
    rows["quote_group"] = np.where(rows.stale_contracts > 0, "At least one stale quote or trade", "All prices at most 60 min old")
    rows["tickers"] = [list(listings[g][-1]) for g in group_ids[use]]
    rows["low"] = [list(listings[g][1]) for g in group_ids[use]]
    rows["high"] = [list(listings[g][2]) for g in group_ids[use]]

    scores = []
    for name in dict.fromkeys([*CORE, *weather, *market_integer]):
        if name in baseline:
            mass = baseline[name][common]
            p = buckets.aggregate(mass, use)
        elif name in weather:
            mass = weather[name][use]
            p = buckets.aggregate(mass, use)
        else:
            mass = market_integer[name][i]
            p = market_buckets[name][i]
        if (mass < 0).any() or (p < 0).any() or not np.allclose(mass.sum(axis=1), 1, atol=3e-6) or not np.allclose(
                p.sum(axis=1), 1, atol=3e-6) or not np.allclose(buckets.aggregate(mass, use), p, atol=3e-6):
            raise ValueError(f"Invalid or misaligned probability distribution for {name}")
        scores.append(score(name, rows, mass, p, winner[use], official[use], atom[use], support))
    scores = pd.concat(scores, ignore_index=True)
    predicted = market_buckets[pmf.MARKET][i]
    correction = predicted - base_p
    observed = np.eye(base_p.shape[1])[winner[use]]
    harmful = ((predicted - observed)**2 - (base_p - observed)**2) > 0
    width = base_p.shape[1]
    a, b = np.where(np.arange(width)[None, :] < rows.n_contracts.to_numpy()[:, None])
    contracts = rows.iloc[a][[*KEY, "hour", "weather_regime", "disagreement_group", "entropy_group"]].reset_index(drop=True)
    contracts = contracts.assign(bucket=b, kalshi=base_p[a, b], corrected=predicted[a, b], adjustment=correction[a, b],
                                 delta_logit=deltas[i][a, b], realized=observed[a, b], harmful=harmful[a, b],
                                 absolute_adjustment=np.abs(correction[a, b]))
    summary, hourly, intervals = summarize(scores, training)
    reliability, by_hour, decomposition = contract_reliability(scores)
    summary = summary.merge(decomposition[["model", "ece"]], on="model", validate="one_to_one")
    write(output, "scores", scores)
    write(output, "summary", summary)
    write(output, "hourly", hourly)
    write(output, "paired_intervals", intervals)
    write(output, "reliability", reliability)
    write(output, "reliability_hourly", by_hour)
    write(output, "brier_decomposition", decomposition)
    write(output, "market_corrections", contracts)
    write(output, "conditional", conditional(scores, training))
    daily = pd.read_parquet(output / "daily_weather.parquet")
    write(output, "case_dates", case_dates(scores, daily))
    trajectory = frame.iloc[use][[*KEY, "initialization_time_utc", *[f"nwp_path_{lead:02d}" for lead in range(1, 25)]]]
    write(output, "issue_trajectories", trajectory)
    weather_only = np.flatnonzero(frame.split.eq("test").to_numpy())
    weather_files = {pmf.PMF: "crazy8_pmf", pmf.SETTLEMENT: "crazy8_settlement", pmf.WEATHER_PLUS: "weather_completion",
                     pmf.XGB_PMF: "xgboost_pmf", pmf.GNN_PMF: "static_gnn_pmf"}
    for label, name in weather_files.items():
        write(output / "predictions", name, frame.iloc[weather_only][KEY].assign(pmf=list(weather[label][weather_only])))
    all_market = ids[test]
    for label, name in ((pmf.MARKET, "crazy8_market"), (pmf.MARKET_PLUS, "crazy8_market_plus")):
        write(output / "predictions", name, frame.iloc[all_market][KEY].assign(
            pmf=list(market_integer[label][test]), settlement=list(market_buckets[label][test])))
