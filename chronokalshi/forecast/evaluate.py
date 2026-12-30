"""Forecast distribution persistence and paired, target-day-level evaluation."""

import json
import logging

import numpy as np
import pandas as pd

from ..store import atomic
from .distributions import settlement_bins
from .nwp import MODELS, future_grid

LOG = logging.getLogger(__name__)
KEYS = ["day", "issue_at"]
INTERVALS = (.50, .80, .90, .95)


def _payload(prediction, ids, levels, low, high, actuals, tests, random, *, settlement_crps=False):
    groups = {}
    for index in ids:
        samples = prediction.samples.get(index)
        if samples is not None and len(samples) and np.isfinite(samples).all():
            groups.setdefault(len(samples), []).append(index)
    result, scores = {}, []
    endpoint_levels = [p for level in INTERVALS for p in ((1 - level) / 2, (1 + level) / 2)]
    quantiles = [*levels, .5, *endpoint_levels]
    thresholds = np.arange(low - 1, high + 2)
    for n, batch in groups.items():
        samples = np.sort(np.stack([prediction.samples[i] for i in batch]), axis=1)
        q = np.quantile(samples, quantiles, axis=1).T
        mean, std = samples.mean(axis=1), samples.std(axis=1)
        median = q[:, len(levels)]
        bins = settlement_bins(samples, low, high) - thresholds[0]
        pmf = np.zeros((len(batch), len(thresholds)), dtype=np.float64)
        np.add.at(pmf, (np.arange(len(batch))[:, None], bins), 1 / n)
        exact_pool = bool(prediction.probability_mass)
        if exact_pool:
            pmf = np.stack([prediction.probability_mass[i] for i in batch]).astype(float)
            if not np.isfinite(pmf).all() or (pmf < 0).any() or not np.allclose(pmf.sum(axis=1), 1.):
                raise ValueError(f"Invalid probability mass for {prediction.name}")
            pmf /= pmf.sum(axis=1, keepdims=True)
        if exact_pool or (settlement_crps and prediction.kind != "point"):
            cdf = pmf.cumsum(axis=1)
            q = (cdf[:, :, None] < np.asarray(quantiles)).sum(axis=1) + thresholds[0]
            mean = pmf @ thresholds
            std = np.sqrt((pmf * (thresholds - mean[:, None]) ** 2).sum(axis=1))
            median = q[:, len(levels)]
        verified = actuals[batch].astype(float)
        test = tests[batch] & np.isfinite(verified)
        truth = settlement_bins(np.where(test, verified, low), low, high) - thresholds[0]
        cdf = pmf.cumsum(axis=1)
        mass = pmf[np.arange(len(batch)), truth]
        brier = (cdf[:, :-1] - (truth[:, None] <= np.arange(len(thresholds) - 1))) ** 2
        crps = np.abs(samples - verified[:, None]).mean(axis=1) - np.sum(
            samples * (2 * np.arange(1, n + 1) - n - 1), axis=1) / n**2
        if settlement_crps or exact_pool:
            crps = brier.sum(axis=1)
        error = verified[:, None] - q[:, :len(levels)]
        pinball = np.maximum(error * levels, error * (levels - 1)).mean(axis=1)
        entropy = -(pmf * np.log(np.where(pmf > 0, pmf, 1))).sum(axis=1)
        for j, i in enumerate(batch):
            occupied = pmf[j] > 0
            record = dict(status="available", point=prediction.point.get(i, median[j]),
                          mean=mean[j], median=median[j], std=std[j], variance=std[j]**2,
                          levels=levels, quantiles=q[j, :len(levels)], pmf_outcomes=thresholds[occupied],
                          pmf_probabilities=pmf[j, occupied], samples=samples[j])
            if i in prediction.native_quantiles:
                record["native_quantiles"] = prediction.native_quantiles[i]
            row = {}
            if test[j]:
                delta = median[j] - verified[j]
                row = dict(index=i, crps=max(0., crps[j]), log_score=-np.log(max(mass[j], 1e-12)),
                           zero_mass=mass[j] == 0., pit=cdf[j, truth[j]] - (1 - random[i]) * mass[j],
                           pinball=pinball[j], rps=brier[j].sum(), brier=brier[j].mean(), entropy=entropy[j],
                           lower_tail_mass=pmf[j, 0], upper_tail_mass=pmf[j, -1], error=delta,
                           absolute_error=abs(delta), square_error=(mean[j] - verified[j])**2,
                           exact=np.floor(median[j] + .5) == verified[j])
            for k, level in enumerate(INTERVALS):
                lower, upper = q[j, len(levels) + 1 + k * 2:len(levels) + 3 + k * 2]
                tag = f"{level * 100:.0f}"
                record[f"lower_{tag}"], record[f"upper_{tag}"] = lower, upper
                if test[j]:
                    row[f"covered_{tag}"] = lower <= verified[j] <= upper
                    row[f"width_{tag}"] = upper - lower
            if test[j]:
                scores.append(row)
            result[i] = record
    return result, scores


def _write(directory, name, frame):
    atomic(directory / f"{name}.parquet", lambda path: frame.to_parquet(path, index=False, compression="zstd"))


def _run_metadata(products, index, model=None):
    names = [model] if model else sorted(products.keys() - {"stitched_slots"})
    return [{"model": name, "source": source, "init_at": stamp.isoformat()}
            for name in names for source, stamp in products[name]["provenance"].get(index, [])]


def archive(frame, models, products, settings, directory):
    levels = np.asarray(settings["quantiles"])
    target = settings["target"]
    low, high = settings["outcome_min"], settings["outcome_max"]
    grid = future_grid(frame, settings["trajectory_minutes"])
    random = np.random.default_rng(settings["seed"]).uniform(size=len(frame))
    ledger = frame.reindex(columns=["day", "issue_at", "split", "stage", "checkpoint", "minutes_left", "clock_et", "offset_et",
                    "actual", "observed_extreme", "label_product", "label_at", "available_regime", "regimes",
                    "season", "network_coverage", "nwp__disagreement", "KNYC__wind_from_deg",
                    *[name for name in frame if name.startswith("running_high_")],
                    "KNYC__minute_temp_available", "settlement_f", "settlement_at", "settlement_series"])
    scored, availability = [], []
    month = frame.day.str[:7]
    prediction_rows = frame.split.isin(["validation", "test"]).to_numpy()
    positions = np.flatnonzero(prediction_rows)
    full_metadata = {i: json.dumps(_run_metadata(products, i)) for i in positions}
    run_metadata = {model: {i: json.dumps(_run_metadata(products, i, model))
                            for i in product["provenance"]} for model, product in products.items() if model != "stitched_slots"}
    periods = frame.loc[prediction_rows].groupby(month).groups
    actuals = ledger.actual.to_numpy()
    tests = ledger.split.eq("test").to_numpy()
    for prediction in models:
        if not prediction.name.isascii() or any(ch in prediction.name for ch in "/\\"):
            raise ValueError("Invalid model archive identifier")
        model = prediction.name
        product = products.get(prediction.product)
        fields = product["table"][["covered", "expected", "complete"]].to_numpy() if product is not None else None
        for period, ids in periods.items():
            records, trajectories = [], []
            payload, scores = _payload(prediction, ids, levels, low, high, actuals, tests, random,
                                       settlement_crps=settings.get("settlement_crps", False))
            for i in ids:
                record = payload.get(i)
                available = record is not None
                covered, expected, complete = (None, None, None) if fields is None else fields[i]
                weather = (full_metadata[i] if prediction.product is None and not settings.get("settlement_crps")
                           else run_metadata.get(prediction.product, {}).get(i, "[]"))
                values = dict(model=model, family=prediction.family,
                              model_version="0.3.0" if settings.get("settlement_crps") else "0.2.0",
                              target=target, distribution_kind=prediction.kind, diagnostic=prediction.diagnostic,
                              available=bool(available), nwp_covered_steps=covered, nwp_expected_steps=expected,
                              nwp_complete=complete, nwp_runs=weather)
                if not available:
                    status = prediction.details.get("reason") or (
                        "partial_nwp_coverage" if covered else "required_inputs_unavailable")
                    record = dict.fromkeys(["point", "mean", "median", "std", "variance", "levels", "quantiles",
                        "pmf_outcomes", "pmf_probabilities", "samples", "lower_50", "upper_50", "lower_80", "upper_80",
                        "lower_90", "upper_90", "lower_95", "upper_95"])
                    record["status"] = status
                records.append(dict(index=i, **values, **record))
                if i in prediction.trajectories:
                    members, temperatures = prediction.trajectories[i]
                    future = grid[i] >= frame.issue_at.iat[i].value
                    records[-1]["trajectory_reference"] = "trajectories.parquet"
                    slot_provenance = products.get("stitched_slots", {}).get(i, [])
                    trajectories.append(dict(index=i, target_date=frame.day.iat[i], issue_at=frame.issue_at.iat[i],
                        model=model, members=list(members), valid_utc_ns=grid[i, future],
                        temperature_f=[row[future] for row in temperatures],
                        stitched_slots=json.dumps([(pos, n, src, stamp.isoformat())
                            for pos, n, src, stamp in slot_provenance]) if prediction.product == "stitched" else None))
            result = pd.DataFrame(records).merge(ledger, left_on="index", right_index=True, validate="one_to_one")
            if settings.get("settlement_crps"):
                uses_stitched = ("_full_" in model or "_stitched" in model or model.startswith("ensemble_")
                                 or model.startswith(("chronos3_nwp", "chronos3_spatial", "chronos3_lightgbm")))
                result["nwp_feature_source"] = "open_meteo_history_past_valid" if uses_stitched else None
                if scores:
                    result = result.merge(pd.DataFrame(scores), how="left", on="index", validate="one_to_one")
                else:
                    for key in ("crps", "error", "absolute_error", "square_error"):
                        result[key] = np.nan
            path = directory / "archive" / model / period
            _write(path, "forecasts", result)
            if trajectories:
                _write(path, "trajectories", pd.DataFrame(trajectories))
            valid_label = result.split.eq("test") & result.actual.notna()
            availability.append(result.loc[valid_label].groupby(["model", "family", "distribution_kind", "diagnostic",
                 "checkpoint", "stage"], as_index=False).agg(expected=("available", "size"), available=("available", "sum")))
            if scores:
                scored.append(pd.DataFrame(scores).merge(result[
                    ["index", "model", "family", "distribution_kind", "diagnostic", *KEYS, "stage", "checkpoint",
                     "minutes_left", "season", "regimes", "actual", "observed_extreme", "nwp__disagreement",
                     "KNYC__wind_from_deg", "median"]], on="index", validate="one_to_one"))
        LOG.info("Archived %s (%s available)", model, len(prediction.samples))
    availability = pd.concat(availability, ignore_index=True)
    availability = availability.groupby(["model", "family", "distribution_kind", "diagnostic", "checkpoint", "stage"],
                                        as_index=False)[["expected", "available"]].sum()
    availability["availability"] = availability.available / availability.expected
    _write(directory, "availability", availability)
    scores = pd.concat(scored, ignore_index=True)
    scores = scores.sort_values(["model", "day", "issue_at"]).reset_index(drop=True)
    groups = scores.groupby(["model", "day"], sort=False)
    scores["revision"] = groups["median"].diff()
    elapsed = groups.minutes_left.diff().abs()
    scores["revision"] = scores.revision.where(elapsed.eq(settings["issue_minutes"]))
    scores["abs_revision"] = scores.revision.abs()
    scores["large_revision"] = scores.abs_revision.ge(3).where(scores.revision.notna())
    scores["uncertainty_reduction"] = -groups["width_90"].diff().where(elapsed.eq(settings["issue_minutes"]))
    _write(directory, "scores", scores)
    return scores


def aggregate(rows, keys):
    scores = rows.assign(within_1=rows.absolute_error.le(1), within_2=rows.absolute_error.le(2),
                         year=rows.day.str[:4], q90_abs=rows.absolute_error)
    result = scores.groupby(keys, observed=True, dropna=False).agg(
        forecasts=("error", "size"), target_dates=("day", "nunique"), mae=("absolute_error", "mean"),
        mse=("square_error", "mean"), bias=("error", "mean"), median_absolute_error=("absolute_error", "median"),
        absolute_error_p90=("q90_abs", lambda x: x.quantile(.9)),
        exact=("exact", "mean"), within_1=("within_1", "mean"), within_2=("within_2", "mean"),
        crps=("crps", "mean"), pinball=("pinball", "mean"), log_score=("log_score", "mean"),
        rps=("rps", "mean"), brier=("brier", "mean"), entropy=("entropy", "mean"),
        coverage_50=("covered_50", "mean"), coverage_80=("covered_80", "mean"),
        coverage_90=("covered_90", "mean"), coverage_95=("covered_95", "mean"),
        width_50=("width_50", "mean"), width_80=("width_80", "mean"),
        width_90=("width_90", "mean"), width_95=("width_95", "mean"),
        mean_revision=("revision", "mean"), mean_abs_revision=("abs_revision", "mean"),
        large_revision_rate=("large_revision", "mean"), uncertainty_reduction=("uncertainty_reduction", "mean"),
        zero_mass_rate=("zero_mass", "mean"), lower_tail_mass=("lower_tail_mass", "mean"),
        upper_tail_mass=("upper_tail_mass", "mean")).reset_index()
    result["rmse"] = np.sqrt(result.pop("mse"))
    result["calibration_error"] = sum(abs(result[f"coverage_{int(level * 100)}"] - level)
                                      for level in (.5, .8, .9, .95)) / 4
    return result


def _reference_skill(scores, keys, reference, suffix):
    base = scores.loc[scores.model.eq(reference), [*KEYS, "crps"]].drop_duplicates()
    base = base.rename(columns={"crps": "base_crps"})
    paired = scores.merge(base, on=KEYS, how="inner", validate="many_to_one")
    col = f"crps_skill_{suffix}"
    if paired.empty:
        return pd.DataFrame(columns=[*keys, col, f"reference_n_{suffix}"])
    totals = paired.groupby(keys, as_index=False).agg(crps=("crps", "mean"),
        base=("base_crps", "mean"), n=("crps", "size"))
    totals[col] = 1 - totals.crps.div(totals.base.where(totals.base.gt(0)))
    return totals[[*keys, col, "n"]].rename(columns={"n": f"reference_n_{suffix}"})


def with_skill(scores, keys):
    result = aggregate(scores, keys)
    for reference, label in (("seasonal_climatology", "climatology"), ("raw_stitched", "stitched"),
                             ("raw_hrrr", "hrrr"), ("raw_ifs", "ifs"), ("raw_gfs", "gfs"),
                             ("raw_rrfs", "rrfs")):
        result = result.merge(_reference_skill(scores, keys, reference, label), on=keys, how="left")
    return result


def _paired(scores, settings):
    # Use the test rows that are shared by each pair before resampling whole target dates.
    main = scores.loc[~scores.diagnostic & ~scores.model.str.endswith("_point")
                      & ~scores.model.str.contains("_omit_")]
    matrix = {col: main.pivot(index=KEYS, columns="model", values=col)
              for col in ("error", "absolute_error", "square_error", "crps")}
    columns = matrix["error"].columns
    dates = matrix["error"].index.get_level_values("day")
    summary = []
    rng = np.random.default_rng(settings["seed"])
    boot = {}
    for offset, left in enumerate(columns):
        for right in columns[offset + 1:]:
            a, b = matrix["error"][left].to_numpy(), matrix["error"][right].to_numpy()
            shared = np.isfinite(a) & np.isfinite(b)
            if not shared.any():
                continue
            paired = pd.DataFrame({"day": dates[shared]})
            paired["mae"] = np.abs(a[shared]) - np.abs(b[shared])
            paired["mse_a"] = matrix["square_error"][left].to_numpy()[shared]
            paired["mse_b"] = matrix["square_error"][right].to_numpy()[shared]
            paired["crps"] = matrix["crps"][left].to_numpy()[shared] - matrix["crps"][right].to_numpy()[shared]
            paired["n"] = 1
            daily = paired.groupby("day").sum()
            d = len(daily)
            if d >= 2:
                if d not in boot:
                    boot[d] = rng.multinomial(d, np.full(d, 1 / d), settings["bootstrap_repeats"]).astype(np.float32)
                samples = np.einsum("bd,df->bf", boot[d], daily.to_numpy(dtype=np.float32))
                means = samples[:, :4] / samples[:, 4:]
                intervals = np.quantile(np.column_stack([means[:, 0],
                    np.sqrt(means[:, 1]) - np.sqrt(means[:, 2]), means[:, 3]]), [.025, .975], axis=0)
            else:
                intervals = np.full((2, 3), np.nan)
            summary.append(dict(model_a=left, model_b=right, forecast_count=int(shared.sum()), target_dates=d,
                mae_delta=paired.mae.mean(), mae_low=intervals[0, 0], mae_high=intervals[1, 0],
                rmse_delta=np.sqrt(paired.mse_a.mean()) - np.sqrt(paired.mse_b.mean()), rmse_low=intervals[0, 1],
                rmse_high=intervals[1, 1], crps_delta=paired.crps.mean(), crps_low=intervals[0, 2],
                crps_high=intervals[1, 2], mae_win_rate=float(np.mean(np.where(paired.mae.eq(0), .5, paired.mae.lt(0)))),
                simultaneous_large_error=float(np.mean((np.abs(a[shared]) >= 5) & (np.abs(b[shared]) >= 5))),
                large_a_only=float(np.mean((np.abs(a[shared]) >= 5) & (np.abs(b[shared]) < 5))),
                large_b_only=float(np.mean((np.abs(b[shared]) >= 5) & (np.abs(a[shared]) < 5)))))
    corr = []
    for kind in ("error", "absolute_error", "crps"):
        data = matrix[kind]
        corr.append(data.corr(min_periods=3).rename_axis(index="model_a", columns="model_b")
                    .stack().rename("correlation").reset_index().assign(metric=kind))
    return pd.DataFrame(summary), pd.concat(corr, ignore_index=True)


def evolution_diagnostics(scores, settings, directory):
    """Compare hourly skill on shared forecasts and summarize observation-driven revisions."""
    refs = {"raw_ifs_observed", "raw_hrrr_observed", "raw_stitched_observed"}
    core = scores.loc[~scores.diagnostic & ~scores.model.str.contains("_omit_|_point$")]
    advantages, reactions = [], []
    day_masks = core.loc[core.model.eq("seasonal_climatology"), [*KEYS, "minutes_left", "observed_extreme"]]
    day_masks = day_masks.sort_values(KEYS)
    day_masks["observed_shift"] = day_masks.groupby("day").observed_extreme.diff().abs()
    for reference in sorted(refs.intersection(set(core.model))):
        ref = core.loc[core.model.eq(reference), [*KEYS, "absolute_error", "crps"]].rename(
            columns={"absolute_error": "reference_mae", "crps": "reference_crps"})
        paired = core.merge(ref, on=KEYS, validate="many_to_one")
        paired = paired.assign(mae_delta=paired.absolute_error - paired.reference_mae,
                               crps_delta=paired.crps - paired.reference_crps)
        evolution = paired.groupby(["model", "checkpoint"], as_index=False).agg(
            paired_forecasts=("day", "size"), paired_dates=("day", "nunique"), minutes_left=("minutes_left", "median"),
            mae_delta=("mae_delta", "mean"), crps_delta=("crps_delta", "mean"))
        for model, series in evolution.groupby("model"):
            series = series.loc[series.paired_dates.ge(3)].sort_values("minutes_left", ascending=False)
            for metric in ("mae_delta", "crps_delta"):
                wins = series[metric].lt(0)
                persists = wins.iloc[::-1].cummin().iloc[::-1]
                advantages.append(dict(model=model, reference=reference, metric=metric,
                    first_better=series.loc[wins, "checkpoint"].iloc[0] if wins.any() else None,
                    first_persistently_better=series.loc[persists, "checkpoint"].iloc[0] if persists.any() else None,
                    comparable_checkpoints=len(series)))
        revised = paired.merge(day_masks[[*KEYS, "observed_shift"]], on=KEYS, validate="many_to_one")
        revised = revised.dropna(subset=["revision", "observed_shift"]).assign(
            new_extreme=lambda x: x.observed_shift.ge(2),
            large_reference_error=lambda x: x.reference_mae.ge(4))
        for group, dates in revised.groupby(["model", "new_extreme", "large_reference_error"]):
            reactions.append(dict(model=group[0], new_extreme=group[1], large_reference_error=group[2],
                reference=reference, forecasts=len(dates), target_dates=dates.day.nunique(),
                mean_abs_revision=dates.abs_revision.mean(), mean_signed_revision=dates.revision.mean(),
                mae_delta=dates.mae_delta.mean(), crps_delta=dates.crps_delta.mean()))
    _write(directory, "hourly_advantage", pd.DataFrame(advantages))
    _write(directory, "observation_revisions", pd.DataFrame(reactions))


def regime_diagnostics(expanded, settings, directory):
    """Estimate conditional day-block uncertainty and conditional error covariance."""
    scores = expanded.loc[~expanded.model.str.contains("_omit_|_point$")]
    climatology = (scores.loc[scores.model.eq("seasonal_climatology"), [*KEYS, "crps"]]
                   .drop_duplicates().rename(columns={"crps": "reference_crps"}))
    paired = scores.merge(climatology, on=KEYS, validate="many_to_one")
    covariance, intervals = [], []
    rng = np.random.default_rng(settings["seed"])
    blocks = {}
    for regime, group in scores.groupby("regime"):
        pivot = group.pivot(index=KEYS, columns="model", values="error")
        covariance.append(pivot.cov(min_periods=3).rename_axis(index="model_a", columns="model_b")
                          .stack().rename("error_covariance").reset_index().assign(regime=regime))
    for (model, regime), group in paired.groupby(["model", "regime"]):
        daily = group.groupby("day").agg(crps=("crps", "sum"), reference=("reference_crps", "sum"),
                                        absolute_error=("absolute_error", "sum"), count=("day", "size"))
        days = len(daily)
        if days < 2:
            continue
        if days not in blocks:
            blocks[days] = rng.multinomial(days, np.full(days, 1 / days), settings["bootstrap_repeats"]).astype(np.float32)
        totals = np.einsum("bd,df->bf", blocks[days], daily.to_numpy(dtype=np.float32))
        valid = totals[:, 1] > 0
        quantiles = np.quantile(1 - totals[valid, 0] / totals[valid, 1], [.025, .975]) if valid.any() else (np.nan, np.nan)
        low, high = np.quantile(totals[:, 2] / totals[:, 3], [.025, .975])
        intervals.append(dict(model=model, regime=regime, target_dates=days, forecast_count=len(group),
            mae_low=low, mae_high=high, crps_skill_low=quantiles[0], crps_skill_high=quantiles[1]))
    _write(directory, "regime_intervals", pd.DataFrame(intervals))
    _write(directory, "regime_error_covariance", pd.concat(covariance, ignore_index=True) if covariance else pd.DataFrame())


def evaluate(scores, settings, directory):
    scores = scores.copy()
    checkpoints = scores[[*KEYS, "checkpoint"]].drop_duplicates()
    repeat = checkpoints.loc[checkpoints.duplicated(["day", "checkpoint"], keep=False)].copy()
    if len(repeat):
        offset = repeat.issue_at.dt.tz_convert("America/New_York").dt.strftime("%z")
        repeat["checkpoint"] += "/" + offset
        lookup = repeat.set_index(KEYS).checkpoint
        distinct = scores.set_index(KEYS).index.map(lookup)
        scores["checkpoint"] = np.where(pd.isna(distinct), scores.checkpoint, distinct)
    present = set(scores.model)
    endpoint_only = scores.model.str.startswith("raw_") & scores.model.str.endswith("_observed")
    endpoint_only &= ~scores.model.str.removesuffix("_observed").isin(present)
    scores.loc[endpoint_only, "diagnostic"] = True
    main = scores.loc[~scores.diagnostic]
    leaderboard = with_skill(main, ["model", "family", "distribution_kind"])
    _write(directory, "leaderboard", leaderboard)
    hourly = with_skill(main, ["model", "checkpoint"])
    _write(directory, "hourly", hourly)
    _write(directory, "stages", with_skill(main, ["model", "family", "distribution_kind", "stage"]))
    _write(directory, "stability", aggregate(main, ["model", "year", "season"]))
    expanded = main.assign(regime=main.regimes.str.split(",")).explode("regime")
    expanded = expanded.loc[expanded.regime.ne("")]
    if len(expanded):
        _write(directory, "regime_scores", with_skill(expanded, ["model", "regime", "stage"]))
        _write(directory, "regime_hourly", aggregate(expanded, ["model", "regime", "checkpoint"]))
        regime_diagnostics(expanded, settings, directory)
    else:
        _write(directory, "regime_scores", pd.DataFrame())
        _write(directory, "regime_hourly", pd.DataFrame())
    pair, corr = _paired(scores, settings)
    _write(directory, "paired", pair)
    _write(directory, "correlations", corr)
    main = main.loc[~main.model.str.endswith("_point")]
    exact = main.groupby("model").size()
    core = [m for m in ["seasonal_climatology", "raw_hrrr", "raw_ifs", "xgboost_network_matched",
        "lightgbm_network_matched", "tcn_network", "stgnn_dynamic", "chronos_network", "mos_stgnn"] if m in exact]
    joint = main.loc[main.model.isin(core)]
    joint = joint.loc[joint.groupby(KEYS).model.transform("nunique").eq(len(core))]
    _write(directory, "complete_case", aggregate(joint, ["model"]) if len(joint) else pd.DataFrame())
    oracle = main.groupby(KEYS, as_index=False).agg(hindsight_best_absolute_error=("absolute_error", "min"),
                                                   hindsight_best_crps=("crps", "min"), candidates=("model", "nunique"))
    _write(directory, "hindsight_oracle", oracle)
    disagreement = main.groupby(KEYS, as_index=False).agg(stage=("stage", "first"),
        model_spread_f=("median", "std"), models=("model", "nunique"))
    _write(directory, "forecast_disagreement", disagreement)
    evolution_diagnostics(scores, settings, directory)
