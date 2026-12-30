"""Dispatch-consistent ranking and paired calendar block intervals for the final report."""

import json

import numpy as np
import pandas as pd

from .artifacts import write

KEY = ["day", "issue_at"]
VALUES = ["crps", "absolute_error", "square_error", "error", "covered_90", "width_90"]


def clock_slot(frame):
    eastern = frame.issue_at.dt.tz_convert("America/New_York")
    offset = (eastern.dt.tz_localize(None).dt.normalize() - pd.to_datetime(frame.day)).dt.days
    hours = 24 * offset + eastern.dt.hour + eastern.dt.minute / 60
    return hours.mask(frame.checkpoint.eq("endpoint"), 25.)


def block_indices(days, settings):
    rng = np.random.default_rng(settings["seed"])
    block = min(len(days), settings["bootstrap_block_days"])
    starts = rng.integers(0, len(days) - block + 1,
                         size=(settings["bootstrap_repeats"], int(np.ceil(len(days) / block))))
    return (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :len(days)]


def interval(series, days, draws):
    values = series.reindex(days).to_numpy(dtype=float)
    samples = values[draws]
    count = np.isfinite(samples).sum(axis=1)
    resample = np.nansum(samples, axis=1) / np.where(count, count, np.nan)
    bounds = np.nanquantile(resample, [.025, .975]) if series.count() >= 8 else (np.nan, np.nan)
    return tuple(map(float, bounds))


def summarize(J, keys):
    days = J.groupby([*keys, "day"], observed=True)[VALUES].mean().reset_index()
    out = days.groupby(keys, observed=True)[VALUES].mean()
    out["dates"] = days.groupby(keys, observed=True).day.nunique()
    out["forecasts"] = J.groupby(keys, observed=True).size()
    out = out.rename(columns={"absolute_error": "mae", "error": "bias", "covered_90": "coverage_90"})
    out["rmse"] = np.sqrt(out.pop("square_error"))
    return out.reset_index()


def paired(base, alternative, days, draws, *, group=None):
    a = base[[*KEY, "crps", *([group] if group else [])]].rename(columns={"crps": "reference_crps"})
    joint = a.merge(alternative[[*KEY, "crps"]].rename(columns={"crps": "candidate_crps"}),
                    on=KEY, validate="one_to_one")
    cohorts = joint.groupby(group, sort=True) if group else [("Overall", joint)]
    rows = []
    for key, data in cohorts:
        daily = data.groupby("day")[["reference_crps", "candidate_crps"]].mean()
        delta = daily.reference_crps - daily.candidate_crps
        improvement = float(delta.mean())
        reference = float(daily.reference_crps.mean())
        low, high = interval(delta, days, draws)
        paired_values = daily.reindex(days).to_numpy()[draws]
        both = np.isfinite(paired_values[:, :, 0])
        baseline = np.nansum(paired_values[:, :, 0], axis=1)
        relative = np.divide(np.nansum(paired_values[:, :, 0] - paired_values[:, :, 1], axis=1) * 100,
                             baseline, out=np.full(len(draws), np.nan), where=(baseline > 0) & both.any(axis=1))
        rel_lo, rel_hi = (np.nanquantile(relative, [.025, .975]) if len(daily) >= 8 and np.isfinite(relative).any()
                          else (np.nan, np.nan))
        rows.append(dict(window=key, dates=len(daily), forecasts=len(data), baseline_crps=reference,
                         crps=float(daily.candidate_crps.mean()), improvement=improvement,
                         pct=100 * improvement / reference if reference else np.nan, low=low, high=high,
                         pct_low=rel_lo, pct_high=rel_hi))
    return rows


def evaluate(directory, scores, schedule, training, selection, settings):
    test = schedule.loc[schedule.split.eq("test")].copy()
    days = pd.Index(test.day.unique())
    draws = block_indices(days, settings)
    scores = scores.copy()
    scores["slot"] = clock_slot(scores)
    test["slot"] = clock_slot(test)
    leaderboard = summarize(scores, ["model"])
    timings = training.reindex(columns=["model", "family", "distribution", "single_ms", "batch_seconds", "inference_rows"])
    timings["batch_ms"] = timings.batch_seconds * 1000 / timings.inference_rows
    timing = timings.drop(columns=["batch_seconds", "inference_rows"])
    leaderboard = timing.merge(leaderboard, on="model", how="left")
    leaderboard["availability"] = leaderboard.forecasts.fillna(0) / len(test)
    leaderboard = leaderboard.sort_values("crps", na_position="last")
    write(directory, "leaderboard", leaderboard)
    windows = summarize(scores, ["model", "stage"])
    windows["availability"] = windows.forecasts / windows.stage.map(test.stage.value_counts())
    write(directory, "windows", windows.merge(timing, on="model", how="left"))
    hourly = summarize(scores, ["model", "slot"])
    cis = {(model, slot): interval(batch.groupby("day").crps.mean(), days, draws)
           for (model, slot), batch in scores.groupby(["model", "slot"])}
    hourly["low"], hourly["high"] = np.array([cis[(m, s)] for m, s in zip(hourly.model, hourly.slot)]).T
    write(directory, "hourly", hourly)
    by_model = {name: rows for name, rows in scores.groupby("model")}
    best, chosen = selection["best_individual"], selection["selected"]
    baselines = [best, "ensemble_equal", "ensemble_static", "ensemble_issuance", "ensemble_regime", "ensemble_dynamic",
                 *[m for m in by_model if m.startswith("raw_")]]
    increment = []
    for name in dict.fromkeys(baselines):
        if name == chosen or name not in by_model:
            continue
        for grouping in (None, "stage", "slot"):
            for row in paired(by_model[name], by_model[chosen], days, draws, group=grouping):
                row.update(reference=name, candidate=chosen, grouping=grouping or "overall")
                increment.append(row)
    skill = pd.DataFrame(increment)
    # Windows contain both text stages and numeric slots, so retain a stable string representation in Parquet.
    skill["window"] = skill.window.astype(str)
    write(directory, "incremental_skill", skill)
    chronos_skill = []
    if "chronos3_knyc" in by_model:
        for name, values in by_model.items():
            if not name.startswith("chronos3_") or name == "chronos3_knyc" or name.endswith("_point"):
                continue
            base = "lightgbm_full_extended" if name == "chronos3_lightgbm_residual" else "chronos3_knyc"
            for row in paired(by_model[base], values, days, draws):
                row.update(model=name, reference=base)
                chronos_skill.append(row)
    write(directory, "chronos_incremental", pd.DataFrame(chronos_skill))
    expanded = scores.assign(regime=scores.regimes.str.split(",")).explode("regime")
    expanded = expanded.loc[expanded.regime.notna() & expanded.regime.ne("")]
    regime_leaderboard = summarize(expanded, ["model", "regime"])
    regime_dates = test[["day", "regimes"]].drop_duplicates().assign(regime=lambda d: d.regimes.str.split(",")).explode("regime")
    regime_expected = regime_dates[["day", "regime"]].merge(test[["day", "issue_at"]], on="day").regime.value_counts()
    regime_leaderboard["availability"] = regime_leaderboard.forecasts / regime_leaderboard.regime.map(regime_expected)
    write(directory, "regime_leaderboard", regime_leaderboard.merge(timing, on="model", how="left"))
    regime = []
    adaptation = []
    for label, cohort in expanded.groupby("regime"):
        core = cohort.loc[cohort.model.eq(best)]
        for name, rows in cohort.groupby("model"):
            for row in paired(core, rows, days, draws):
                row.update(regime=label, model=name)
                regime.append(row)
        static = cohort.loc[cohort.model.eq("ensemble_static")]
        dynamic = cohort.loc[cohort.model.eq("ensemble_dynamic")]
        for row in paired(static, dynamic, days, draws):
            row["regime"] = label
            adaptation.append(row)
    write(directory, "regime_skill", pd.DataFrame(regime))
    write(directory, "regime_dynamic_skill", pd.DataFrame(adaptation))
    score = leaderboard.set_index("model").loc[chosen]
    compare = skill.loc[skill.grouping.eq("overall") & skill.reference.eq(best)].iloc[0]
    return json.loads(pd.Series(dict(test_crps=float(score.crps), test_mae=float(score.mae),
        test_rmse=float(score.rmse), test_coverage_90=float(score.coverage_90),
        paired_improvement_f=float(compare.improvement), paired_improvement_pct=float(compare.pct),
        paired_ci_f=[float(compare.low), float(compare.high)])).to_json())
