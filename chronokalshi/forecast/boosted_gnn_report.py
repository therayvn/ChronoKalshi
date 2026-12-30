"""Paired verification and forecast diagnostics for the Boosted GNN notebook."""

from time import perf_counter

import numpy as np
import pandas as pd

from ..temperature import floor_argument
from . import boosted_gnn as hybrid
from .data import NODE
from .extended_metrics import KEY, block_indices, interval
from .full_gnn_report import score, support, summarize as summarize_mass
from .run import write

MAIN = [hybrid.XGB, hybrid.STATIC, hybrid.BLEND, hybrid.FROZEN, hybrid.V1, hybrid.V2, hybrid.V3,
        hybrid.V4, hybrid.FIXED, hybrid.TIME]


def evaluate(frame, forecasts, archive, mask, settings):
    rows = frame.loc[mask, [*KEY, "actual", "availability_basis", "checkpoint", "observed_extreme"]].copy()
    rows["slot"] = hybrid.clock_slot(rows)
    rows["month"] = rows.day.str[:7]
    rows["operational"] = rows.availability_basis.isin(["estimated", "recorded"])
    fractions = np.random.default_rng(settings["seed"]).random(len(frame))[mask]
    levels = np.asarray(settings["quantiles"])
    grid = support(settings)
    distributions = archive | {name: forecast.pmf for name, forecast in forecasts.items()}
    parts = []
    for name, pmf in distributions.items():
        mass = pmf[mask]
        valid = mass.any(axis=1)
        if not valid.any():
            continue
        cdf = mass[valid].cumsum(axis=1)
        quantiles = grid[np.stack([(cdf < level).sum(axis=1) for level in levels], axis=1).clip(max=len(grid) - 1)]
        errors = rows.actual.to_numpy()[valid, None] - quantiles
        scored = score(rows.loc[valid], mass[valid], settings, fractions=fractions[valid])
        scored["pinball"] = np.maximum(errors * levels, errors * (levels - 1)).mean(axis=1)
        scored["model"] = name
        if name in forecasts:
            forecast = forecasts[name]
            scored["weight"] = forecast.weight[mask][valid]
            scored["correction_mae"] = abs(forecast.correction[mask][valid]).mean(axis=1)
            scored["median_correction"] = forecast.correction[mask][valid, settings["quantiles"].index(.5)]
        parts.append(scored)
    return pd.concat(parts, ignore_index=True)


def summarize(scores, keys):
    stats = summarize_mass(scores, *keys)
    extras = (scores.groupby([*keys, "day"], observed=True).pinball.mean()
              .groupby(keys, observed=True).mean().rename("pinball").reset_index())
    stats = stats.merge(extras, on=keys, validate="one_to_one")
    reference = stats.loc[stats.model.eq(hybrid.BLEND)]
    by = [key for key in keys if key != "model"]
    if by:
        stats = stats.merge(reference[[*by, "crps"]].rename(columns={"crps": "blend_crps"}), on=by,
                            how="left", validate="many_to_one")
    else:
        stats["blend_crps"] = reference.crps.iat[0] if len(reference) else np.nan
    stats["gain"] = stats.blend_crps - stats.crps
    stats["skill"] = stats.gain / stats.blend_crps.replace(0, np.nan)
    return stats.sort_values([*by, "crps"], ignore_index=True)


def measure_latency(model, frame, paths, banks, sample):
    """Warmed one-issue CPU latency from assembled inputs, including distribution construction."""
    row = frame.iloc[[sample]]
    future, tabular = paths[0][[sample]], paths[1].iloc[[sample]]
    timers = {}
    for name in (hybrid.XGB, hybrid.STATIC, hybrid.BLEND):
        if name == hybrid.XGB:
            from .models import apply_residual_samples
            from .ifs_inference import sample_mass

            def predict():
                xgb = model.xgb
                point = xgb["point"].predict(row[xgb["features"]].astype("float32"))
                point += row[xgb["residual_base"]].to_numpy()
                return sample_mass(apply_residual_samples(row, point, model.settings, xgb["calibration"])[0],
                                   model.settings)
        elif name == hybrid.STATIC:
            def predict():
                q = hybrid.predict_neural_batch(model.static.saved, row, model.settings, model=model.static.model)
                return hybrid.settlement_mass(q, floor_argument(row, model.settings["target"], model.settings["measurement_slack_f"]), model.settings)
        else:
            def predict():
                return hybrid.benchmark_mass(row, model.xgb, model.static, model.settings)
        timers[name] = _latency(predict)
    for name in (hybrid.FROZEN, *model.manifest["variants"]):
        key = "primary" if name == hybrid.FROZEN else model.manifest["variants"][name]["encoder"]

        def predict():
            base, design, *_ = model.prepare(row, None, banks[key][3], key, paths=(future, tabular))
            return base if name == hybrid.FROZEN else model.forecast_prepared(row, base, design, name)

        timers[name] = _latency(predict)
    return pd.DataFrame([dict(model=name, median_ms=timing[0], p95_ms=timing[1], repeats=timing[2])
                         for name, timing in timers.items()])


def _latency(predict, repeats=20):
    predict()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        predict()
        times.append((perf_counter() - start) * 1000)
    return *np.quantile(times, [.5, .95]), repeats


def regime_flags(frame, design, archive, settings):
    temp_change = frame.KNYC__temp_change_180
    cloud = frame.KNYC__cloud
    wind = frame.KNYC__wind_kt
    coastal = frame[[f"{s}__temp_f" for s in ("KLGA", "KFRG", "KISP")]].mean(axis=1)
    inland = frame[[f"{s}__temp_f" for s in ("KCDW", "KSMQ")]].mean(axis=1)
    h = np.stack(frame.history).reshape(len(frame), settings["context_steps"], len(settings["station_ids"]), len(NODE))
    older = h[:, -4, 0]
    pressure_delta = frame.KNYC__pressure_hpa - older[:, NODE.index("pressure_hpa")]
    old_u, old_v = older[:, NODE.index("wind_u")], older[:, NODE.index("wind_v")]
    old_wind = np.degrees(np.arctan2(-old_u, -old_v)) % 360
    marine_now = frame.KNYC__wind_from_deg.between(60, 170)
    marine_before = (old_wind >= 60) & (old_wind <= 170)
    grid = support(settings)
    xgb, static = archive[hybrid.XGB], archive[hybrid.STATIC]
    both = xgb.any(axis=1) & static.any(axis=1)
    return pd.DataFrame({
        "Clear-sky radiative heating proxy": cloud.le(.25) & frame.solar_elevation.gt(10) & temp_change.ge(2),
        "Cloud cover transition": abs(cloud - older[:, NODE.index("cloud")]).ge(.5),
        "Sea breeze proxy": marine_now & ~marine_before & np.isfinite(old_wind) & wind.ge(4) &
                            (coastal - inland).le(-3) & frame.solar_elevation.gt(0),
        "Frontal passage proxy": (temp_change.le(-8) & pressure_delta.ge(2)) |
                                 (temp_change.ge(8) & pressure_delta.le(-2)),
        "Rapid temperature change": temp_change.abs().ge(8),
        "Strong wind": wind.ge(14),
        "Weak wind": wind.le(5),
        "Large spatial temperature gradient": design.station_temp_range.ge(8) & frame.network_coverage.ge(4),
        "High NWP uncertainty proxy": design.nwp_run_revision_abs.ge(5),
        "Large model disagreement": both & (np.abs(xgb @ grid - static @ grid) >= 5),
    }, index=frame.index)


def paired_table(scores, settings, groups=()):
    output = []
    for identity, cohort in scores.groupby("cohort", sort=False):
        calendar = pd.Index(pd.date_range(cohort.day.min(), cohort.day.max()).strftime("%Y-%m-%d"), name="day")
        draws = block_indices(calendar, settings)
        for key, block in ([("All", cohort)] if not groups else cohort.groupby(list(groups), observed=True)):
            daily = block.groupby(["day", "model"], observed=True).crps.mean().unstack("model")
            reference = daily.get(hybrid.BLEND)
            if reference is None:
                continue
            for name in daily:
                pair = pd.concat([reference.rename("blend"), daily[name].rename("candidate")], axis=1).dropna()
                delta = pair.blend - pair.candidate
                if not len(delta):
                    continue
                lo, hi = interval(delta, calendar, draws)
                values = key if isinstance(key, tuple) else (key,)
                output.append(dict(cohort=identity, model=name, **dict(zip(groups, values, strict=bool(groups))),
                    days=len(pair), gain=delta.mean(), skill=delta.mean() / pair.blend.mean(),
                    ci_low=lo, ci_high=hi))
    return pd.DataFrame(output)


def case_tables(output, scores, frame, archive, forecasts, settings, selected):
    test = scores.loc[scores.cohort.eq("Operational era · Both benchmarks")]
    daily = test.groupby(["day", "model"]).crps.mean().unstack()
    improvement = (daily[hybrid.BLEND] - daily[selected]).sort_values()
    if improvement.empty:
        return
    grid = support(settings)
    xgb, static = archive[hybrid.XGB], archive[hybrid.STATIC]
    both = xgb.any(axis=1) & static.any(axis=1)
    disagreement = pd.Series(np.where(both, abs(xgb @ grid - static @ grid), np.nan), index=frame.index)
    days = frame.loc[frame.day.isin(improvement.index)].drop_duplicates("day").set_index("day")
    trajectory = np.stack(days.verification).reshape(len(days), -1, len(settings["station_ids"]))[..., 0]
    valid = np.isfinite(trajectory)
    high_hour = pd.Series(np.where(valid.any(axis=1), np.where(valid, trajectory, -np.inf).argmax(axis=1), np.nan),
                          index=days.index)
    rapid = frame.KNYC__temp_change_180.abs().groupby(frame.day).max().reindex(days.index)
    rankings = [
        ("Largest improvement", improvement.sort_values(ascending=False)),
        ("Largest deterioration", improvement),
        ("Strong model disagreement", disagreement.groupby(frame.day).max().reindex(days.index).sort_values(ascending=False)),
        ("Early observed high", high_hour.sort_values()),
        ("Late observed high", high_hour.sort_values(ascending=False)),
        ("Rapid observed temperature change", rapid.sort_values(ascending=False)),
    ]
    cases = {}
    for label, ranking in rankings:
        for day, value in ranking.dropna().items():
            if day not in cases:
                cases[day] = label
                break
    metrics, distributions, observed = [], [], []
    plot_models = (hybrid.XGB, hybrid.STATIC, hybrid.BLEND, selected)
    masses = archive | {selected: forecasts[selected].pmf}
    for day, label in cases.items():
        rows = frame.loc[frame.day.eq(day)].copy()
        ids = rows.index.to_numpy()
        fits = test.loc[test.day.eq(day) & test.model.isin(plot_models)]
        metrics.append(fits.assign(case=label))
        target = days.loc[day]
        observed.append(pd.DataFrame({"day": day, "case": label, "temp_f": trajectory[days.index.get_loc(day)],
            "valid_at": pd.date_range(target.start_at, periods=trajectory.shape[1], freq="h"),
            "actual": target.actual}))
        for name in plot_models:
            mass = masses[name][ids].astype(np.float32, copy=False)
            use = mass.any(axis=1)
            distributions.append(rows.loc[use, KEY].assign(model=name, case=label, pmf=list(mass[use])))
    write(output, "case_scores", pd.concat(metrics, ignore_index=True))
    write(output, "case_pmfs", pd.concat(distributions, ignore_index=True))
    write(output, "case_observations", pd.concat(observed, ignore_index=True))


def report(output, model, frame, forecasts, archive, masks, design, trace, raw_delta, latency, stability):
    settings = model.settings
    selected = model.manifest["validation_selected"]
    test = masks["test"]
    both = archive[hybrid.XGB].any(axis=1) & archive[hybrid.STATIC].any(axis=1)
    valid = archive[hybrid.BLEND].any(axis=1)
    operational = frame.availability_basis.isin(["estimated", "recorded"]).to_numpy()
    scores = evaluate(frame, forecasts, archive, test & valid, settings)
    subsets = [
        ("All replay · Both benchmarks", frame.loc[test & both, KEY], None),
        ("Operational era · Both benchmarks", frame.loc[test & both & operational, KEY], None),
        ("All replay · With fallback", frame.loc[test & valid, KEY], hybrid.XGB),
    ]
    comparisons = pd.concat([
        scores.loc[~scores.model.eq(drop)].merge(keys, on=KEY, validate="many_to_one").assign(cohort=name)
        for name, keys, drop in subsets
    ], ignore_index=True)
    leaderboard = summarize(comparisons, ["cohort", "model"]).merge(latency, on="model", validate="many_to_one")
    intervals = paired_table(comparisons, settings)
    hourly = summarize(comparisons, ["cohort", "slot", "model"])
    monthly = paired_table(comparisons, settings, ["month"])
    heatmap = summarize(comparisons, ["cohort", "slot", "month", "model"])
    write(output, "leaderboard", leaderboard)
    leaderboard.to_csv(output / "model_comparison.csv", index=False)
    for name, table in (("scores", scores), ("paired", intervals), ("hourly", hourly),
                        ("monthly", monthly), ("heatmap", heatmap)):
        write(output, name, table)
    primary = comparisons.loc[comparisons.cohort.eq("Operational era · Both benchmarks")]
    audit = primary.loc[primary.model.isin([hybrid.XGB, hybrid.STATIC, hybrid.BLEND])].copy()
    audit["window"] = np.select([audit.slot.lt(0), audit.slot.lt(8), audit.slot.lt(14)],
                                ["Prior day", "00:00–07:59", "08:00–13:59"], default="14:00–settlement")
    write(output, "benchmark_windows", summarize(audit, ["window", "model"]))
    pit = comparisons.loc[comparisons.model.isin(MAIN)].copy()
    pit["bin"] = np.minimum((pit.pit * 10).astype(int), 9)
    pit = (pit.groupby(["cohort", "model", "bin"], observed=True).size().rename("count").reset_index())
    pit["frequency"] = pit["count"] / pit.groupby(["cohort", "model"])["count"].transform("sum")
    write(output, "calibration", pit)
    flags = regime_flags(frame, design, archive, settings)
    regime_scores = []
    for regime in flags:
        memberships = frame.loc[test & flags[regime].to_numpy(), KEY]
        if len(memberships):
            regime_scores.append(primary.merge(memberships, on=KEY, validate="many_to_one").assign(regime=regime))
    write(output, "regimes", paired_table(pd.concat(regime_scores), settings, ["regime"]))

    ids = np.flatnonzero(test & both & operational)
    review = frame.loc[ids, KEY].assign(slot=design.issue_slot, spread=design.gnn_sd,
        median_update=raw_delta[ids, settings["quantiles"].index(.5)],
        effective_median=forecasts[selected].correction[ids, settings["quantiles"].index(.5)],
        correction_magnitude=np.abs(forecasts[selected].correction[ids]).mean(axis=1),
        actual=frame.actual, gnn_median=forecasts[hybrid.FROZEN].quantiles[ids, settings["quantiles"].index(.5)])
    for j, station in enumerate(settings["station_ids"]):
        review[f"attention_{station}"] = trace["attention"][ids, j]
    write(output, "corrections", review)
    weight_rows = [review[[*KEY, "slot"]].assign(method=name, weight=forecasts[name].weight[ids])
                   for name in (hybrid.V2, hybrid.V3, hybrid.V4, hybrid.TIME, hybrid.FIXED)]
    weight_rows.extend(review[[*KEY, "slot"]].assign(method=name, weight=weight[ids]) for name, weight in stability)
    write(output, "weights", pd.concat(weight_rows, ignore_index=True))
    rng = np.random.default_rng(settings["seed"])
    sample = np.sort(rng.choice(ids, size=min(768, len(ids)), replace=False))
    columns = model.manifest["variants"][hybrid.V2]["columns"]
    shap = model.explain_median(hybrid.V2, design.iloc[sample])
    np.testing.assert_allclose(shap.sum(axis=1), raw_delta[sample, settings["quantiles"].index(.5)], atol=2e-5)
    abs_shap = np.abs(shap[:, :-1])
    importance = pd.DataFrame({"feature": columns, "group": [model.manifest["feature_groups"][c] for c in columns],
                               "mean_abs_shap": abs_shap.mean(axis=0)})
    write(output, "shap", importance.sort_values("mean_abs_shap", ascending=False))
    groups = importance.groupby("group", sort=False).indices
    grouped = pd.DataFrame([{"group": name, "mean_abs_shap": np.abs(shap[:, inds].sum(axis=1)).mean(),
                             "sum_mean_abs_shap": abs_shap[:, inds].mean(axis=0).sum()}
                            for name, inds in groups.items()])
    write(output, "shap_groups", grouped)
    diagnostic = []
    for label, mask in (("Correction fit · in sample", masks["correction_fit"]),
                        ("Gate fit · out of sample", masks["gate_fit"]),
                        ("Selection · out of sample", masks["selection"]), ("Test · out of sample", test)):
        segment = evaluate(frame, {name: forecasts[name] for name in (hybrid.FROZEN, hybrid.V1, hybrid.V2)},
                           {}, mask, settings)
        diagnostic.append(summarize(segment, ["model"]).assign(period=label))
    write(output, "embedding_diagnostics", pd.concat(diagnostic, ignore_index=True))
    case_tables(output, comparisons, frame, archive, forecasts, settings, selected)

    result = intervals.loc[intervals.cohort.eq("Operational era · Both benchmarks") & intervals.model.eq(selected)].iloc[0]
    months = monthly.loc[monthly.cohort.eq(result.cohort) & monthly.model.eq(selected) & monthly.days.ge(14)]
    minimum = settings["blend_min_improvement_f"]
    supported = (result.ci_low > minimum and (months.gain > 0).mean() >= 2 / 3)
    decision = dict(validation_selected=selected, operational_gain=float(result.gain),
                    ci_low=float(result.ci_low), ci_high=float(result.ci_high),
                    minimum_gain=minimum, positive_months=int(months.gain.gt(0).sum()), months=len(months),
                    production_recommendation=selected if supported else hybrid.BLEND)
    from .boosted_gnn_run import save_json
    save_json(output / "decision.json", decision)
