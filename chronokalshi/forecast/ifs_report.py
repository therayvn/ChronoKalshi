"""Paired IFS HRES evaluation and validation-only probability pooling."""

import json
from time import perf_counter

from joblib import load
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ..store import atomic
from .blending import day_weights, fit_pool, fit_pool_gram
from .extended_metrics import clock_slot
from .full_gnn_report import LABELS, listed_brackets, score, summarize, support
from .ifs_features import read_archive
from .ifs_run import CHRONOS3_BLEND, CHRONOS3_MODELS, KEY, save_mass
from .run import write

REF = "calibrated_ifs_archived_hours"
POOL = "ensemble_ifs"
GNNS = ("full_gnn", "stgnn_ifs")


def active_model(name):
    return (not name.startswith("chronos") or name == CHRONOS3_BLEND or
            name.removesuffix("_calibrated") in CHRONOS3_MODELS)


def load_predictions(output, rows, settings):
    keys = pd.MultiIndex.from_frame(rows[KEY])
    probabilities = {}
    for path in sorted((output / "predictions").glob("*.parquet")):
        if path.stem == POOL or not active_model(path.stem):
            continue
        frame = pd.read_parquet(path)
        ids = keys.get_indexer(pd.MultiIndex.from_frame(frame[KEY]))
        if (ids < 0).any() or len(set(ids)) != len(ids):
            raise ValueError(f"Prediction calendar mismatch for {path.stem}")
        mass = np.zeros((len(rows), len(support(settings))), dtype="float32")
        mass[ids] = np.stack(frame.pmf)
        probabilities[path.stem] = mass
    return probabilities


def cohort(probabilities, names):
    return np.logical_and.reduce([probabilities[name].sum(axis=1) > 0 for name in names])


def weights(cdf, truth, days, settings):
    n = cdf.shape[1]
    return fit_pool(cdf, truth, days, np.full(n, 1. / n), settings["blend_penalty"])


def fit_ensemble(output, rows, probabilities, fit, settings):
    fit = fit.to_numpy() if isinstance(fit, pd.Series) else fit
    minimum = settings["blend_min_days"]
    names = [name for name in probabilities if not name.startswith(("raw_", "bias_corrected_", "ensemble_"))
             and not name.endswith("_point") and cohort(probabilities, [name])[fit].mean() >= .90]
    while len(names) > 1:
        common = fit & cohort(probabilities, names)
        if rows.loc[common, "day"].nunique() >= minimum and common.sum() >= fit.sum() * .75:
            break
        names.remove(min(names, key=lambda name: cohort(probabilities, [name])[fit].sum()))
    if len(names) < 2:
        return [], None
    started = perf_counter()
    valid = cohort(probabilities, names)
    common = fit & valid
    days = rows.day.to_numpy()
    grid = support(settings)
    truth = rows.actual.to_numpy()[:, None] <= grid[:-1]
    vcdf = np.stack([probabilities[name][common].cumsum(axis=1)[:, :-1] for name in names], axis=1)
    errors = ((vcdf - truth[common, None]) * np.sqrt(day_weights(days[common]))[:, None, None])
    errors = errors.transpose(1, 0, 2).reshape(len(names), -1)
    gram = errors @ errors.T
    del errors
    pooled = fit_pool_gram(gram, np.full(len(names), 1. / len(names)), settings["blend_penalty"])
    slots = rows.checkpoint.to_numpy()
    weight_by_slot = {}
    out = np.zeros_like(probabilities[names[0]])
    for slot in pd.unique(slots):
        group = slots == slot
        fit_here = common & group
        w = pooled
        if rows.loc[fit_here, "day"].nunique() >= minimum:
            w = weights(vcdf[group[common]], truth[fit_here], days[fit_here], settings)
        weight_by_slot[slot] = w.tolist()
        # The shared validation cohort sets the weights. At replay time the pool
        # renormalizes those frozen weights over the available constituents.
        forecasts = np.stack([probabilities[name][group] for name in names], axis=-1)
        combined = forecasts @ w
        total = combined.sum(axis=1, keepdims=True)
        # If a slot's entire positive-weight set is missing, pool its available models equally.
        missing = total[:, 0] == 0
        combined[missing] = forecasts[missing].sum(axis=-1)
        total = combined.sum(axis=1, keepdims=True)
        out[group] = np.divide(combined, total, out=np.zeros_like(combined), where=total > 0)
    probabilities[POOL] = out
    atomic(output / "ensemble.json", lambda p: p.write_text(json.dumps(
        {"constituents": names, "static": pooled.tolist(), "by_checkpoint": weight_by_slot,
         "validation_rows": int(common.sum()), "validation_days": int(rows.loc[common, "day"].nunique())}, indent=2)))
    write(output, "ensemble_weights", pd.DataFrame(weight_by_slot, index=names).rename_axis("model").reset_index()
          .melt("model", var_name="checkpoint", value_name="weight"))
    write(output, "ensemble_error_correlations", pd.DataFrame(
        {name: probabilities[name][common] @ grid - rows.actual.to_numpy()[common] for name in names}).corr()
          .rename_axis("model").reset_index())
    comparison = []
    testing = rows.split.eq("test").to_numpy() & valid
    if testing.any():
        # Static refits use identical validation and test keys for every removal.
        test_error = np.stack([probabilities[name][testing].cumsum(axis=1)[:, :-1] - truth[testing]
                               for name in names]).reshape(len(names), -1)
        test_gram = (test_error @ test_error.T) / testing.sum()
        del test_error
        full_loss = float(pooled @ test_gram @ pooled)
        solo_validation = np.square(vcdf - truth[common, None, :]).sum(axis=2).mean(axis=0)
        best = int(solo_validation.argmin())
        standalone = float(test_gram[best, best])
        optimized = np.square(out[testing].cumsum(axis=1)[:, :-1] - truth[testing]).sum(axis=1)
        write(output, "ensemble_vs_standalone", pd.DataFrame([{
            "standalone_selected_on_validation": names[best], "standalone_crps": standalone,
            "ensemble_crps": optimized.mean(), "ensemble_minus_standalone_crps": optimized.mean() - standalone,
            "test_issues": int(testing.sum()),
        }]))
        for i, name in enumerate(names):
            keep = np.arange(len(names)) != i
            reduced = fit_pool_gram(gram[np.ix_(keep, keep)], np.full(keep.sum(), 1. / keep.sum()),
                                    settings["blend_penalty"])
            removed = float(reduced @ test_gram[np.ix_(keep, keep)] @ reduced)
            comparison.append(dict(model=name, full_static_crps=full_loss, without_model_crps=removed,
                                   incremental_crps=removed - full_loss, issues=int(testing.sum())))
    write(output, "ensemble_removal", pd.DataFrame(comparison))
    return names, perf_counter() - started


def score_all(rows, probabilities, settings):
    random = np.random.default_rng(settings["seed"]).random(len(rows))
    tables = []
    for name, mass in probabilities.items():
        use = (mass.sum(axis=1) > 0) & rows.split.eq("test")
        if use.any():
            tables.append(score(rows.loc[use], mass[use], settings, fractions=random[use]).assign(model=name))
    return pd.concat(tables, ignore_index=True)


def spaghetti(hourly, *, focus=False, title=None):
    palette = {"full_gnn": "#0b70c9", "stgnn_ifs": "#9736a8", "full_gnn_aggregated": "#3d697b",
               "full_gnn_12h": "#425fb0", REF: "#008466",
               "raw_ifs_archived_hours": "#2f3a46", "raw_ifs_daily": "#2f3a46", POOL: "#c53e12"}
    labels = LABELS | {"stgnn_ifs": "Original GNN", REF: "Calibrated IFS HRES (archived hours)",
                       "raw_ifs_archived_hours": "Raw IFS HRES (archived hours)",
                       "raw_ifs_daily": "Raw IFS HRES (complete day)", POOL: "Optimized ensemble"}
    fig = go.Figure()
    for i, (name, group) in enumerate(hourly.groupby("model", sort=True)):
        graph = ("gnn" in name or name.startswith(("graph_", "matched_", "nwp_only_", "nwp_without_")))
        if focus and not (graph or name in palette):
            continue
        group = group.sort_values("slot")
        fig.add_scatter(x=group.slot, y=group.crps, text=group.issues, mode="lines", name=labels.get(name, name),
                        line=dict(color=palette.get(name, px.colors.qualitative.Dark24[i % 24]),
                                  width=3.4 if name in palette else 1.4,
                                  dash="dash" if name.startswith(("raw_", "bias_corrected_")) else "solid"),
                        opacity=1. if name in palette else .67,
                        hovertemplate="%{y:.3f} °F · %{text} issues<extra>%{fullData.name}</extra>")
    hours = list(range(-14, 25, 2)) + [25]
    fig.update_layout(template="plotly_white", title=title, height=680, yaxis_title="Settlement CRPS (°F)",
                      xaxis_title="Forecast issuance (Eastern Time)",
                      xaxis=dict(tickvals=hours, ticktext=[
                          "Settlement" if h == 25 else f"{'Prior ' if h < 0 else ''}{h % 24:02d}:00" for h in hours]))
    return fig


def condition_scores(scores):
    subset = scores.loc[scores.model.isin([*GNNS, "full_gnn_nwp_only", REF, "raw_ifs_archived_hours", POOL])].copy()
    if subset.empty:
        return pd.DataFrame()
    subset["run_age"] = pd.cut(subset.run_age_hours, [0, 10, 14, 18, 24, np.inf], right=False).astype(str)
    subset["since_release"] = pd.cut(subset.time_since_release_hours, [0, 2, 6, 10, np.inf], right=False).astype(str)
    subset["expected_peak"] = pd.cut(subset.hours_to_expected_peak, [-np.inf, -2, 0, 3, 8, np.inf]).astype(str)
    subset["observed_peak"] = pd.cut(subset.hours_to_observed_peak, [-np.inf, -2, 0, 3, 8, np.inf]).astype(str)
    subset["raw_error"] = pd.cut((subset.raw_ifs_archived_hours - subset.actual).abs(),
                                [-1, 2, 5, 10, np.inf]).astype(str)
    return pd.concat([summarize(subset.assign(value=subset[group].astype(str)), "value", "model")
                      .assign(condition=group)
                      for group in ("cycle", "run_age", "since_release", "expected_peak", "observed_peak", "raw_error", "season",
                                    "available_regime")], ignore_index=True)


def gnn_skill(scores):
    results = []
    for reference, candidate in ((REF, "stgnn_ifs"), (REF, "full_gnn"), ("stgnn_ifs", "full_gnn"),
                                 ("full_gnn_nwp_only", "full_gnn")):
        base = scores.loc[scores.model.eq(reference), [*KEY, "crps"]].rename(columns={"crps": "reference_crps"})
        match = scores.loc[scores.model.eq(candidate)].merge(base, on=KEY, validate="one_to_one")
        if match.empty:
            continue
        match["delta_crps"] = match.crps - match.reference_crps
        match["run_age_band"] = pd.cut(match.run_age_hours, [0, 10, 14, 18, 24, np.inf], right=False)
        match["release_age_band"] = pd.cut(match.time_since_release_hours, [0, 2, 6, 10, np.inf], right=False)
        for fields in (["operational_era"], ["operational_era", "slot"],
                       ["operational_era", "run_age_band"], ["operational_era", "release_age_band"]):
            stats = match.groupby(fields, observed=True, as_index=False).agg(
                delta_crps=("delta_crps", "mean"), issues=("delta_crps", "size"))
            for field in fields[1:]:
                if field.endswith("_band"):
                    stats[field] = stats[field].astype(str)
            results.append(stats.assign(reference=reference, candidate=candidate, group=fields[-1]))
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def paired_history(lake, scores):
    recipes = {"stgnn_ifs": "stgnn_stitched", "mos_stgnn_ifs": "mos_stgnn_stitched",
               "lightgbm_full_ifs": "lightgbm_full_extended", "xgboost_full_ifs": "xgboost_full_extended",
               "chronos3_nwp": "chronos3_nwp", "chronos3_spatial_residual": "chronos3_spatial_residual"}
    paired = []
    for run, mapping in (
        ("full_gnn_max", {name: name for name in scores.model.unique() if name.startswith("full_gnn")}),
        ("extended_probabilistic_max", recipes),
    ):
        path = lake / "forecast" / run / "scores.parquet"
        if not path.exists():
            continue
        old = pd.read_parquet(path, columns=[*KEY, "model", "crps", "actual"])
        old["issue_at"] = pd.to_datetime(old.issue_at, utc=True)
        for current, previous in mapping.items():
            match = scores.loc[scores.model.eq(current), [*KEY, "slot", "crps", "actual"]].merge(
                old.loc[old.model.eq(previous), [*KEY, "crps", "actual"]], on=[*KEY, "actual"],
                suffixes=("_ifs", "_historical"), validate="one_to_one")
            if len(match):
                paired.append(match.assign(model=current, previous_model=previous,
                                           delta_crps=match.crps_ifs - match.crps_historical))
    return pd.concat(paired, ignore_index=True) if paired else pd.DataFrame()


def ifs_stitch_control(lake, schedule):
    """Compare IFS on the same scored valid hours with and without future stitching."""
    rows = schedule.loc[schedule.split.eq("test") & schedule.initialization_time_utc.notna() &
                        schedule.raw_ifs_archived_hours.notna()].copy()
    if rows.empty:
        return pd.DataFrame()
    archive = read_archive(lake, rows.initialization_time_utc.min(), rows.end_at.max())
    archive = archive.loc[archive.station_id.eq("KNYC") & archive.variable.eq("temperature_2m")]
    oracle = archive.sort_values("forecast_lead_hours").drop_duplicates("valid_time_utc").set_index("valid_time_utc")
    exact = archive.set_index(["initialization_time_utc", "valid_time_utc"]).value
    valid = pd.DatetimeIndex(rows.start_at).as_unit("ns").asi8[:, None] + 3_600_000_000_000 * np.arange(24)
    UTC = pd.to_datetime(valid.ravel(), utc=True)
    keys = pd.MultiIndex.from_arrays([rows.initialization_time_utc.repeat(24), UTC])
    same_hours = exact.reindex(keys).to_numpy().reshape(valid.shape)
    newest = oracle.value.reindex(UTC).to_numpy().reshape(valid.shape)
    eligible = np.isfinite(same_hours) & np.isfinite(newest)
    same_hours = np.where(eligible, same_hours, -np.inf)
    newest = np.where(eligible, newest, -np.inf)
    rows["single_run"] = np.floor(same_hours.max(axis=1) * 1.8 + 32.5)
    rows["stitched_ifs"] = np.floor(newest.max(axis=1) * 1.8 + 32.5)
    rows["single_run_crps"] = abs(rows.single_run - rows.actual)
    rows["stitched_crps"] = abs(rows.stitched_ifs - rows.actual)
    rows["delta_crps"] = rows.single_run_crps - rows.stitched_crps
    rows["matched_hours"] = eligible.sum(axis=1)
    return rows.loc[rows.matched_hours.gt(0), [*KEY, "slot", "availability_basis", "matched_hours",
                                              "single_run_crps", "stitched_crps", "delta_crps"]]


def brier_scores(rows, probabilities, settings):
    outcome = support(settings)
    result = []
    for model, mass in probabilities.items():
        ids = rows.split.eq("test").to_numpy() & (mass.sum(axis=1) > 0)
        if not ids.any():
            continue
        actual = rows.actual.to_numpy()[ids]
        for low in range(0, 106, 5):
            event = (actual >= low) & (actual < low + 5)
            p = mass[ids][:, (outcome >= low) & (outcome < low + 5)].sum(axis=1)
            result.append(dict(model=model, bracket=f"{low}–{low + 4} °F", brier=np.mean((p - event)**2),
                               forecast_probability=p.mean(), frequency=event.mean(), issues=len(p)))
    return pd.DataFrame(result)


def report(lake, output, frame, blend, held, settings):
    diagnostics = frame.loc[held].copy()
    diagnostics["slot"] = clock_slot(diagnostics)
    diagnostics["season"] = pd.to_datetime(diagnostics.day).dt.month.mod(12).floordiv(3).map(
        dict(enumerate(["DJF", "MAM", "JJA", "SON"])))
    diagnostics["available_regime"] = np.select(
        [diagnostics.KNYC__wind_from_deg.between(60, 170), diagnostics.KNYC__temp_change_180.abs().ge(8),
         diagnostics.KNYC__cloud.ge(.75), diagnostics.KNYC__cloud.le(.25), diagnostics.KNYC__wind_kt.ge(14)],
        ["easterly flow", "rapid change", "cloudy", "clear", "windy"], default="other")
    position = np.stack(diagnostics.retro_temp_f)
    peak_valid = np.where(np.isfinite(position), position, -np.inf).argmax(axis=1)
    diagnostics["hours_to_observed_peak"] = np.where(
        np.isfinite(position).any(axis=1), peak_valid - (1440 - diagnostics.minutes_left) / 60., np.nan)
    training = frame.loc[frame.split.eq("train")].drop_duplicates("day")
    if not training.empty:
        temperature = np.stack(training.retro_temp_f)
        eligible = np.isfinite(temperature).any(axis=1)
        peaks = np.where(np.isfinite(temperature), temperature, -np.inf).argmax(axis=1)
        climatology = pd.Series(peaks[eligible]).groupby(training.day.str[5:7].to_numpy()[eligible]).median()
        fallback = diagnostics.day.str[5:7].map(climatology) - (1440 - diagnostics.minutes_left) / 60.
    else:
        fallback = np.nan
    diagnostics["hours_to_expected_peak"] = diagnostics.hours_to_ifs_peak.fillna(fallback)
    columns = [*KEY, "checkpoint", "split", "actual", "slot", "season", "available_regime", "cycle",
               "run_age_hours", "time_since_release_hours", "hours_to_expected_peak", "hours_to_observed_peak",
               "raw_ifs_archived_hours",
               "availability_basis", "complete_forward_temperature"]
    rows = diagnostics[columns].reset_index(drop=True)
    probabilities = load_predictions(output, rows, settings)
    if not probabilities:
        return
    models, elapsed = fit_ensemble(output, rows, probabilities, blend[held], settings)
    if elapsed is not None:
        mass = probabilities[POOL]
        have = mass.sum(axis=1) > 0
        save_mass(output, POOL, frame, np.flatnonzero(held)[have], mass[have],
                  {"family": "ensemble", "train_seconds": elapsed, "constituents": models})
    scores = score_all(rows, probabilities, settings)
    scores["operational_era"] = scores.availability_basis.isin(["recorded", "estimated"])
    write(output, "scores", scores)
    cost = pd.DataFrame([load(path) | {"model": path.stem}
                         for path in sorted((output / "costs").glob("*.joblib")) if active_model(path.stem)])
    write(output, "training", cost)
    paired_models = [name for name in scores.model.unique()
                     if name not in ("raw_ifs_daily", "bias_corrected_ifs_daily", "calibrated_ifs_daily")
                     and cohort(probabilities, [name])[rows.split.eq("test")].mean() >= .85]
    common = cohort(probabilities, paired_models) if paired_models else np.zeros(len(rows), dtype=bool)
    common_keys = rows.loc[common & rows.split.eq("test"), KEY]
    paired = scores.loc[scores.model.isin(paired_models)].merge(common_keys, on=KEY, validate="many_to_one")
    comparisons = {"available_period": scores, "operational_available": scores.loc[scores.operational_era],
                   "common_period": paired, "operational_common": paired.loc[paired.operational_era]}
    summary, hourly = [], []
    for period, table in comparisons.items():
        if table.empty:
            continue
        stats = summarize(table, "model")
        ref = table.loc[table.model.eq(REF), [*KEY, "crps"]].rename(columns={"crps": "reference_crps"})
        matched = table.merge(ref, on=KEY, validate="many_to_one")
        skill = matched.groupby("model")[["crps", "reference_crps"]].mean()
        stats["crps_skill"] = stats.model.map(1 - skill.crps / skill.reference_crps)
        stats["reference_paired_issues"] = stats.model.map(matched.groupby("model").size())
        summary.append(stats.assign(period=period))
        hourly.append(summarize(table, "model", "slot").assign(period=period))
    board = pd.concat(summary, ignore_index=True)
    write(output, "leaderboard", board.sort_values(["period", "crps"]))
    write(output, "hourly", pd.concat(hourly, ignore_index=True))
    write(output, "conditions", condition_scores(scores))
    write(output, "gnn_paired_skill", gnn_skill(scores))
    write(output, "bracket_brier", brier_scores(rows, probabilities, settings))
    listed = listed_brackets(lake, rows.loc[rows.split.eq("test")], {
        name: value[rows.split.eq("test")] for name, value in probabilities.items()}, settings)
    write(output, "listed_bracket_brier", listed)
    history = paired_history(lake, scores)
    write(output, "historical_comparison", history)
    if len(history):
        write(output, "historical_hourly", history.groupby(["model", "slot"], as_index=False).agg(
            change_crps=("delta_crps", "mean"), issues=("delta_crps", "size")))
    write(output, "ifs_stitched_control", ifs_stitch_control(lake, diagnostics))
    available = pd.concat(hourly, ignore_index=True)
    fig = spaghetti(available.loc[available.period.eq("available_period")], title="IFS HRES benchmark · available test forecasts")
    atomic(output / "crps_spaghetti.html", lambda path: fig.write_html(path, include_plotlyjs=True))
    matched_hours = available.loc[available.period.eq("operational_common")]
    if not matched_hours.empty:
        fig = spaghetti(matched_hours, title="IFS HRES benchmark · identical operational-era test keys")
        atomic(output / "crps_spaghetti_common.html", lambda path: fig.write_html(path, include_plotlyjs=True))
    fig = spaghetti(matched_hours if not matched_hours.empty else available.loc[available.period.eq("available_period")],
                    focus=True, title="GNN comparison")
    atomic(output / "crps_gnn.html", lambda path: fig.write_html(path, include_plotlyjs=True))
    atomic(output / "manifest.json", lambda path: path.write_text(json.dumps({
        "settings": settings, "matched_models": paired_models, "common_issues": len(common_keys),
        "operational_common_issues": int(paired.loc[paired.operational_era, KEY].drop_duplicates().shape[0]),
        "reference": REF, "test_days": int(rows.loc[rows.split.eq("test"), "day"].nunique()),
        "foundation_backbone": "Chronos 3 Tiny", "foundation_fine_tuning": False,
        "ensemble_constituents": models}, indent=2)))
