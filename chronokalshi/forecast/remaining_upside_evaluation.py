"""Paired settlement verification and weather-regime diagnostics."""

import json
import logging

import numpy as np
import pandas as pd
from ..temperature import HIGH_COLUMNS, floor_argument
import pyarrow.parquet as pq

from ..store import atomic
from .boosted_gnn_run import DEFAULT_BENCHMARK
from .settlement_prices import archived_market, price_snapshots
from .deterministic_evaluation import archived
from .deterministic_models import PRIMARY
from .distributions import settlement_bins
from .deterministic_models import attribution_ids
from .extended_metrics import KEY, block_indices
from .settlement_scores import score, support
from .models import tree_attributions
from .remaining_upside import settlement_bucket_probabilities
from .artifacts import write

LOG = logging.getLogger(__name__)
ARCHIVE = {
    "xgboost_full_ifs": "Archived Direct XGBoost", "lightgbm_full_ifs": "Archived Direct LightGBM",
    "xgboost_residual_ifs_residual_calibrated": "Archived Residual XGBoost",
    "lightgbm_residual_ifs_residual_calibrated": "Archived Residual LightGBM",
    "stgnn_static": "Archived Static GNN", "full_gnn": "Archived Full GNN",
}
GROUPS = ("hour", "minutes_left", "season", "regime", "peak_timing", "realized_weather", "front_proxy",
          "disagreement", "floor_group")
IDENTITY = ["model", "configuration", "architecture", "objective", "method"]


def market_inputs(lake, frame, grid):
    directory = lake / "forecast/kalshi_market_evaluation"
    files = ("settlement_event_audit", "settlement_contract_audit", "hourly_contract_prices")
    if not all((directory / f"{name}.parquet").is_file() for name in files):
        return {}, {}
    events, contracts, prices = archived_market(lake)
    if events.empty or contracts.empty or prices.empty:
        return {}, {}
    audit, listings, group, winner, prices, _ = price_snapshots(frame, events, contracts, prices, grid)
    agrees = audit.actual.eq(frame.actual).to_numpy()
    valid_bucket = (group >= 0) & (winner >= 0) & agrees & audit.market_window.to_numpy()
    buckets, market = {}, {}
    for index, (membership, low, high, _, tickers) in enumerate(listings):
        ids = np.flatnonzero(valid_bucket & (group == index))
        if not len(ids):
            continue
        buckets[index] = (ids, low, high, tickers, winner[ids])
        available = ids[audit.complete.iloc[ids].to_numpy()]
        if not len(available):
            continue
        # The exchange implies bucket probabilities. Spread finite buckets uniformly
        # over their integers and place open-tail buckets at their finite boundary.
        allocation = membership.T.astype(float)
        if np.isneginf(low[0]):
            allocation[0] = grid == high[0]
        if np.isposinf(high[-1]):
            allocation[-1] = grid == low[-1]
        allocation /= allocation.sum(axis=1, keepdims=True)
        market[index] = (available, prices[available, :len(low)] @ allocation)
    return buckets, market


def forecast_rows(frame, ids, mass, settings, name, metadata, buckets, exceed=None):
    grid = support(settings)
    rows = frame.iloc[ids]
    cols = [*KEY, "actual", *GROUPS, "observed_extreme", "KNYC__temp_f"]
    result = score(rows[cols], mass, settings, fractions=rows.pit_fraction.to_numpy())
    high = rows.observed_extreme.to_numpy()
    actual = rows.actual.to_numpy()
    if exceed is None:
        exceed = (mass * (grid[None, :] > high[:, None])).sum(axis=1)
    result["p_exceed"] = np.clip(exceed, 0, 1)
    result["p_no_additional_warming"] = 1. - result.p_exceed
    result["exceeded"] = actual > high
    result["exceedance_brier"] = (exceed - result.exceeded) ** 2
    result["realized_upside_high"] = actual - high
    result["realized_upside_latest"] = actual - rows.KNYC__temp_f
    result["predicted_upside_high"] = result["median"] - high
    result["predicted_upside_latest"] = result["median"] - rows.KNYC__temp_f
    result["upside_error"] = result.predicted_upside_high - result.realized_upside_high
    index = settlement_bins(actual, grid[1], grid[-2]) - grid[0]
    mass_at = mass[np.arange(len(mass)), index]
    result["zero_mass_at_truth"] = mass_at <= 0
    result["nll"] = -np.log(mass_at.clip(1e-12, 1))
    result["unsupported_truth"] = actual < np.floor(high + .5)
    result["floor_group"] = np.where(result.unsupported_truth, "official high below floor", "official high in support")
    positions = pd.Index(ids)
    brier, nll = np.full(len(ids), np.nan), np.full(len(ids), np.nan)
    ticker_rows, probabilities = [None] * len(ids), [None] * len(ids)
    for sample, low, high, tickers, winner in buckets.values():
        locations = positions.get_indexer(sample)
        good = locations >= 0
        if not good.any():
            continue
        at = locations[good]
        p = settlement_bucket_probabilities(mass[at], grid, low, high)
        y = np.eye(p.shape[1])[winner[good]]
        brier[at] = np.square(p - y).sum(axis=1)
        nll[at] = -np.log((p * y).sum(axis=1).clip(1e-12, 1))
        for index, prob in zip(at, p, strict=True):
            ticker_rows[index], probabilities[index] = tickers, prob.astype("float32")
    return result.assign(bucket_brier=brier, bucket_nll=nll, bucket_tickers=ticker_rows,
                         bucket_probabilities=probabilities, model=name, **metadata)


def take(frame, archived_table):
    index = pd.MultiIndex.from_frame(frame[KEY])
    ids = index.get_indexer(pd.MultiIndex.from_frame(archived_table[KEY]))
    keep = ids >= 0
    ids = ids[keep]
    if len(ids) != len(np.unique(ids)):
        raise ValueError("Duplicate prediction keys")
    return ids, keep


def baselines(lake, frame, settings):
    path = lake / DEFAULT_BENCHMARK / "predictions"
    for file, label in ARCHIVE.items():
        source = path / f"{file}.parquet"
        if source.is_file():
            table = pd.read_parquet(source)
            ids, keep = take(frame, table)
            if keep.any():
                mass = np.stack(table.pmf[keep])
                yield label, ids, mass
    ids, mass = archived(lake, frame, settings)
    if len(ids):
        yield "Archived Crazy 8", ids, mass
    grid = support(settings)
    for config, sources in PRIMARY.items():
        point = frame[[f"raw_{source}" for source in sources]].mean(axis=1, skipna=False).to_numpy()
        ids = np.flatnonzero(np.isfinite(point))
        if len(ids):
            bin_at = settlement_bins(point[ids], grid[1], grid[-2]) - grid[0]
            yield f"Raw {config}", ids, np.eye(len(grid), dtype="float32")[bin_at]


def summaries(scores):
    metrics = ("crps", "absolute_error", "square_error", "nll", "bucket_brier", "bucket_nll",
               "exceedance_brier", "upside_error", "zero_mass_at_truth", "unsupported_truth",
               "covered_50", "covered_80", "covered_90", "width_90")
    result = []
    for field in ("overall", *GROUPS):
        keys = IDENTITY if field == "overall" else [*IDENTITY, field]
        groups = scores.groupby(keys, observed=True)
        by_day = scores.groupby([*keys, "day"], observed=True)[list(metrics)].mean()
        table = by_day.groupby(level=keys, observed=True).mean()
        table["issues"], table["days"] = groups.size(), by_day.groupby(level=keys, observed=True).size()
        table["bucket_issues"] = groups.bucket_brier.count()
        table["rmse"] = np.sqrt(table.pop("square_error"))
        table = table.rename(columns={"absolute_error": "mae"}).reset_index()
        table["group"] = field
        table["window"] = "Overall" if field == "overall" else table.pop(field).astype(str)
        result.append(table)
    return pd.concat(result, ignore_index=True)


def reliability(scores, levels):
    paths = []
    keys = [*IDENTITY, "hour"]
    with_bins = scores.assign(probability_bin=np.minimum((scores.p_exceed * 10).astype(int), 9))
    exceed = with_bins.groupby([*keys, "probability_bin"], observed=True).agg(
        issues=("day", "size"), mean_probability=("p_exceed", "mean"),
        observed_frequency=("exceeded", "mean")).reset_index()
    for level in levels:
        table = scores.assign(in_quantile=scores.pit <= level)
        coverage = table.groupby(keys, observed=True).agg(
            issues=("day", "size"), coverage=("in_quantile", "mean")).reset_index()
        paths.append(coverage.assign(level=level))
    return exceed, pd.concat(paths, ignore_index=True)


def paired_rows(left, right, day_index, counts, group):
    columns = [*KEY, "crps", *([group] if group else [])]
    samples = left[columns].merge(right[KEY + ["crps"]], on=KEY, validate="one_to_one",
                                  suffixes=("_reference", "_candidate"))
    batches = samples.groupby(group, observed=True) if group else [("Overall", samples)]
    for key, rows in batches:
        if rows.empty:
            continue
        daily = rows.groupby("day")[["crps_reference", "crps_candidate"]].mean()
        delta = daily.crps_reference - daily.crps_candidate
        ci = (np.nan, np.nan)
        if len(daily) >= 8:
            weights = counts[:, day_index.get_indexer(daily.index)]
            denominator = weights.sum(axis=1)
            values = np.einsum("ij,j->i", weights, delta.to_numpy())
            ci = np.quantile(values[denominator > 0] / denominator[denominator > 0], [.025, .975])
        yield dict(window=key, dates=len(daily), forecasts=len(rows), baseline_crps=daily.crps_reference.mean(),
                   crps=daily.crps_candidate.mean(), improvement=delta.mean(), low=ci[0], high=ci[1])


def comparisons(scores, settings):
    results = []
    for config, subset in scores.groupby("configuration", observed=True):
        by_model = dict(iter(subset.groupby("model", sort=False)))
        info = subset[IDENTITY].drop_duplicates().set_index("model")
        days = pd.Index(subset.day.unique()).sort_values()
        draws = block_indices(days, settings)
        counts = np.stack([np.bincount(draw, minlength=len(days)) for draw in draws])
        for candidate, row in info.loc[info.objective.isin(("latest", "high"))].iterrows():
            engine = row.architecture
            controls = info.loc[info.architecture.eq(engine) &
                                ((info.objective.isin(("direct", "residual"))) |
                                 (info.objective.eq("latest") & info.method.eq(row.method) & (row.objective == "high")))]
            external = info.index[(info.architecture.eq("market")) | (
                info.index.isin((f"Raw {config}", "Archived Crazy 8"))) | (info.architecture.eq("archived") & (
                    info.index.str.lower().str.contains(engine.replace("_", " "), regex=False)))]
            for reference in (*controls.index, *external):
                slices = (None, *GROUPS) if reference in controls.index else (None, "hour", "minutes_left")
                left, right = by_model[reference], by_model[candidate]
                for group in slices:
                    result = paired_rows(left, right, days, counts, group)
                    results.extend(item | dict(configuration=config, reference=reference, candidate=candidate,
                                               group=group or "overall") for item in result)
    output = pd.DataFrame(results)
    if not output.empty:
        output["window"] = output.window.astype(str)
    return output


def hourly_tree_shap(prepared, output, frame, settings):
    """Aggregate native TreeSHAP by clock hour over the same held-out rows per configuration."""
    from joblib import load

    if not settings["attribution_issues"]:
        return
    for config in PRIMARY:
        flag = f"use_{config.lower()}"
        if flag not in frame:
            continue
        models = sorted((output / "models").glob(f"{config.lower()}_*_point.joblib"))
        ids = attribution_ids(frame, np.flatnonzero(frame[flag]), settings)
        if not len(ids) or not models:
            continue
        features = None
        for path in models:
            target = output / "explanations" / f"{path.stem}_hourly_shap.parquet"
            if target.exists():
                continue
            saved = load(path)
            columns = saved["columns"]
            if features is None:
                features = pd.read_parquet(prepared, columns=[*KEY, *columns],
                                           filters=[("split", "==", "test")])
                pd.testing.assert_frame_equal(features[KEY], frame[KEY])
            selected = features.iloc[ids][columns]
            clock = frame.iloc[ids].assign(stage=frame.hour.iloc[ids].to_numpy())
            result = pd.DataFrame(tree_attributions(clock, selected, saved["center"],
                                                    np.ones(len(ids), dtype=bool), path.stem, saved["engine"]))
            write(target.parent, target.stem, result.rename(columns={"stage": "hour"}))


def performance_summary(output, metrics, paired_skill):
    leaderboard = metrics.loc[metrics.group.eq("overall") & metrics.objective.isin(("latest", "high"))]
    if leaderboard.empty:
        return
    leaders = (leaderboard.sort_values("crps").drop_duplicates(["configuration", "objective"])
               .sort_values(["configuration", "objective"]))
    lines = ["# Remaining Upside results", "",
             "The table gives the lowest test CRPS for each target and NWP configuration among fitted models.",
             "CRPS is averaged across target dates. The score is in degrees Fahrenheit."]
    coverage = pd.read_parquet(output / "coverage.parquet")
    shared = coverage.loc[coverage.configuration.isin(leaders.configuration), "cohort"].eq("matched").all()
    if shared:
        best = leaders.loc[leaders.crps.idxmin()]
        lines += ["", f"The lowest matched CRPS was **{best.crps:.3f}°F** from **{best.configuration} "
                  f"{best.architecture.replace('_', ' ')}** with the **{best.objective}** anchor and "
                  f"**{best.method.replace('_', ' ')}** probability method."]
    lines += ["", "| NWP | Anchor | Architecture | Method | CRPS | MAE | RMSE | Test issues |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in leaders.itertuples(index=False):
        lines.append(f"| {row.configuration} | {row.objective} | {row.architecture.replace('_', ' ')} | "
                     f"{row.method.replace('_', ' ')} | {row.crps:.3f} | {row.mae:.3f} | "
                     f"{row.rmse:.3f} | {row.issues:,} |")
    if not paired_skill.empty:
        match = paired_skill.loc[paired_skill.group.eq("overall") & paired_skill.candidate.isin(leaders.model)]
        match = match.loc[match.reference.str.contains("_direct|_residual", regex=True)]
        if not match.empty:
            lines += ["", "Positive paired differences favor Remaining Upside. Intervals use calendar blocks.", "",
                      "| Candidate | Matched control | Issues | CRPS reduction | 95% interval |",
                      "| --- | --- | ---: | ---: | --- |"]
            for row in match.itertuples(index=False):
                lines.append(f"| {row.candidate} | {row.reference} | {row.forecasts:,} | {row.improvement:.3f} | "
                             f"{row.low:.3f} to {row.high:.3f} |")
    lines += ["", "The observed-high bound is enforced before settlement rounding. Some official CLINYC highs "
              "fall below that bound. The floor diagnostic in the comparison notebook shows their effect on scores."]
    atomic(output / "performance_summary.md", lambda stage: stage.write_text("\n".join(lines) + "\n", encoding="utf-8"))


def report(lake, output, settings):
    prepared = output / "prepared.parquet"
    paths = sorted((output / "predictions").glob("*.json"))
    if not prepared.is_file() or not paths:
        LOG.info("No trained forecasts are available for evaluation")
        return
    columns = [*KEY, *GROUPS[:-2], "split", "actual", "observed_extreme", "KNYC__temp_f", "disagreement_f", *HIGH_COLUMNS,
               *(f"use_{key.lower()}" for key in PRIMARY), *(f"raw_{source}" for source in PRIMARY["Trio"])]
    schema = pq.read_schema(prepared).names
    frame = pd.read_parquet(prepared, columns=[key for key in columns if key in schema],
                            filters=[("split", "==", "test")]).reset_index(drop=True)
    frame["disagreement"] = pd.cut(frame.disagreement_f, [-np.inf, 2, 4, 6, np.inf],
                                    labels=["<2 F", "2–4 F", "4–6 F", "6+ F"]).astype("string").fillna("unknown")
    frame["pit_fraction"] = np.random.default_rng(settings["seed"]).random(len(frame))
    frame["floor_group"] = np.where(frame.actual.lt(np.floor(floor_argument(frame, "max") + .5)),
                                    "official high below floor", "official high in support")
    grid = support(settings)
    buckets, market = market_inputs(lake, frame, grid)
    rows = []
    for path in paths:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        forecast = pd.read_parquet(path.with_suffix(".parquet"))
        ids, keep = take(frame, forecast)
        expected = np.flatnonzero(frame[f"use_{metadata['configuration'].lower()}"])
        if not np.array_equal(np.sort(ids), expected) or not keep.all():
            raise ValueError(f"Forecast row keys differ from the experiment calendar in {path}")
        definition = {key: metadata[key] for key in IDENTITY if key != "model"}
        rows.append(forecast_rows(frame, ids, np.stack(forecast.pmf), settings, path.stem, definition,
                                  buckets, forecast.p_exceed.to_numpy()))
    trained = pd.concat(rows, ignore_index=True)
    configs = trained.configuration.unique()
    references = list(baselines(lake, frame, settings))
    if market:
        references.append(("Kalshi market", np.concatenate([part[0] for part in market.values()]),
                           np.concatenate([part[1] for part in market.values()])))
    for config in configs:
        for label, ids, mass in references:
            good = frame[f"use_{config.lower()}"].to_numpy()[ids]
            if not good.any():
                continue
            architecture = "market" if label == "Kalshi market" else ("raw" if label.startswith("Raw") else "archived")
            rows.append(forecast_rows(frame, ids[good], mass[good], settings, label,
                                      dict(configuration=config, architecture=architecture,
                                           objective="reference", method="reference"), buckets))
    scores = pd.concat(rows, ignore_index=True)
    write(output, "scores", scores)
    metrics = summaries(scores)
    write(output, "metrics", metrics)
    exceed, quantiles = reliability(scores, settings["quantiles"])
    write(output, "exceedance_calibration", exceed)
    write(output, "quantile_calibration", quantiles)
    paired_skill = comparisons(scores, settings)
    write(output, "paired_skill", paired_skill)
    performance_summary(output, metrics, paired_skill)
    hourly_tree_shap(prepared, output, frame, settings)
