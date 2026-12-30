"""Common-sample verification for gradient boosting and frozen daily-high forecasts."""

import json
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

from ..temperature import HIGH_COLUMNS
from .artifacts import IFS_BENCHMARK, write
from .clock_blend import SmoothClockBlend, pool_pair
from .extended_metrics import KEY, block_indices, clock_slot, interval
from .model_registry import RETIRED
from .remaining_upside import settlement_bucket_probabilities
from .settlement_prices import archived_market, price_snapshots
from .settlement_scores import score, support

ARCHIVE = Path("archive/model_retirement")
CONTEXT = [*KEY, "actual", "hour", "observed_extreme", "running_high_observed_f", "peak_timing",
           "realized_weather", *HIGH_COLUMNS[:5]]
METRICS = ["crps", "absolute_error", "square_error", "mean_error", "bucket_brier", "bucket_log_loss",
           "market_brier", "market_log_loss", "brier_vs_market", "log_loss_vs_market",
           "p_exceed", "exceeded", "exceedance_brier", "predicted_upside", "realized_upside"]
IDENTITY = ["model", "configuration", "architecture", "objective", "method", "variant", "role", "calibrated"]


def archive_root(lake):
    location = lake / ARCHIVE
    return location if (location / "manifest.json").is_file() else lake


def market_context(lake, frame, grid):
    files = ("settlement_event_audit", "settlement_contract_audit", "hourly_contract_prices")
    if not all((lake / "forecast/kalshi_market_evaluation" / f"{name}.parquet").is_file() for name in files):
        return [], pd.DataFrame(index=frame.index)
    events, contracts, prices = archived_market(lake)
    if events.empty or contracts.empty:
        return [], pd.DataFrame(index=frame.index)
    audit, listings, groups, winners, prices, _ = price_snapshots(frame, events, contracts, prices, grid)
    aligned = audit.market_window & audit.actual.eq(frame.actual) & (winners >= 0)
    context = pd.DataFrame(index=frame.index)
    records = []
    for index, (_, low, high, _, tickers) in enumerate(listings):
        ids = np.flatnonzero(aligned & (groups == index))
        if not len(ids):
            continue
        valid = audit.complete.to_numpy()[ids]
        y = np.eye(len(low))[winners[ids]]
        market = prices[ids, :len(low)]
        context.loc[ids[valid], "market_brier"] = np.square(market[valid] - y[valid]).sum(axis=1)
        context.loc[ids[valid], "market_log_loss"] = -np.log((market[valid] * y[valid]).sum(axis=1).clip(1e-12))
        edges = high[:-1] + .5
        if len(edges):
            distance = np.abs(frame.actual.to_numpy()[ids, None] - edges).min(axis=1)
            context.loc[ids, "bucket_boundary"] = np.where(distance <= .5, "Adjacent", "Farther")
        records.append((ids, low, high, y, tickers))
    return records, context


def positions(frame, predictions):
    if predictions.duplicated(KEY).any():
        raise ValueError("Duplicate forecast issue keys")
    return frame.index.get_indexer(pd.MultiIndex.from_frame(predictions[KEY]))


def upside_regimes(values):
    return pd.cut(values, [-np.inf, -1e-8, 1e-8, 1, 3, np.inf],
                  labels=["Below inferred high", "Zero", "0 to 1 F", "1 to 3 F", "Above 3 F"])


def verify(frame, predictions, metadata, settings, contracts, market, *, table_mass=None):
    ids = positions(frame, predictions)
    keep = ids >= 0
    if not keep.any():
        return pd.DataFrame(), []
    ids = ids[keep]
    rows = frame.iloc[ids].reset_index(drop=True)
    if "actual" in predictions and not np.array_equal(rows.actual, predictions.actual[keep]):
        raise ValueError(f"Inconsistent settlement labels for {metadata['model']}")
    mass = np.stack(predictions.pmf[keep]) if table_mass is None else table_mass[keep]
    grid = support(settings)
    if mass.shape != (len(rows), len(grid)) or not np.isfinite(mass).all() or (mass < 0).any() or (
            not np.allclose(mass.sum(axis=1), 1., atol=2e-6)):
        raise ValueError(f"Invalid archived or generated PMF for {metadata['model']}")
    official = rows.actual.to_numpy()
    high = rows.observed_extreme.to_numpy()
    result = score(rows, mass, settings)
    result["p_exceed"] = (mass * (grid > high[:, None])).sum(axis=1)
    result["exceeded"] = official > high
    result["exceedance_brier"] = (result.p_exceed - result.exceeded) ** 2
    result["realized_upside"] = official - high
    result["predicted_upside"] = result["mean"] - high
    result["upside_regime"] = upside_regimes(result.realized_upside)
    widths = rows[HIGH_COLUMNS[4]]
    result["rounding_regime"] = np.select([widths.gt(0), widths.eq(0)],
                                          ["Two feasible integers", "One feasible integer"], default="Unknown")
    result["metar_precision"] = rows[HIGH_COLUMNS[3]].fillna("unknown")
    result["afternoon_regime"] = np.where(
        rows.hour.between(12, 18, inclusive="left") & rows.peak_timing.isin(("at peak", "after peak"))
        & rows.realized_weather.isin(("other", "afternoon cooling")), "Stabilization", "Other")
    result = result.join(market.iloc[ids].reset_index(drop=True))
    result["bucket_brier"] = np.nan
    result["bucket_log_loss"] = np.nan
    for key in ("market_brier", "market_log_loss", "bucket_boundary"):
        if key not in result:
            result[key] = np.nan
    reliability = []
    location = pd.Index(ids)
    for sample, low, high, observed, _ in contracts:
        slots = location.get_indexer(sample)
        shared = slots >= 0
        if not shared.any():
            continue
        at = slots[shared]
        p = settlement_bucket_probabilities(mass[at], grid, low, high)
        y = observed[shared]
        result.loc[at, "bucket_brier"] = np.square(p - y).sum(axis=1)
        result.loc[at, "bucket_log_loss"] = -np.log((p * y).sum(axis=1).clip(1e-12))
        kind = np.where(np.isneginf(low), "Lower tail", np.where(np.isposinf(high), "Upper tail", "Interior"))
        reliability.append(pd.DataFrame({
            "issue_id": np.repeat(ids[at], len(low)), "bucket": np.tile(kind, len(at)),
            "probability": p.ravel(), "observed": y.ravel(), "model": metadata["model"],
        }))
    result["brier_vs_market"] = result.market_brier - result.bucket_brier
    result["log_loss_vs_market"] = result.market_log_loss - result.bucket_log_loss
    return result[[*KEY, "hour", *METRICS, "upside_regime", "rounding_regime", "metar_precision",
                   "afternoon_regime", "bucket_boundary"]].assign(issue_id=ids, **{
                       key: metadata[key] for key in IDENTITY}), reliability


def frozen_predictions(lake, settings, *, include_retired=False):
    root = archive_root(lake) / "forecast"

    def pairs(directory, mapping, variant):
        for key, (label, config, engine, objective, role) in mapping.items():
            path = directory / f"{key}.parquet"
            if path.is_file() and (include_retired or role != "retired"):
                yield pd.read_parquet(path), dict(model=label, configuration=config, architecture=engine,
                    objective=objective, method="frozen", variant=variant, role=role, calibrated=True), None

    for name, suffix in (("remaining_upside", "legacy"), ("remaining_upside_precision", "precision")):
        pointer = root / name / "latest.json"
        if not pointer.is_file():
            continue
        folder = pointer.parent / json.loads(pointer.read_text(encoding="utf-8"))["run"] / "predictions"
        for path in sorted(folder.glob("*.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            engine, objective = meta["architecture"], meta["objective"]
            keep = engine in RETIRED or (
                engine in ("xgboost", "lightgbm") and meta["method"] == "point")
            if keep:
                role = "retired" if engine in RETIRED else "benchmark"
                yield from pairs(folder, {path.stem: (f"Frozen {suffix} {path.stem}", meta["configuration"],
                                                      engine, objective, role)}, suffix)
    ifs = root.parent / IFS_BENCHMARK
    yield from pairs(ifs / "predictions", {
        "stgnn_static": ("Frozen IFS Static GNN", "IFS", "static_gnn", "reference", "retired"),
        "full_gnn": ("Frozen IFS Full GNN", "IFS", "full_gnn", "reference", "retired"),
        "xgboost_full_ifs": ("Frozen IFS Direct XGBoost", "IFS", "xgboost", "direct", "benchmark"),
        "lightgbm_full_ifs": ("Frozen IFS Direct LightGBM", "IFS", "lightgbm", "direct", "benchmark"),
        "xgboost_residual_ifs_residual_calibrated":
            ("Frozen IFS Residual XGBoost", "IFS", "xgboost", "residual", "benchmark"),
        "lightgbm_residual_ifs_residual_calibrated":
            ("Frozen IFS Residual LightGBM", "IFS", "lightgbm", "residual", "benchmark"),
    }, "legacy")
    if not include_retired:
        return
    blend_files = [ifs / "predictions" / f"{name}.parquet"
                   for name in ("xgboost_residual_ifs_residual_calibrated", "stgnn_static")]
    if all(path.is_file() for path in blend_files) and (ifs / "schedule.parquet").is_file():
        schedule = pd.read_parquet(ifs / "schedule.parquet",
                                   columns=[*KEY, "actual", "checkpoint", "split"])
        rows = schedule.loc[schedule.split.eq("test") & schedule.actual.notna()].reset_index(drop=True)
        keys = pd.MultiIndex.from_frame(rows[KEY])
        parts = []
        for path in blend_files:
            part = pd.read_parquet(path)
            ids = keys.get_indexer(pd.MultiIndex.from_frame(part[KEY]))
            valid = ids >= 0
            mass = np.zeros((len(rows), len(support(settings))), dtype="float32")
            mass[ids[valid]] = np.stack(part.pmf[valid])
            parts.append(mass)
        blend = pool_pair(*parts, SmoothClockBlend().gnn_weight(clock_slot(rows)))
        have = blend.any(axis=1)
        yield rows.loc[have], dict(model="Frozen IFS Crazy 8", configuration="IFS", architecture="crazy_8",
                                 objective="reference", method="frozen", variant="legacy", role="retired",
                                 calibrated=True), blend[have]

    for name in ("crazy8_pmf", "crazy8_pmf_precision"):
        yield from pairs(root / name / "predictions", {
            "crazy8_pmf": (f"Frozen {name}", "IFS", "crazy_8", "direct", "retired"),
        }, "precision" if name.endswith("precision") else "legacy")
    case_file = root / "boosted_gnn_max/case_pmfs.parquet"
    if case_file.is_file():
        table = pd.read_parquet(case_file).drop_duplicates([*KEY, "model"])
        for name, rows in table.groupby("model"):
            if "boost" in name.lower():
                yield rows, dict(model=f"Frozen case {name}", configuration="IFS", architecture="boosted_gnn",
                                 objective="reference", method="frozen", variant="cases", role="retired",
                                 calibrated=True), None


def frozen_boosted_scores(lake, frame):
    """Reuse the historical, validation-selected Boosted GNN CRPS on exact issue keys."""
    root = archive_root(lake) / "forecast/boosted_gnn_max"
    path, decision = root / "scores.parquet", root / "decision.json"
    if not path.is_file() or not decision.is_file():
        return pd.DataFrame()
    model = json.loads(decision.read_text(encoding="utf-8"))["validation_selected"]
    metrics = ["crps", "absolute_error", "square_error", "mean_error"]
    rows = pd.read_parquet(path, columns=[*KEY, "actual", *metrics], filters=[("model", "==", model)])
    ids = positions(frame, rows)
    valid = ids >= 0
    if not np.array_equal(frame.actual.to_numpy()[ids[valid]], rows.actual.to_numpy()[valid]):
        raise ValueError(f"Inconsistent settlement labels for {model}")
    return rows.loc[valid, [*KEY, *metrics]].assign(
        issue_id=ids[valid], model=f"Frozen scores {model}", configuration="IFS", architecture="boosted_gnn",
        objective="reference", method="frozen", variant="score archive", role="retired", calibrated=True)


def shared_issues(scores):
    counts = scores.groupby("issue_id").model.nunique()
    return counts.index[counts.eq(scores.model.nunique())]


def summary(scores, groups):
    keys = [*IDENTITY, *groups]
    issues = scores.groupby(keys, observed=True, dropna=False)
    daily = scores.groupby([*keys, "day"], observed=True, dropna=False)[METRICS].mean()
    result = daily.groupby(level=keys, observed=True, dropna=False).mean()
    result["issues"] = issues.size()
    result["days"] = daily.groupby(level=keys, observed=True, dropna=False).size()
    result["bucket_issues"] = issues.bucket_brier.count()
    result["market_issues"] = issues.market_brier.count()
    result["rmse"] = np.sqrt(result.pop("square_error"))
    return result.rename(columns={"absolute_error": "mae", "mean_error": "bias"}).reset_index()


def reliability(table, keys, probability, outcome):
    if table.empty:
        return pd.DataFrame()
    bins = np.minimum((table[probability].clip(0, 1) * 10).astype(int), 9)
    return table.assign(probability_bin=bins).groupby([*keys, "probability_bin"], observed=True).agg(
        count=(outcome, "size"), forecast=(probability, "mean"), observed=(outcome, "mean")).reset_index()


def comparisons(scores, settings, *, retrospective=False):
    by_model = dict(iter(scores.groupby("model", sort=False)))
    models = scores[IDENTITY].drop_duplicates().set_index("model")
    days = pd.date_range(scores.day.min(), scores.day.max()).strftime("%Y-%m-%d")
    draws = block_indices(days, settings)
    result = []
    slices = ["hour", "upside_regime", "rounding_regime", "afternoon_regime", "bucket_boundary"]
    conditioned_direct = models.objective.eq("direct") & models.variant.eq("corrected") & models.calibrated
    retrained_points = (models.objective.isin(("direct", "residual")) & models.variant.eq("unconditioned")
                        & models.calibrated)
    candidates = models.role.eq("primary") | ((conditioned_direct | retrained_points) & (not retrospective))
    if retrospective:
        # Focus on the operational architectures with a fixed preference independent of test results.
        priorities = {"hurdle": 0, "quantile": 1, "point": 2, "distributional": 3, "zero_inflated": 4}
        active = models.loc[candidates].assign(priority=lambda rows: rows.method.map(priorities))
        active.loc[active.objective.eq("latest"), "priority"] = active.method.map(priorities | {
            "quantile": 0, "hurdle": 1})
        keep = active.sort_values("priority").drop_duplicates(["configuration", "architecture", "objective"])
        candidates = models.index.isin(keep.index)
    for model, candidate in models.loc[candidates].iterrows():
        for reference, control in models.iterrows():
            same_config = control.configuration == candidate.configuration
            same_design = control.objective == candidate.objective and control.method == candidate.method
            same_engine = control.architecture == candidate.architecture
            frozen = control.method == "frozen"
            if retrospective:
                if control.role != "retired" or not same_config or (
                        control.objective in ("latest", "high") and control.objective != candidate.objective):
                    continue
                study = "Retirement"
            elif candidate.objective in ("direct", "residual"):
                if not (same_config and same_engine and candidate.objective == control.objective
                        and control.calibrated):
                    continue
                if candidate.variant == "corrected" and control.variant == "unconditioned":
                    study = "Explicit conditioning"
                elif candidate.variant == "unconditioned" and frozen:
                    study = "Benchmark vintage"
                else:
                    continue
            elif reference == model or control.role == "retired":
                continue
            elif (candidate.configuration == "Trio" and not same_config and same_design
                  and same_engine and control.role == "primary"):
                study = "Multi-NWP"
            elif not same_config:
                continue
            elif frozen and control.objective in ("direct", "residual") and same_engine and candidate.method == "point":
                study = "Frozen benchmark"
            elif same_design and same_engine and not control.calibrated and control.variant == candidate.variant:
                study = "Calibration"
            elif not control.calibrated or frozen:
                continue
            elif same_design and same_engine and control.variant != candidate.variant:
                study = {"legacy": "Celsius METAR", "no_disagreement": "NWP disagreement"}.get(control.variant)
                if study is None:
                    continue
            elif same_design and not same_engine and control.role == "primary":
                study = "Engine"
            elif same_engine and control.variant == "unconditioned":
                study = "Unconditioned benchmark" if candidate.method == "point" else "Architecture vs point benchmark"
            elif same_engine and control.objective == "direct" and control.variant == "corrected" and candidate.method == "point":
                study = "Remaining upside target"
            elif same_engine and same_design and control.variant == candidate.variant:
                continue
            elif same_engine and control.objective == candidate.objective and control.role == "primary" and (
                    candidate.method == "hurdle" and control.method == "quantile"):
                study = "Hurdle"
            elif same_engine and control.objective == "latest" and candidate.objective == "high" and (
                    control.method == candidate.method) and control.role == "primary":
                study = "Running high anchor"
            else:
                continue
            metric = ["crps", "bucket_brier", "bucket_log_loss", "exceedance_brier"]
            joint = by_model[model][[*KEY, *slices, *metric]].merge(
                by_model[reference][[*KEY, *metric]], on=KEY, suffixes=("_candidate", "_reference"),
                validate="one_to_one")
            if joint.empty:
                continue
            if retrospective:
                joint["handoff"] = np.select([joint.hour.between(8, 16, inclusive="left"),
                                              joint.hour.between(16, 24, inclusive="left")],
                                             ["08–15 ET", "16–23 ET"], default="Other")
                joint["historical_ifs_edge"] = np.where(joint.hour.between(13, 24, inclusive="left"),
                                                        "13-23 ET", "Other")
            for key in metric:
                joint[key] = joint[f"{key}_reference"] - joint[f"{key}_candidate"]
            groups = [("overall", "All", joint)]
            if retrospective:
                groups += [(field, label, values) for field in [*slices, "handoff", "historical_ifs_edge"]
                           for label, values in joint.groupby(field, observed=True)]
            for field, label, values in groups:
                daily = values.groupby("day")[metric].mean()
                low, high = interval(daily.crps, days, draws)
                brier_low, brier_high = interval(daily.bucket_brier, days, draws)
                result.append(dict(study=study, candidate=model, reference=reference, group=field, window=str(label),
                    issues=len(values), days=len(daily), bucket_issues=values.bucket_brier.count(),
                    crps_improvement=daily.crps.mean(), crps_low=low, crps_high=high,
                    brier_improvement=daily.bucket_brier.mean(), brier_low=brier_low, brier_high=brier_high,
                    log_loss_improvement=daily.bucket_log_loss.mean(),
                    exceedance_brier_improvement=daily.exceedance_brier.mean()))
    return pd.DataFrame(result)


def historical_edge(scores):
    """Locate historical GNN advantages using frozen point forecasts only."""
    archived = scores.loc[scores.method.eq("frozen") & scores.variant.isin(("legacy", "precision"))]
    controls = archived.loc[archived.architecture.eq("xgboost")].groupby(
        ["configuration", "objective", "variant"], sort=False)
    results = []
    for model, rows in archived.loc[archived.architecture.eq("static_gnn")].groupby("model"):
        key = tuple(rows.iloc[0][["configuration", "objective", "variant"]])
        if model == "Frozen IFS Static GNN":
            group = archived.loc[archived.model.eq("Frozen IFS Residual XGBoost")]
        elif key in controls.groups:
            group = controls.get_group(key)
        else:
            continue
        for ref, values in group.groupby("model"):
            joint = rows[[*KEY, "hour", "crps", "bucket_brier"]].merge(
                values[[*KEY, "crps", "bucket_brier"]], on=KEY, suffixes=("_gnn", "_tree"), validate="one_to_one")
            joint["crps_improvement"] = joint.crps_tree - joint.crps_gnn
            joint["brier_improvement"] = joint.bucket_brier_tree - joint.bucket_brier_gnn
            daily = joint.groupby(["hour", "day"])[["crps_improvement", "brier_improvement"]].mean()
            hourly = daily.groupby(level="hour").mean()
            hourly["days"] = daily.groupby(level="hour").size()
            hourly["issues"] = joint.groupby("hour").size()
            results.append(hourly.reset_index().assign(static_gnn=model, reference=ref,
                                                       configuration=key[0], objective=key[1], vintage=key[2]))
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def timing_archive(lake):
    root = archive_root(lake) / "forecast"
    for name in ("full_gnn_max", "ifs_hres_single_run_max"):
        path = root / name / "training.parquet"
        if path.is_file():
            rows = pd.read_parquet(path)
            if {"model", "train_seconds", "single_ms"}.issubset(rows):
                yield rows.loc[rows.model.str.contains("gnn", case=False, na=False),
                               ["model", "train_seconds", "single_ms"]].rename(
                    columns={"train_seconds": "training_seconds", "single_ms": "single_issue_p50_ms"}
                ).assign(source=name, scope="Archived measurement")
    boosted = root / "boosted_gnn_max"
    costs = boosted / "training_costs.json"
    if costs.is_file():
        yield pd.DataFrame(json.loads(costs.read_text(encoding="utf-8"))).rename(
            columns={"tree": "model"})[["model", "training_seconds"]].assign(
                source="boosted_gnn_max", scope="Archived correction-tree fit")
    if (boosted / "latency.parquet").is_file():
        yield pd.read_parquet(boosted / "latency.parquet").rename(
            columns={"median_ms": "single_issue_p50_ms", "p95_ms": "single_issue_p95_ms"}
        ).assign(source="boosted_gnn_max", scope="Archived measurement")


def report(lake, output, settings=None, *, retrospective=False):
    settings = settings or json.loads((output / "configuration.json").read_text(encoding="utf-8"))["settings"]
    if settings.get("running_high_version") != "celsius-metar":
        raise ValueError("Select a canonical Celsius METAR running-high run")
    basis = ["ifs_basis", "hrrr_basis", "nbm_basis"]
    frame = pd.read_parquet(output / "prepared.parquet", columns=[*CONTEXT, *basis],
                            filters=[("split", "==", "test")])
    frame = frame.set_index(KEY, drop=False)
    contracts, market = market_context(lake, frame.reset_index(drop=True), support(settings))
    latest, timing = [], []
    for path in sorted((output / "predictions").glob("*.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        latest.append((path.with_suffix(".parquet"), metadata | {"model": path.stem}))
        if metadata["calibrated"]:
            timing.append(metadata | {"model": path.stem, "source": "active",
                                      "scope": "Prepared features, scoring and calibration"})
    if not latest:
        raise ValueError("No fitted forecasts available. Train models before generating the report.")
    scored, bins = [], []
    active = ((pd.read_parquet(file), metadata, None) for file, metadata in latest)
    frozen = frozen_predictions(lake, settings, include_retired=retrospective)
    for predictions, metadata, mass in chain(active, frozen):
        result, reliability_rows = verify(frame, predictions, metadata, settings, contracts, market, table_mass=mass)
        if not result.empty:
            scored.append(result)
            if metadata["role"] == "primary":
                bins.extend(reliability_rows)
    if retrospective:
        boosted = frozen_boosted_scores(lake, frame)
        if not boosted.empty:
            scored.append(boosted)
    scores = pd.concat(scored, ignore_index=True)
    write(output, "scores", scores)
    primary = scores.loc[scores.role.eq("primary")]
    common = shared_issues(primary)
    common_scores = primary.loc[primary.issue_id.isin(common)]
    audit = frame.iloc[common].groupby(basis, dropna=False).agg(issues=("actual", "size"),
                                                              days=("day", "nunique")).reset_index()
    write(output, "nwp_release_coverage", audit)
    write(output, "metrics", summary(common_scores, []))
    # As-of quote skill on the subset with no retrospective initialization in the shared NWP input set.
    no_hindcast = common[~frame.iloc[common][basis].eq("retrospective").any(axis=1).to_numpy()]
    market_scores = common_scores.loc[common_scores.issue_id.isin(no_hindcast) & common_scores.market_brier.notna()]
    write(output, "operational_market", summary(market_scores, []))
    write(output, "hourly", summary(common_scores, ["hour"]))
    write(output, "boundary", summary(common_scores.loc[common_scores.bucket_boundary.notna()], ["bucket_boundary"]))
    write(output, "upside", summary(common_scores, ["upside_regime"]))
    upside_bins = common_scores.assign(upside_bin=pd.cut(common_scores.predicted_upside, [-np.inf, 0, 1, 3, 6, 10, np.inf]))
    write(output, "upside_reliability", summary(upside_bins, ["upside_bin"]).astype({"upside_bin": "string"}))
    write(output, "exceedance_reliability", reliability(common_scores, ["model", "hour"], "p_exceed", "exceeded"))
    bucket_rows = pd.concat(bins, ignore_index=True) if bins else pd.DataFrame()
    if not bucket_rows.empty:
        bucket_rows = bucket_rows.loc[bucket_rows.issue_id.isin(common)]
    write(output, "bucket_reliability", reliability(bucket_rows, ["model", "bucket"], "probability", "observed"))
    write(output, "paired_benchmarks", comparisons(scores, settings))
    if retrospective:
        write(output, "retirement", comparisons(scores, settings, retrospective=True))
        write(output, "historical_edge", historical_edge(scores))
    archive_timing = list(timing_archive(lake)) if retrospective else []
    write(output, "timing", pd.concat([pd.DataFrame(timing), *archive_timing], ignore_index=True))
    return output
