"""Chronological experiment training a weather backbone directly on CRPS and bucket Brier."""

import argparse
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from filelock import FileLock
from joblib import dump, load

from ..forecast.artifacts import json_write, signature, write
from ..forecast.extended_metrics import KEY
from ..forecast.settlement_prices import archived_contracts, price_snapshots
from ..forecast.settlement_scores import support
from ..store import atomic
from .data import BACKBONES, history_before, load_snapshot
from .evaluation import ContractPanel, ScorePanel, paired_intervals, pareto, summarize
from .experiment import align_pmf
from .joint_backbone import WEATHER_FIELDS, train_weather

LOG = logging.getLogger(__name__)
OUTPUT = Path("forecast/ordinal_joint_backbone")
WEIGHTS = {"direct_crps": 0., "joint_20": .2, "joint_40": .4, "joint_60": .6, "joint_80": .8,
           "direct_bucket_brier": 1.}
TOLERANCES = (0., .005, .01, .02)
PRIMARY_TOLERANCE = .01


def listed_panel(lake, rows, grid):
    events, contracts = archived_contracts(lake)
    prices = pd.DataFrame(columns=[*KEY, "event_ticker", "ticker"])
    audit, listings, group, winner, probabilities, _ = price_snapshots(rows, events, contracts, prices, grid)
    listed = (audit.market_window & audit.actual.eq(rows.actual) & (winner >= 0)).to_numpy()
    empty_quotes = pd.DataFrame(columns=[*KEY, "ticker", "yes_bid_close", "yes_ask_close"]).set_index([*KEY, "ticker"])
    return ContractPanel(grid, (listed, listings, group, winner, probabilities, audit, empty_quotes))


def split_dates(rows, listed, test_start, validation_days):
    """Purge dates with unpublished labels at each boundary before applying the listing mask."""
    test = rows.day.ge(test_start)
    prior_days = np.sort(rows.loc[~test & listed, "day"].unique())
    if not test.any() or validation_days < 30 or len(prior_days) < validation_days + 180:
        raise ValueError("The experiment requires 180 prior and 30 validation climate dates plus a test period")
    first_valid_day = prior_days[-validation_days]
    first_valid_issue = rows.loc[rows.day.eq(first_valid_day), "issue_at"].min()
    first_test_issue = rows.loc[test, "issue_at"].min()
    train = history_before(rows, first_valid_issue, first_valid_day) & listed
    refit = history_before(rows, first_test_issue, test_start) & listed
    valid = refit & rows.day.ge(first_valid_day)
    if rows.day[train].nunique() < 180 or rows.day[valid].nunique() < 30:
        raise ValueError("Date purging left too few labeled dates")
    return {name: np.flatnonzero(mask) for name, mask in
            [("fit", train), ("validation", valid), ("refit", refit), ("test", test)]}


def choose_objectives(validation):
    control = validation.set_index("model").loc["direct_crps"]
    joint = validation.loc[validation.model.str.startswith("joint_")]
    decisions = []
    for tolerance in TOLERANCES:
        feasible = joint.loc[joint.crps.le(control.crps * (1 + tolerance)) & joint.bucket_brier.lt(control.bucket_brier)]
        best = feasible.sort_values(["bucket_brier", "crps", "model"]).iloc[0] if len(feasible) else control
        decisions.append(dict(tolerance=tolerance, selected="direct_crps" if feasible.empty else best.model,
                              validation_crps=best.crps, validation_bucket_brier=best.bucket_brier))
    return pd.DataFrame(decisions)


def fit_cached(path, rows, ids, grid, panel, weight, seeds, epochs):
    if path.is_file():
        return load(path)
    started = perf_counter()
    model = train_weather(rows.iloc[ids], grid, panel.cuts[ids], panel.truth[ids],
                          bucket_weight=weight, seeds=seeds, epochs=epochs)
    atomic(path, lambda stage: dump(model, stage, compress=2))
    LOG.info("Fitted %s in %.1f seconds", path.stem, perf_counter() - started)
    return model


def predict_saved(directory, rows, ids, model, factory):
    path = directory / f"{model}.parquet"
    if path.is_file():
        previous = pd.read_parquet(path)
        pd.testing.assert_frame_equal(previous[KEY], rows.iloc[ids][KEY].reset_index(drop=True))
        return np.stack(previous.pmf)
    mass = factory()
    write(directory, model, rows.iloc[ids][KEY].assign(pmf=list(mass.astype("float32"))))
    return mass


def train_phase(root, phase, rows, indices, grid, panel, scoring, seeds, epochs):
    fit, evaluate = ("fit", "validation") if phase == "validation" else ("refit", "test")
    ids = indices[evaluate]
    scores = []
    for name, weight in WEIGHTS.items():
        stage = root / phase
        model = fit_cached(stage / "models" / f"{name}.joblib", rows, indices[fit], grid, panel, weight, seeds, epochs)
        mass = predict_saved(stage / "predictions", rows, ids, name, lambda: model.predict(rows.iloc[ids]))
        scores.append(scoring.frame(mass, ids, name, evaluate).assign(listed=panel.listed[ids]))
    return pd.concat(scores, ignore_index=True)


def incumbent_scores(source, rows, test, grid, panel, scoring):
    scores = []
    for engine in BACKBONES:
        path = source / "predictions" / f"hrrr_{engine}_high_hurdle.parquet"
        saved = pd.read_parquet(path)
        match, mass = align_pmf(rows, saved, len(grid))
        if not np.array_equal(np.sort(match), test):
            raise ValueError(f"Incumbent {engine} does not cover the full chronological holdout")
        scores.append(scoring.frame(mass[test], test, f"hrrr_{engine}", "test").assign(listed=panel.listed[test]))
    return pd.concat(scores, ignore_index=True)


def report(root, scores, selection, settings):
    import plotly.express as px

    write(root, "scores", scores)
    listed = scores.loc[scores.listed]
    common = summarize(listed).assign(cohort="listed")
    complete = pd.concat([common, summarize(scores).assign(cohort="all issues")], ignore_index=True)
    complete["bucket_weight"] = complete.model.map(WEIGHTS)
    complete["pareto"] = False
    for _, part in complete.groupby(["cohort", "split"]):
        complete.loc[part.index, "pareto"] = pareto(part)
    write(root, "metrics", complete)
    test = common.loc[common.split.eq("test")].set_index("model")
    primary = selection.loc[selection.tolerance.eq(PRIMARY_TOLERANCE), "selected"].iat[0]
    comparisons = [("direct_crps", model) for model in WEIGHTS if model != "direct_crps"]
    comparisons.extend((name, primary) for name in ("hrrr_lightgbm", "hrrr_xgboost"))
    pairs = paired_intervals(listed.loc[listed.split.eq("test")], comparisons, settings)
    write(root, "paired_test", pairs)
    for metric in ("crps", "bucket_brier"):
        selection["test_" + metric] = selection.selected.map(test[metric])
        selection["test_" + metric + "_delta"] = selection["test_" + metric] - test.loc["direct_crps", metric]
    write(root, "selection_with_test", selection)
    gap = pairs.loc[pairs.model.eq(primary) & pairs.metric.eq("bucket_brier")]
    incumbents = test.loc[["hrrr_lightgbm", "hrrr_xgboost"]]
    # The incumbent screen requires both comparisons, avoiding a choice of reference from the test leaderboard.
    beats = primary != "direct_crps" and float(gap.upper_95.max()) < 0
    preserves = test.loc[primary, "crps"] <= min(test.loc["direct_crps", "crps"], incumbents.crps.min()) * 1.01
    json_write(root / "conclusion.json", {"primary_model": primary, "bucket_gain_confirmed": bool(beats),
                                          "crps_within_one_percent": bool(preserves),
                                          "cleared_test_screen": bool(beats and preserves)})
    points = complete.loc[complete.cohort.eq("listed")].copy()
    points["configuration"] = points.bucket_weight.map(lambda w: f"{w:.0%} bucket weight" if pd.notna(w) else "incumbent")
    plot = px.scatter(points, x="crps", y="bucket_brier", color="configuration", symbol="pareto",
                      facet_col="split", hover_name="model", labels={"crps": "Integer CRPS (°F)",
                                                                     "bucket_brier": "Bucket Brier"})
    plot.update_xaxes(matches=None)
    plot.update_yaxes(matches=None)
    atomic(root / "objective_frontier.html", lambda path: plot.write_html(path))


def coverage(rows, indices, panel):
    data = []
    for phase, ids in indices.items():
        sample = rows.iloc[ids]
        data.append(dict(phase=phase, first_day=sample.day.min(), last_day=sample.day.max(),
                         issues=len(ids), days=sample.day.nunique(), listed_issues=int(panel.listed[ids].sum()),
                         last_label_available=sample.label_at.max()))
    return pd.DataFrame(data)


def run(lake, output, validation_days=102, epochs=28, seeds=(19, 37, 73)):
    import torch

    if epochs < 1 or not seeds:
        raise ValueError("At least one training epoch and seed are required")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    started = perf_counter()
    source, rows, settings, audit = load_snapshot(lake, training=True)
    grid = support(settings)
    inputs = [Path(__file__), Path(__file__).with_name("joint_backbone.py"), Path(__file__).with_name("data.py"),
              Path(__file__).with_name("evaluation.py"), source / "prepared.parquet", source / "configuration.json",
              audit, *sorted((lake / "forecast/kalshi_market_evaluation").glob("settlement_*audit.parquet")),
              *[source / "predictions" / f"hrrr_{key}_high_hurdle.parquet" for key in BACKBONES]]
    tag = f"{signature(inputs)}-v{validation_days}-e{epochs}-s{'_'.join(map(str, seeds))}"
    root = output / "runs" / tag
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "workflow.lock"):
        if not (root / "completed.json").is_file():
            panel = listed_panel(lake, rows, grid)
            indices = split_dates(rows, panel.listed, settings["test_start"], validation_days)
            scoring = ScorePanel(rows, grid, panel, settings["seed"])
            write(root, "coverage", coverage(rows, indices, panel))
            json_write(root / "audit.json", {"snapshot": str(source), "point_in_time_audit": str(audit),
                       "weather_columns": list(WEATHER_FIELDS), "derived_weather_columns":
                           ["hour_sin", "hour_cos", "regional_sd", "regional_delta", "anchor_upside"],
                       "market_input": "Verified published contract boundaries used in the training loss only.",
                       "prices_loaded": False, "bucket_weights": WEIGHTS, "epochs": epochs, "seeds": list(seeds),
                       "grid": grid.tolist(), "primary_crps_tolerance": PRIMARY_TOLERANCE,
                       "objective": "(1-w)*CRPS/train_anchor_CRPS + w*BucketBrier/train_anchor_BucketBrier"})
            validation = train_phase(root, "validation", rows, indices, grid, panel, scoring, seeds, epochs)
            selection = choose_objectives(summarize(validation))
            write(root, "selection", selection)
            LOG.info("Frozen validation decision: %s", selection.selected.tolist())
            tested = train_phase(root, "test", rows, indices, grid, panel, scoring, seeds, epochs)
            baseline = incumbent_scores(source, rows, indices["test"], grid, panel, scoring)
            report(root, pd.concat([validation, tested, baseline], ignore_index=True), selection, settings)
            json_write(root / "completed.json", {"seconds": perf_counter() - started})
        json_write(output / "latest.json", {"run": root.relative_to(output).as_posix()})
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-days", type=int, default=102)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run(args.lake, args.output or args.lake / OUTPUT, args.validation_days,
              args.epochs, tuple(args.seeds or (19, 37, 73))).resolve())


if __name__ == "__main__":
    main()
