"""Train the incumbent LightGBM and XGBoost hurdle boosters on settlement scores."""

import argparse
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from filelock import FileLock
from joblib import dump, load
from scipy.special import expit

from ..forecast import remaining_upside_trees as trees
from ..forecast.artifacts import json_write, signature, write
from ..forecast.extended_metrics import KEY
from ..forecast.remaining_upside import calibrate, fit_calibration, targets
from ..forecast.remaining_upside_run import partitions
from ..forecast.settlement_scores import support
from ..store import atomic
from .data import BACKBONES, history_before, load_snapshot
from .evaluation import ScorePanel, paired_intervals, pareto, summarize
from .experiment import align_pmf
from .hurdle_components import OUTPUT, aligned_components, prepare
from .hurdle_joint import HurdleComponents, fit_occurrence, mix_coefficients, occurrence_objective
from .joint_study import listed_panel

LOG = logging.getLogger(__name__)
TOLERANCES = (0., .005, .01, .02)
# Offset fits add trees to the incumbent occurrence margin. Replacement fits use a constant prior.
VARIANTS = {"continue_bce": (True, None), "continue_crps": (True, 0.), "continue_joint_20": (True, .2),
            "continue_joint_50": (True, .5), "continue_bucket": (True, 1.), "replace_bce": (False, None),
            "replace_crps": (False, 0.), "replace_joint_20": (False, .2)}


def windows(rows):
    """Earlier PIT fit for selection; the incumbent PIT window is reused for final calibration."""
    _, original_selection, original_calibration, test = partitions(rows)
    days = np.sort(rows.day.iloc[original_selection].unique())
    cutoff = days[len(days) // 2]
    validation = original_calibration
    first_valid = rows.iloc[validation].iloc[0]
    early_calibration = (rows.day.ge(cutoff) & history_before(rows, first_valid.issue_at, first_valid.day))
    calibration = np.flatnonzero(early_calibration)
    if rows.day.iloc[calibration].nunique() < 30:
        raise ValueError("Separate chronological validation calibration requires 30 climate dates")
    for before, later in ((calibration, validation), (original_calibration, test)):
        if rows.label_at.iloc[before].max() >= rows.issue_at.iloc[later].min():
            raise ValueError("Calibration labels are not available before evaluation")
    return {"validation_calibration": calibration, "validation": validation,
            "test_calibration": original_calibration, "test": test}


def training_positions(rows, available, calibration, listed):
    first = rows.iloc[calibration].iloc[0]
    eligible = history_before(rows, first.issue_at, first.day).to_numpy() & listed
    choose = np.flatnonzero(eligible[available])
    if rows.day.iloc[available[choose]].nunique() < 150:
        raise ValueError("Too few eligible expanding-fold dates before calibration")
    return choose


def grouped_weight(days):
    counts = days.map(days.value_counts()).to_numpy()
    inverse = 1. / counts
    return inverse / inverse.mean()


def native_mass(checkpoint, selection, calibration, rows, settings, *, use_saved_calibration):
    calibration_rows = rows.iloc[calibration]
    selection_rows = rows.iloc[selection]
    if use_saved_calibration:
        fitted = checkpoint["calibration"]
    else:
        fitted = fit_calibration(trees.predict(checkpoint, calibration_rows, settings),
                                 calibration_rows, settings["seed"])
    # Replay the production calculation in its original precision, including
    # float32 XGBoost weights before the empirical PIT transform.
    forecast = trees.predict(checkpoint, selection_rows, settings)
    return calibrate(forecast, selection_rows, fitted).mass(settings)


def fit_phase(root, engine, phase, rows, ids, constants, checkpoint, cached, settings, grid, panel, score):
    calibration, selected = ids[phase + "_calibration"], ids[phase]
    available, low, high, margins = cached
    fit = training_positions(rows, available, calibration, panel.listed)
    train = available[fit]
    training = rows.iloc[train]
    sample_weight = grouped_weight(training.day)
    event = (targets(training, "high") > 0).astype(float)
    coefficients = mix_coefficients(low[fit], high[fit], rows, grid, panel, train)
    before, after = constants
    directory = root / phase

    def publish(variant, mass):
        name = f"{engine}_{variant}"
        if (mass < -1e-10).any() or not np.isfinite(mass).all() or not np.allclose(mass.sum(axis=1), 1., atol=2e-6):
            raise ValueError(f"Invalid {name} settlement distribution")
        mass = mass.clip(0)
        mass /= mass.sum(axis=1, keepdims=True)
        write(directory / "predictions", name, rows.iloc[selected][KEY].assign(pmf=list(mass.astype("float32"))))
        return score.frame(mass, selected, name, phase).assign(engine=engine, variant=variant,
                                                               listed=panel.listed[selected])

    base = native_mass(checkpoint, selected, calibration, rows, settings, use_saved_calibration=phase == "test")
    if phase == "test":
        native = pd.read_parquet(root / "incumbents" / f"{engine}.parquet")
        np.testing.assert_allclose(base, np.stack(native.pmf), rtol=0, atol=2e-6,
                                   err_msg=f"{engine} native replay differs from the saved production forecast")
        base = np.stack(native.pmf)
    results = [publish("native", base)]

    for variant, (offset, weight) in VARIANTS.items():
        name = f"{engine}_{variant}"
        target = directory / "models" / f"{name}.joblib"
        if target.is_file():
            fitted = load(target)
            updater, mapping = fitted["occurrence"], fitted["calibration"]
        else:
            started = perf_counter()
            objective, scales, prior = occurrence_objective(margins[fit], event, sample_weight,
                                                            coefficients, weight, offset=offset)
            updater = fit_occurrence(engine, training, checkpoint["columns"], objective, offset=offset,
                                     scales=scales, prior=prior, settings=settings)
            mapped = before.forecast(updater.predict(rows.iloc[calibration], before.margin))
            mapping = fit_calibration(mapped, rows.iloc[calibration], settings["seed"])
            payload = {"occurrence": updater, "calibration": mapping, "quantile_checkpoint": checkpoint,
                       "bucket_weight": weight, "fit_through": training.day.max(),
                       "last_fit_label": training.label_at.max()}
            atomic(target, lambda stage: dump(payload, stage, compress=2))
            LOG.info("Fitted %s %s on %d listed issues in %.1fs", phase, name, len(train), perf_counter() - started)
        changed = after.forecast(updater.predict(rows.iloc[selected], after.margin))
        mass = calibrate(changed, rows.iloc[selected], mapping).mass(settings)
        results.append(publish(variant, mass))
    return pd.concat(results, ignore_index=True), train


def select(validation):
    decisions = []
    for engine, table in validation.groupby("engine"):
        native = table.loc[table.variant.eq("native")].iloc[0]
        joint = table.loc[table.variant.str.contains("_joint_")]
        for tolerance in TOLERANCES:
            feasible = joint.loc[joint.crps.le(native.crps * (1 + tolerance)) &
                                 joint.bucket_brier.lt(native.bucket_brier)]
            best = feasible.sort_values(["bucket_brier", "crps", "model"]).iloc[0] if len(feasible) else native
            decisions.append(dict(engine=engine, tolerance=tolerance, reference=native.model, selected=best.model,
                                  validation_crps_delta=best.crps - native.crps,
                                  validation_bucket_brier_delta=best.bucket_brier - native.bucket_brier))
    return pd.DataFrame(decisions)


def summarize_hurdle(scores, keys=("model", "split")):
    summary = summarize(scores, by=keys)
    return summary.merge(scores[["model", "engine", "variant"]].drop_duplicates(), on="model", validate="many_to_one")


def opportunity(components, rows, grid, panel, ids, settings):
    """Outcome-aware bound for diagnosis of the occurrence branch's available leverage."""
    low, high = components.mass(settings)
    temp, bucket = mix_coefficients(low, high, rows, grid, panel, ids)
    p = expit(components.margin)
    oracle = bucket.optimal_probability(p)
    keep = panel.listed[ids]
    weight = grouped_weight(rows.day.iloc[ids][keep])
    return dict(issues=int(keep.sum()), share_same_bucket_vector=float(np.average(
                    bucket.a[keep] < 1e-10, weights=weight)),
                raw_brier=float(np.average(bucket.value(p)[keep], weights=weight)),
                perfect_issue_weight_brier=float(np.average(bucket.value(oracle)[keep], weights=weight)),
                raw_crps=float(np.average(temp.value(p)[keep], weights=weight)),
                perfect_issue_weight_crps=float(np.average(temp.value(oracle)[keep], weights=weight)))


def report(root, validation, test, decisions, settings):
    import plotly.express as px

    all_scores = pd.concat([validation, test], ignore_index=True)
    write(root, "scores", all_scores)
    listed = all_scores.loc[all_scores.listed]
    results = summarize_hurdle(listed).assign(cohort="listed")
    summary = pd.concat([results, summarize_hurdle(all_scores).assign(cohort="all issues")], ignore_index=True)
    summary["pareto"] = False
    for _, part in summary.groupby(["cohort", "engine", "split"]):
        summary.loc[part.index, "pareto"] = pareto(part)
    write(root, "metrics", summary)
    comparisons = [(f"{e}_native", f"{e}_{method}") for e in BACKBONES for method in VARIANTS]
    comparisons += [(f"{e}_{method}_crps", f"{e}_{method}_joint_20")
                    for e in BACKBONES for method in ("continue", "replace")]
    comparisons += [(f"{e}_continue_crps", f"{e}_continue_joint_50") for e in BACKBONES]
    pair = paired_intervals(test.loc[test.listed], comparisons, settings)
    write(root, "paired_test", pair)
    trial = results.loc[results.split.eq("test")].set_index("model")
    for metric in ("crps", "bucket_brier"):
        decisions["test_" + metric] = decisions.selected.map(trial[metric])
        decisions["test_" + metric + "_delta"] = decisions["test_" + metric] - decisions.reference.map(trial[metric])
    write(root, "selection_with_test", decisions)
    primary = decisions.loc[decisions.tolerance.eq(.01)]
    winners = []
    for row in primary.itertuples():
        interval = pair.loc[pair.reference.eq(row.reference) & pair.model.eq(row.selected) & pair.metric.eq("bucket_brier")]
        if (row.selected != row.reference and interval.upper_95.iat[0] < 0
                and row.test_crps_delta <= .01 * trial.loc[row.reference, "crps"]):
            winners.append(row.selected)
    json_write(root / "conclusion.json", {"advanced": winners, "primary_tolerance": .01,
                                          "selected": dict(zip(primary.engine, primary.selected, strict=True))})
    shown = summary.loc[summary.cohort.eq("listed")]
    figure = px.scatter(shown, x="crps", y="bucket_brier", color="variant", symbol="pareto",
                        facet_row="split", facet_col="engine", hover_data=["issues", "dates"],
                        labels={"crps": "CRPS (°F)", "bucket_brier": "Bucket Brier"})
    figure.update_xaxes(matches=None)
    figure.update_yaxes(matches=None)
    atomic(root / "objective_frontier.html", lambda path: figure.write_html(path))


def run(lake, output):
    started = perf_counter()
    snapshot = load_snapshot(lake, training=True)
    source, rows, settings, audit = snapshot
    grid = support(settings)
    cache = prepare(lake, output, snapshot)
    paths = {e: source / "models" / f"hrrr_{e}_high_hurdle.joblib" for e in BACKBONES}
    forecasts = {e: source / "predictions" / f"hrrr_{e}_high_hurdle.parquet" for e in BACKBONES}
    market = lake / "forecast/kalshi_market_evaluation"
    fingerprint = signature([Path(__file__), Path(__file__).with_name("hurdle_joint.py"), audit,
                             *sorted(market.glob("settlement_*audit.parquet")), *paths.values(),
                             *forecasts.values(), *[cache / f"{e}.parquet" for e in BACKBONES]])
    root = output / "runs" / fingerprint
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "workflow.lock"):
        if not (root / "completed.json").is_file():
            panel = listed_panel(lake, rows, grid)
            indices = windows(rows)
            scoring = ScorePanel(rows, grid, panel, settings["seed"])
            checkpoints = {e: load(path) for e, path in paths.items()}
            components = {e: aligned_components(cache, e, rows) for e in BACKBONES}
            bounds, results, periods = [], {}, []
            for engine in BACKBONES:
                available, pmf = align_pmf(rows, pd.read_parquet(forecasts[engine]), len(grid))
                test = indices["test"]
                if not np.array_equal(np.sort(available), test):
                    raise ValueError(f"Incomplete incumbent test cache: {engine}")
                write(root / "incumbents", engine, rows.iloc[test][KEY].assign(pmf=list(pmf[test])))
            for phase in ("validation", "test"):
                phase_scores = []
                cal, heldout = indices[phase + "_calibration"], indices[phase]
                for engine, base in checkpoints.items():
                    conditionals = tuple(HurdleComponents.predict(base, rows.iloc[ids], settings) for ids in (cal, heldout))
                    scored, train = fit_phase(root, engine, phase, rows, indices, conditionals, base, components[engine],
                                              settings, grid, panel, scoring)
                    phase_scores.append(scored)
                    for stage, sample in (("occurrence fit", train), ("PIT calibration", cal), ("evaluation", heldout)):
                        dates = rows.day.iloc[sample]
                        periods.append(dict(engine=engine, phase=phase, stage=stage, issues=len(sample),
                                            listed=int(panel.listed[sample].sum()), dates=dates.nunique(),
                                            first=dates.min(), last=dates.max()))
                    if phase == "test":
                        bounds.append(dict(engine=engine, **opportunity(conditionals[-1], rows, grid, panel, heldout, settings)))
                results[phase] = pd.concat(phase_scores, ignore_index=True)
                if phase == "validation":
                    decisions = select(summarize_hurdle(results[phase].loc[lambda frame: frame.listed]))
                    write(root, "selection", decisions)
                    LOG.info("Frozen 1%% CRPS decisions: %s", decisions.loc[decisions.tolerance.eq(.01), "selected"].tolist())
            write(root, "coverage", pd.DataFrame(periods))
            write(root, "occurrence_bound", pd.DataFrame(bounds))
            report(root, results["validation"], results["test"], decisions, settings)
            json_write(root / "audit.json", {"snapshot": str(source), "snapshot_audit": str(audit),
                           "oof_components": str(cache), "prices_loaded": False, "variants": VARIANTS,
                           "incumbent_pmf_tolerance": 2e-6, "grid": grid.tolist()})
            json_write(root / "completed.json", {"seconds": perf_counter() - started})
        json_write(output / "latest.json", {"run": root.relative_to(output).as_posix()})
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run(args.lake, args.output or args.lake / OUTPUT).resolve())


if __name__ == "__main__":
    main()
