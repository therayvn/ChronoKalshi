"""Run the full-calendar, past-valid probabilistic benchmark."""

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
from time import perf_counter
import tomllib

from joblib import dump, load
from filelock import FileLock
import numpy as np
import pandas as pd

from ..temperature import floor_argument
from ..store import atomic
from . import blending, data, nwp, stitched
from .evaluate import archive
from .models import Prediction, limited, raw_predictions, residual_samples, statistical, tree_models
from .neural import neural_models
from .regimes import regimes
from .run import write

LOG = logging.getLogger(__name__)


def cached(directory, name, callback, resume):
    path = directory / f"{name}.joblib"
    with FileLock(path.with_suffix(".lock")):
        if resume and path.exists():
            return load(path)
        output = callback()
        atomic(path, lambda staging: dump(output, staging, compress=2))
        return output


def raw_benchmarks(lake, frame, predict, settings):
    stations = settings["station_ids"]
    raw = nwp.initialized_rows(lake, ("hrrr", "gfs", "ifs"), settings["validation_start"], settings["end"])
    products = nwp.select(frame, raw, stations, settings, settings["target"])
    predictions = [m for m in raw_predictions(frame, products, settings, predict)
                   if m.name in {"raw_hrrr", "raw_gfs", "raw_ifs", "raw_stitched"}]
    predictions = [replace(m, name="raw_initialized_blend") if m.name == "raw_stitched" else m for m in predictions]
    return predictions, products


def raw_final_outcomes(frame, models, calibration, settings):
    """Compare forecasts of the full daily outcome, using as-of observations for elapsed hours."""
    observed = floor_argument(frame, settings["target"])
    started = frame.issue_at.gt(frame.start_at).to_numpy()
    target = settings["target"]
    updated = []
    for model in models:
        if model.kind != "point":
            continue
        raw = {i: nwp.extreme(values, target)
               for i, (_, values) in model.trajectories.items()
               if model.eligible[i] and np.isfinite(values).all()}
        samples = {}
        for i, values in model.samples.items():
            if not started[i] or np.isfinite(observed[i]):
                samples[i] = limited(values, observed[i], target, 0.)
            elif i in raw:
                samples[i] = raw[i]
        updated.append(replace(model, samples=samples, details={
            **model.details, "method": "Initialized remaining-window forecast combined with the as-of running extreme"
        }))
        if raw:
            updated.append(replace(model, name=model.name + "_full_trajectory",
                samples=raw, trajectories={i: model.trajectories[i] for i in raw},
                details={"method": "Full climate-window extreme from an eligible initialized forecast"}))
    for model in list(updated):
        points = np.full(len(frame), np.nan)
        for i, draws in model.samples.items():
            points[i] = draws[0]
        if frame.loc[calibration & np.isfinite(points), "day"].nunique() >= 20:
            draws = residual_samples(frame, calibration, points, points, settings)
            updated.append(Prediction(model.name + "_calibrated", "raw_nwp", "validation_residual",
                                      draws, model.eligible, product=model.product))
    return updated


def run(lake, directory, settings, checkpoint, *, resume=False, skip_chronos=False, chronos_only=False):
    if settings["issue_minutes"] != 60:
        raise ValueError("The extended historical benchmark uses hourly cutoffs")
    started = perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    model_dir = directory / "models"
    model_dir.mkdir(exist_ok=True)
    settings = dict(settings, settlement_crps=True, statistical_raw_models=[])
    signature = dict(settings=settings, checkpoint=str(checkpoint), skip_chronos=skip_chronos,
                     version="extended-2" if settings["target"] == "max" else "extended-1")
    signature_path = directory / "configuration.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
        raise ValueError("Use a new output directory when changing a run configuration")
    if not chronos_only:
        atomic(signature_path, lambda p: p.write_text(json.dumps(signature, indent=2)))
    start, end, target = (settings[k] for k in ("start", "end", "target"))
    labels = data.cli_labels(lake, target)
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, start, end, target)
    settings["station_ids"] = geo.station.tolist()
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = data.add_labels(data.shared_features(frame, geo, edges), labels)
    frame["split"] = data.split_days(frame, settings, start)
    train, validation, test = (frame.split.eq(s).to_numpy() for s in ("train", "validation", "test"))
    boundaries = {key: frame.loc[frame.day.ge(settings[key]), "issue_at"].min()
                  for key in ("blend_start", "selection_start")}
    calibration = validation & frame.day.lt(settings["blend_start"]) & frame.label_at.lt(boundaries["blend_start"])
    learn = (validation & frame.day.ge(settings["blend_start"]) & frame.day.lt(settings["selection_start"])
             & frame.label_at.lt(boundaries["selection_start"]))
    select = validation & frame.day.ge(settings["selection_start"])
    held = validation | test
    test_days = frame.loc[test, "day"].drop_duplicates()
    if len(test_days) < settings["minimum_test_days"] or frame.loc[test, "actual"].isna().any():
        raise ValueError("The common test must contain at least one year with an official label for every date")
    if not all(np.any(x) for x in (train, calibration, learn, select)):
        raise ValueError("Training and all three chronological validation segments must be nonempty")
    frame["stage"] = blending.stage(frame)
    frame, nwp_features = stitched.load(lake, frame, settings["station_ids"], settings)
    frame["nwp__stitched_point"] = np.nan    # reserved for the legacy initialized-run runner
    frame, membership = regimes(frame, target)
    feature_time = perf_counter() - started
    LOG.info("Prepared %s issuance rows in %.1fs with %s NWP models", len(frame), feature_time,
             nwp_features.coverage.model.nunique())
    if chronos_only:
        from .chronos3 import run as run_chronos

        cached(directory, "chronos_stage", lambda: run_chronos(
            frame, nwp_features, held, calibration, [], settings, checkpoint,
            cache_directory=directory if resume else None), resume)
        return
    for name, table in (("nwp_coverage", nwp_features.coverage), ("nwp_variables", nwp_features.variables),
                        ("regimes", membership)):
        write(directory, name, table)
    summary = (frame.assign(validation_role=np.select([calibration, learn, select],
               ["calibration", "blend_fit", "selection"], default=""))
               .groupby(["split", "validation_role"], as_index=False)
               .agg(first_day=("day", "min"), last_day=("day", "max"), dates=("day", "nunique"),
                    rows=("day", "size"), labels=("actual", "count")))
    write(directory, "splits", summary)
    prior = labels.loc[labels.label_at.lt(frame.loc[validation, "issue_at"].min())]
    models = statistical(frame, train, calibration, held, settings, prior)
    observed = floor_argument(frame, settings["target"], settings["measurement_slack_f"])
    from .distributions import constrain

    for model in models:
        model.samples = {i: constrain(s[None], observed[[i]], target, settings["measurement_slack_f"])[0]
                         for i, s in model.samples.items()}
    raw, products = cached(directory, "initialized_stage", lambda: raw_benchmarks(lake, frame, held, settings), resume)
    raw = raw_final_outcomes(frame, raw, calibration, settings)
    for name in ("hrrr", "gfs", "ifs"):
        if not any(model.name == f"raw_{name}" for model in raw):
            raw.append(Prediction(f"raw_{name}", "raw_nwp", "point", {}, held, product=name,
                                  details={"reason": "no complete initialized trajectory in the evaluation archive"}))
    models.extend(raw)
    trees, _ = cached(directory, "trees_stage", lambda: tree_models(
        frame, train, calibration, held, settings, model_dir, run="extended",
        designs=["network", "full"], attribution=False), resume)
    models.extend(trees)
    mos, folds, mos_models = stitched.station_mos(frame, nwp_features, train, held, settings["station_ids"])
    dump(mos_models, model_dir / "stitched_station_mos.joblib", compress=2)
    write(directory, "mos_folds", folds)
    neural, _, _, _ = cached(directory, "neural_stage", lambda: neural_models(
        frame, products, geo, edges, train, calibration, held, settings, model_dir, pretrain=True,
        stitched=nwp_features.station_state, stitched_mos=mos), resume)
    models.extend(neural)
    encoder = model_dir / "asos_encoder.pt"
    asos_status = "pretrained"
    try:
        with FileLock(encoder.with_suffix(".lock")):
            if not encoder.exists():
                from .asos_pretrain import pretrain

                pretrain(lake, settings, encoder)
        warm, _, _, _ = cached(directory, "asos_stage", lambda: neural_models(
            frame, products, geo, edges, train, calibration, held, settings, model_dir,
            stitched=nwp_features.station_state, stitched_mos=mos, asos_checkpoint=encoder,
            only={"tcn_asos_pretrained"}), resume)
        models.extend(warm)
    except (OSError, RuntimeError, ValueError) as error:
        asos_status = f"blocked: {error}"
        LOG.exception("Continuing after the longer ASOS pretraining stage failed")
    chronos_status = "zero-shot"
    if skip_chronos or not checkpoint.exists():
        chronos_status = "disabled" if skip_chronos else "checkpoint unavailable"
        LOG.warning("Chronos 3 %s", chronos_status)
    else:
        from .chronos3 import boost_residual, run as run_chronos

        try:
            chronos = cached(directory, "chronos_stage", lambda: run_chronos(
                frame, nwp_features, held, calibration, [], settings, checkpoint,
                cache_directory=directory if resume else None), resume)
            models.extend(chronos)
            boost = next((m for m in models if m.name == "lightgbm_full_extended"), None)
            network = next((m for m in chronos if m.name == "chronos3_network"), None)
            if boost and network:
                models.extend(boost_residual(frame, boost, network, calibration, held, settings))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            chronos_status = f"blocked: {error}"
            LOG.exception("Continuing the common calendar after the Chronos failure")
    ensembles, weights, validation_scores, groups, candidates, selection = blending.fit(
        frame, models, calibration, learn, select, held, settings)
    models.extend(ensembles)
    for name, table in (("ensemble_weights", weights), ("ensemble_validation", validation_scores),
                        ("ensemble_fit_groups", groups), ("constituent_selection", candidates)):
        write(directory, name, table)
    schedule = frame.loc[held, ["day", "issue_at", "start_at", "end_at", "actual", "split", "minutes_left",
                     "stage", "checkpoint", "clock_et", "offset_et", "observed_extreme", "available_regime",
                     "regimes", "season", "label_at", "label_product"]]
    write(directory, "schedule", schedule)
    training = pd.DataFrame([dict(model=m.name, family=m.family, distribution=m.kind,
                                  available_predictions=len(m.samples), **m.details) for m in models])
    write(directory, "training", training)
    official = schedule.loc[schedule.split.eq("test"), ["day", "actual", "label_product"]].drop_duplicates("day")
    settlements = data.settlement_outcomes(lake, target)
    verified = official.merge(settlements[["day", "settlement_f", "settlement_at", "settlement_series"]],
                              on="day", how="left", validate="one_to_one")
    write(directory, "settlement_reconciliation", verified)
    scores = archive(frame, models, products, settings, directory)
    from .extended_metrics import evaluate

    report = evaluate(directory, scores, schedule, training, selection, settings)
    manifest = dict(settings=settings, source="NWS CLINYC latest archived post-window official temperature",
                    information="past-valid Open-Meteo with publication lag proxy", test_days=len(test_days),
                    test_issuances=int(test.sum()), chronos3=chronos_status, asos_pretraining=asos_status,
                    reconciled_days=int(verified.settlement_f.notna().sum()),
                    reconciliation_differences=int((verified.settlement_f.notna() & verified.actual.ne(verified.settlement_f)).sum()),
                    chronos2=dict(status="skipped", cpu_benchmark_steps=12, cpu_benchmark_seconds=21.03,
                        proposed_steps=4900, projection_seconds=round(4900 * 21.03 / 12 + 300),
                        basis="three passes over ~6,530 stride-four hourly windows, batch four, "
                              "168-hour context, with five minutes for preprocessing, validation and checkpointing"),
                    feature_seconds=feature_time, elapsed_seconds=perf_counter() - started,
                    **selection, **report)
    atomic(directory / "manifest.json", lambda path: path.write_text(json.dumps(manifest, indent=2)))
    LOG.info("Full-calendar evaluation completed in %.1fs", manifest["elapsed_seconds"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("config/extended_forecast.toml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target", choices=["max", "min"])
    parser.add_argument("--chronos-checkpoint", type=Path)
    parser.add_argument("--skip-chronos", action="store_true")
    parser.add_argument("--chronos-only", action="store_true", help="Cache the independent zero-shot stage")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = tomllib.loads(args.config.read_text())["experiment"]
    settings["target"] = args.target or settings["target"]
    run(args.lake, args.output or args.lake / f"forecast/extended_probabilistic_{settings['target']}", settings,
        args.chronos_checkpoint or args.lake / "forecast/chronos3_tiny", resume=args.resume,
        skip_chronos=args.skip_chronos, chronos_only=args.chronos_only)


if __name__ == "__main__":
    main()
