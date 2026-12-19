"""Run the KNYC daily extreme benchmark against the existing weather data lake."""

import argparse
import json
import logging
from pathlib import Path
import tomllib
from time import perf_counter

import numpy as np
import pandas as pd

from ..store import atomic
from . import data, nwp
from .evaluate import archive, evaluate
from .models import ensembles, raw_predictions, statistical, tree_models
from .regimes import regimes

LOG = logging.getLogger(__name__)


def write(directory, name, frame):
    atomic(directory / f"{name}.parquet", lambda path: frame.to_parquet(path, index=False, compression="zstd"))


def run(lake, directory, settings, *, suite, chronos_checkpoint=None, skip_chronos=False):
    from .neural import neural_models

    target = settings["target"]
    start_at = perf_counter()
    if suite == "primary":
        start, end = settings["primary_start"], settings["primary_end"]
    else:
        start, end = settings["start"], settings["end"]
    labels = data.cli_labels(lake, target)
    frame, geography = data.observations(lake, lake / "forecast/cache", settings, start, end, target)
    settings["station_ids"] = geography.station.tolist()
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = data.shared_features(frame, geography, edges)
    frame = data.add_labels(frame, labels)
    frame["split"] = data.split_days(frame, settings, start)
    train = frame.split.eq("train").to_numpy()
    validation = frame.split.eq("validation").to_numpy()
    test = frame.split.eq("test").to_numpy()
    predict = validation | test
    if not all(mask.any() for mask in (train, validation, test)):
        raise ValueError("Require nonempty train, validation, and test partitions after embargoes")
    products = nwp.select(frame, nwp.initialized_rows(lake), settings["station_ids"], settings, target)
    frame = nwp.features(frame, products, settings, target)
    frame, membership = regimes(frame, target)
    feature_seconds = perf_counter() - start_at
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = directory / "models"
    artifacts.mkdir(exist_ok=True)
    cutoff = frame.loc[validation, "issue_at"].min()
    label_history = labels.loc[labels.label_at.lt(cutoff)] if suite != "primary" else None
    models = raw_predictions(frame, products, settings, predict)
    models.extend(statistical(frame, train, validation, predict, settings, label_history))
    tag = "matched" if suite == "primary" else "extended"
    trees, importance = tree_models(frame, train, validation, predict, settings, artifacts, run=tag,
        designs=None if suite == "primary" else ["knyc", "network", "nwp", "nwp_knyc", "nwp_network", "residual", "full"])
    models.extend(trees)
    neural, attention, sensitivity, folds = neural_models(
        frame, products, geography, edges, train, validation, predict, settings, artifacts,
        pretrain=True if suite == "extended" else None)
    models.extend(neural)
    if not skip_chronos:
        from .trajectories import chronos_models

        models.extend(chronos_models(frame, products, train, validation, predict, settings, artifacts, chronos_checkpoint))
    pooled, weights = ensembles(frame, models, validation, predict, settings)
    models.extend(pooled)
    settlement = data.settlement_outcomes(lake, target)
    frame = frame.merge(settlement, on="day", how="left", validate="many_to_one")
    write(directory, "settlement_reconciliation", labels.merge(settlement, on="day", how="left"))
    for name, table in (("shap", importance), ("attention", attention), ("sensitivity", sensitivity),
                        ("mos_folds", folds), ("ensemble_validation_weights", weights), ("regimes", membership)):
        if "index" in table:
            table = table.merge(frame[["day", "issue_at", "stage", "split"]], left_on="index", right_index=True)
        write(directory, name, table)
    held = frame.loc[predict, ["day", "issue_at", "start_at", "end_at", "actual", "split", "minutes_left",
                               "checkpoint", "clock_et", "offset_et", "stage", "observed_extreme", "label_product", "label_at",
                               "available_regime", "regimes", "season", "network_coverage", "nwp__disagreement",
                               "settlement_f", "settlement_at", "settlement_series",
                               "KNYC__wind_from_deg", "KNYC__minute_temp_available"]].copy()
    write(directory, "schedule", held)
    verified = frame.drop_duplicates("day")[["day", "start_at", "verification"]].copy()
    write(directory, "verified_trajectories", verified)
    summary = pd.DataFrame([dict(model=m.name, family=m.family, distribution=m.kind, diagnostic=m.diagnostic,
                                 available_predictions=len(m.samples), **m.details) for m in models])
    write(directory, "training", summary)
    counts = frame.groupby("split").agg(rows=("day", "size"), dates=("day", "nunique"),
                                        labels=("actual", "count")).reset_index()
    counts["first_day"] = counts.split.map(frame.groupby("split").day.min())
    counts["last_day"] = counts.split.map(frame.groupby("split").day.max())
    write(directory, "splits", counts)
    record = dict(settings=settings, suite=suite, feature_seconds=feature_seconds,
                  elapsed_seconds=perf_counter() - start_at, models=len(models), target=target,
                  start=start, end=end, source="NWS CLINYC, latest archived report after observation window",
                  chronos_skipped=skip_chronos, version="0.2.0")
    atomic(directory / "run_metadata.json", lambda path: path.write_text(json.dumps(record, indent=2)))
    metrics = archive(frame, models, products, settings, directory)
    evaluate(metrics, settings, directory)
    record["elapsed_seconds"] = perf_counter() - start_at
    atomic(directory / "manifest.json", lambda path: path.write_text(json.dumps(record, indent=2)))
    LOG.info("Wrote %s model configurations to %s in %.1f seconds", len(models), directory, record["elapsed_seconds"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite", choices=["primary", "extended", "legacy-extended"], default="extended")
    parser.add_argument("--target", choices=["max", "min"])
    parser.add_argument("--issue-minutes", type=int, choices=[1, 5, 15, 60])
    parser.add_argument("--chronos-checkpoint", type=Path)
    parser.add_argument("--skip-chronos", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = args.config or Path("config/extended_forecast.toml" if args.suite == "extended" else "config/forecast.toml")
    settings = tomllib.loads(config.read_text())["experiment"]
    for key in ("target", "issue_minutes"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if args.suite == "extended":
        from .extended import run as run_extended

        output = args.output or args.lake / f"forecast/extended_probabilistic_{settings['target']}"
        checkpoint = args.chronos_checkpoint or args.lake / "forecast/chronos3_tiny"
        run_extended(args.lake, output, settings, checkpoint, resume=args.resume, skip_chronos=args.skip_chronos)
        return
    suite = "extended" if args.suite == "legacy-extended" else args.suite
    output = args.output or args.lake / f"forecast/{suite}_{settings['target']}"
    model_path = args.lake / "forecast/hf/hub/models--amazon--chronos-2/snapshots"
    discovered = sorted(p.parent for p in model_path.glob("*/model.safetensors"))
    checkpoint = args.chronos_checkpoint or (discovered[-1] if discovered else None)
    run(args.lake, output, settings, suite=suite, chronos_checkpoint=checkpoint, skip_chronos=args.skip_chronos)


if __name__ == "__main__":
    main()
