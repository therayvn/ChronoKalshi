"""Audit, train, and evaluate the Central Park IFS HRES single-run benchmark."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter
import tomllib

from filelock import FileLock
from joblib import dump, load
import numpy as np
import pandas as pd
import torch

from ..ifs_archive import ARCHIVE_START, MODEL, TEMP
from ..store import atomic
from ..temperature import HIGH_COLUMNS
from . import data, full_gnn
from .distributions import settlement_bins
from .full_gnn_nwp import FIELDS, Schema
from .gnn_explainability import signature
from .ifs_features import IFSRuns, audit, issue_features, read_archive
from .run import write

LOG = logging.getLogger(__name__)
KEY = ["day", "issue_at"]
FULL_VARIANTS = [name for name in full_gnn.VARIANTS if name != "full_gnn_observation_only"]
CHRONOS3_MODELS = ("chronos3_knyc", "chronos3_network", "chronos3_nwp", "chronos3_spatial_residual")
CHRONOS3_BLEND = "chronos3_lightgbm_residual"


def settings_from(path):
    standard = tomllib.loads((Path(__file__).resolve().parents[2] / "config/extended_forecast.toml").read_text())
    config = tomllib.loads(path.read_text())
    settings = standard["experiment"] | config["experiment"]
    for name in ("nwp_models", "stitch_order", "stitched_lag_hours", "raw_publication_lag_hours", "selection_start"):
        settings.pop(name, None)
    settings.update(ifs=config["ifs"], settlement_crps=True)
    return settings, config["full_gnn"]


def station_registry(lake):
    return pd.read_parquet(lake / "metadata/stations.parquet").sort_values(
        "station", key=lambda values: values.where(values.ne("KNYC"), ""))


def archive_audit(lake, output, settings):
    rows = read_archive(lake, ARCHIVE_START, pd.Timestamp(settings["end"], tz="UTC") + pd.Timedelta(days=31))
    fields = tuple(field for field in FIELDS if field in set(rows.variable))
    if TEMP not in fields or set(rows.variable).difference(fields):
        raise ValueError("Missing temperature or unsupported variable in IFS archive")
    if (rows.unit != rows.variable.map(FIELDS)).any():
        raise ValueError("Unexpected unit in the normalized IFS HRES archive")
    schema = Schema(tuple(station_registry(lake).station), (MODEL,), fields)
    for name, table in zip(("run_inventory", "lead_inventory", "missing_runs"),
                           audit(rows, schema.stations, schema.fields), strict=True):
        write(output, name, table)
    return schema


def observation_delay(frame, stations, settings):
    """Replay the causal station state from an earlier scheduled cutoff."""
    delay = settings["observation_delay_minutes"]
    if delay <= 0 or delay % settings["issue_minutes"]:
        raise ValueError("Observation delay must be a positive multiple of issuance cadence")
    requests = frame.issue_at - pd.Timedelta(minutes=delay)
    unique = frame.drop_duplicates("issue_at")
    station_fields = [name for name in frame if name.partition("__")[0] in stations]
    upstream = [*station_fields, "history"]
    aligned = unique.set_index("issue_at")[upstream].reindex(requests).set_axis(frame.index)
    empty_history = np.full(settings["context_steps"] * len(stations) * len(data.NODE), np.nan, dtype="float32")
    aligned["history"] = [value if isinstance(value, np.ndarray) else empty_history for value in aligned.history]
    high_columns = ["observed_extreme", *(name for name in HIGH_COLUMNS if name in frame)]
    same_day = frame.set_index(KEY)[high_columns].reindex(pd.MultiIndex.from_arrays([frame.day, requests]))
    aligned[high_columns] = same_day.set_axis(frame.index)
    aligned["observation_cutoff_utc"] = requests
    return pd.concat([frame.drop(columns=[*upstream, *high_columns]), aligned], axis=1)


def prepare(lake, settings, schema):
    labels = data.cli_labels(lake, "max")
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, settings["start"], settings["end"], "max")
    if tuple(geo.station) != schema.stations:
        raise ValueError("Station registry and forecast station order differ")
    frame = observation_delay(frame, schema.stations, settings)
    frame = data.add_labels(data.shared_features(frame, geo, edges), labels)
    frame["split"] = data.split_days(frame, settings, settings["start"])
    frame.loc[frame.actual.isna(), "split"] = "excluded"
    train, validation, test = (frame.split.eq(split).to_numpy() for split in ("train", "validation", "test"))
    blend_issue = frame.loc[frame.day.ge(settings["blend_start"]), "issue_at"].min()
    calibration = validation & frame.day.lt(settings["blend_start"]) & frame.label_at.lt(blend_issue)
    blend = validation & frame.day.ge(settings["blend_start"])
    if not calibration.any() or not blend.any() or frame.loc[train, "day"].nunique() < settings["minimum_training_days"]:
        raise ValueError("Insufficient chronological training and validation days")
    if frame.loc[test, "day"].nunique() < settings["minimum_test_days"]:
        LOG.warning("The labeled test calendar is shorter than the configured year-long target")
    provider = IFSRuns.from_lake(lake, schema, settings["ifs"], frame.issue_at.min(), frame.issue_at.max())
    return frame, geo, edges, provider, train, calibration.to_numpy(), blend.to_numpy(), validation | test


def save_mass(output, name, frame, ids, mass, details):
    if len(ids):
        mass = np.asarray(mass, dtype="float32")
        if not np.isfinite(mass).all() or (mass < 0).any() or not np.allclose(mass.sum(axis=1), 1., atol=2e-6):
            raise ValueError(f"Invalid forecast PMF for {name}")
        rows = frame.iloc[ids][KEY].assign(pmf=list(mass))
        write(output / "predictions", name, rows)
    atomic(output / "costs" / f"{name}.joblib", lambda path: dump(details | {"issues": len(ids)}, path))


def save_prediction(output, frame, prediction, settings, **details):
    name = prediction.name
    samples = prediction.samples
    ids = np.array(sorted(samples), dtype=int)
    if len(ids):
        lo, hi = settings["outcome_min"], settings["outcome_max"]
        mass = np.vstack([np.bincount(settlement_bins(samples[i], lo, hi) - lo + 1, minlength=hi - lo + 3)
                          / len(samples[i]) for i in ids])
    else:
        mass = []
    save_mass(output, name, frame, ids, mass, prediction.details | details | {"family": prediction.family})


def validate_schedule(schedule):
    present = schedule.initialization_time_utc.notna()
    checks = {
        "initialization_after_issue": schedule.initialization_time_utc.gt(schedule.issue_at),
        "availability_after_issue": schedule.available_time_utc.gt(schedule.issue_at),
        "availability_before_initialization": schedule.available_time_utc.lt(schedule.initialization_time_utc),
        "selected_run_without_release": present & schedule.available_time_utc.isna(),
        "non_00z_12z_initialization": present & ~schedule.cycle.isin([0, 12]),
        "negative_forward_lead": schedule.first_forward_lead_hours.lt(0),
        "observation_cutoff_after_issue": schedule.observation_cutoff_utc.gt(schedule.issue_at),
        "duplicate_issue_key": schedule.duplicated(KEY),
        **data.cli_calendar_checks(schedule),
    }
    report = pd.DataFrame({"check": checks.keys(), "violations": [int(value.sum()) for value in checks.values()]})
    if report.violations.any():
        raise ValueError(f"Point-in-time validation failed: {report.loc[report.violations.gt(0)].to_dict('records')}")
    return report


def full_variants(output, inputs, geo, edges, train, calibration, held, settings, config):
    ids = np.flatnonzero(held)
    for name in FULL_VARIANTS:
        if (output / "costs" / f"{name}.joblib").exists():
            continue
        model, features, saved = full_gnn.fit(name, inputs, geo, edges, train, calibration, ids, settings,
                                               output / "models", config, resume=True)
        start = perf_counter()
        _, _, mass, _ = full_gnn.predict(model, features, saved, ids, batch_size=config["batch_size"])
        batch_seconds = perf_counter() - start
        start = perf_counter()
        for _ in range(15):
            full_gnn.predict(model, features, saved, ids[:1])
        details = saved["training"] | {"batch_seconds": batch_seconds, "single_ms": (perf_counter() - start) / .015,
                                       "family": "gnn", "source": inputs.provider.source}
        save_mass(output, name, inputs.frame, ids, mass, details)


def run(lake, output, settings, config, phase):
    output.mkdir(parents=True, exist_ok=True)
    for subdirectory in ("predictions", "models", "costs"):
        (output / subdirectory).mkdir(exist_ok=True)
    with FileLock(output / "run.lock"):
        schema = archive_audit(lake, output, settings)
        if phase == "audit":
            return
        torch.set_num_threads(settings["threads"])
        settings = settings | {"station_ids": list(schema.stations), "ifs_fields": list(schema.fields)}
        frame, geo, edges, provider, train, calibration, blend, held = prepare(lake, settings, schema)
        settings_path = output / "configuration.json"
        signature_files = [*lake.glob("normalized/daily/source=nws_cli/year=*/rows.parquet"),
                           lake / "metadata/stations.parquet", lake / "metadata/edges.parquet"]
        manifest = dict(settings=settings, full_gnn=config, archive=provider.cache_key,
                        observation_version=data.observation_cache_version(settings),
                        labels_and_geography=signature(signature_files))
        if settings_path.exists() and json.loads(settings_path.read_text()) != manifest:
            raise ValueError("Use a separate benchmark directory when archive inputs or settings change")
        atomic(settings_path, lambda path: path.write_text(json.dumps(manifest, indent=2)))
        features_path = output / "issue_features.joblib"
        if features_path.exists():
            features, nodes = load(features_path)
        else:
            features, nodes = issue_features(frame, provider)
            atomic(features_path, lambda path: dump((features, nodes), path, compress=2))
        frame = pd.concat([frame, features], axis=1)
        frame["validation_role"] = np.select([calibration, blend], ["early_stopping", "blend_fit"], default="")
        schedule = frame[[*KEY, "actual", "start_at", "end_at", "label_at", "split", "validation_role", "checkpoint",
                          "clock_et", "offset_et", "minutes_left", "stage", "observed_extreme", "observation_cutoff_utc",
                          *HIGH_COLUMNS,
                          *[name for name in features if not name.startswith("nwp__")]]]
        write(output, "schedule", schedule)
        write(output, "point_in_time_audit", validate_schedule(schedule))
        LOG.info("Prepared %s training days, %s validation days and %s test days",
                 frame.loc[train, "day"].nunique(), frame.loc[calibration | blend, "day"].nunique(),
                 frame.loc[frame.split.eq("test"), "day"].nunique())
        if phase in ("gnn", "all"):
            full_variants(output, full_gnn.Inputs(frame, provider, settings), geo, edges,
                          train, calibration, held, settings, config)
            from .ifs_benchmark import gnn_models

            gnn_models(lake, output, frame, nodes, provider, geo, edges, train, calibration, held, settings, config)
        if phase != "gnn":
            from .ifs_benchmark import finish

            finish(lake, output, frame, nodes, provider, geo, edges, train, calibration, blend, held, settings, phase)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/ifs_forecast.toml"))
    parser.add_argument("--phase", choices=["audit", "gnn", "older", "report", "all"], default="all")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.lake, args.output or args.lake / "forecast/ifs_hres_single_run_max", *settings_from(args.config), args.phase)


if __name__ == "__main__":
    main()
