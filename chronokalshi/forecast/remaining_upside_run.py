"""Train and evaluate point-in-time KNYC daily-high gradient boosting models."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from filelock import FileLock
from joblib import dump, load

from ..features import read_observations
from ..store import atomic
from ..temperature import HIGH_COLUMNS, floor_argument, running_high
from . import remaining_upside_trees as trees
from .artifacts import json_write, signature, station_registry, write
from .data import forecast_station_reports
from .deterministic_nwp import SOURCES, Provider, prepare_runs
from .deterministic_run import DEFAULT_OUTPUT as DETERMINISTIC, STATION_FEED_POINTER, observation_files, time_range
from .extended_metrics import KEY
from .model_registry import DEFAULT_METHODS, PRIMARY, ROLES, slug
from .remaining_upside import UPSIDE, calibrate, fit_calibration, targets
from .remaining_upside_features import (
    forward_features, historical_warming, observation_features, station_high, tree_columns,
)
from .settlement_scores import support

LOG = logging.getLogger(__name__)
DEFAULT_OUTPUT = "forecast/running_high"
SPLITS = ("train", "validation", "test")
ABLATIONS = ("legacy", "unconditioned", "no_disagreement")


def read_pointer(root, filename="latest.json"):
    return root / json.loads((root / filename).read_text(encoding="utf-8"))["run"]


def calendar(frame, settings):
    known = frame[["KNYC__temp_f", "observed_extreme", "actual"]].notna().all(axis=1).to_numpy()
    available = {source: frame[f"{source}_available"].to_numpy(dtype=bool) for source in SOURCES}
    base = [known & frame.split.eq(split).to_numpy() for split in SPLITS]
    common = np.logical_and.reduce(list(available.values()))
    minima = [settings[f"minimum_{part}_days"] for part in ("training", "validation", "test")]
    ready = all(frame.day[mask & common].nunique() >= required
                for mask, required in zip(base, minima, strict=True))
    cohorts, audit = {}, []
    for name, sources in PRIMARY.items():
        # Fall back to source-specific calendars only if the shared calendar is too sparse.
        eligible = common if ready else np.logical_and.reduce([available[src] for src in sources])
        masks = [part & eligible for part in base]
        counts = [frame.day[mask].nunique() for mask in masks]
        usable = all(n >= minimum for n, minimum in zip(counts, minima, strict=True))
        if usable:
            cohorts[name] = np.logical_or.reduce(masks)
        for split, mask, days, minimum in zip(SPLITS, masks, counts, minima, strict=True):
            rows = frame.loc[mask]
            audit.append(dict(configuration=name, cohort="matched" if ready or name == "Trio" else "source",
                              split=split, ready=usable, eligible_rows=int(mask.sum()), days=days,
                              minimum_days=minimum, first_day=rows.day.min(), last_day=rows.day.max(),
                              below_observed=int(rows.actual.lt(rows.observed_extreme).sum()),
                              below_settlement_floor=int(rows.actual.lt(np.floor(floor_argument(rows, "max") + .5)).sum())))
    return cohorts, pd.DataFrame(audit)


def source_runs(lake, benchmark, frame, definitions, settings, sources):
    start, stop = time_range(settings)
    runs = {key: prepare_runs(lake, benchmark.parent.parent / "run_cache", key, start, stop,
                              tuple(settings["station_ids"]), definitions[key]) for key in sources}
    for key, run in runs.items():
        expected = frame.loc[frame[f"{key}_available"]]
        current, previous = run.select_target_runs(expected)
        choices = {key: current}
        if len(sources) == 3:
            choices[f"{key}_previous"] = previous
        for prefix, selected in choices.items():
            init, release, _ = run.clocks(selected)
            if not (np.array_equal(init, pd.DatetimeIndex(expected[f"{prefix}_init"]).as_unit("ns").asi8)
                    and np.array_equal(release, pd.DatetimeIndex(expected[f"{prefix}_release"]).as_unit("ns").asi8)):
                raise ValueError(f"{key} selected runs changed since preparation. Refresh the deterministic snapshot.")
    return runs


def write_targets(output, frame):
    columns = [*KEY, "split", "observation_cutoff_utc", "label_at", "actual", "KNYC__temp_f", "observed_extreme",
               "running_high_observed_f", *HIGH_COLUMNS]
    table = frame[columns].assign(target_latest_f=targets(frame, "latest"), target_high_f=targets(frame, "high"))
    write(output, "targets", table)


def prepare(lake, benchmark, output, definitions, settings):
    prepared = output / "prepared.parquet"
    geo = station_registry(lake).reset_index(drop=True)
    if list(geo.station) != settings["station_ids"]:
        raise ValueError("The station registry differs from the deterministic snapshot")
    schedule = pd.read_parquet(benchmark / "schedule.parquet")
    if not (pd.read_parquet(benchmark / "point_in_time_audit.parquet").violations == 0).all():
        raise ValueError("Deterministic benchmark has point-in-time violations")
    # Target and floor use delayed observations. The undelayed extrema identify a
    # different information set and are never used as predictors.
    anchors = pd.read_parquet(benchmark / "prepared.parquet", columns=[*KEY, "KNYC__temp_f"])
    pd.testing.assert_frame_equal(schedule[KEY], anchors[KEY])
    schedule["KNYC__temp_f"] = anchors["KNYC__temp_f"]
    first = schedule.start_at.min() - pd.Timedelta(minutes=4)
    raw = read_observations(lake, ["KNYC"], first, schedule.end_at.max(), ["temp_f"])
    reports = forecast_station_reports(raw, "KNYC", settings)
    schedule = schedule.drop(columns=list(HIGH_COLUMNS), errors="ignore")
    schedule = schedule.join(running_high(reports, schedule, cutoff="observation_cutoff_utc"))
    schedule["running_high_observed_f"], _ = station_high(reports, schedule)
    schedule["observed_extreme"] = schedule[HIGH_COLUMNS[0]]
    history = historical_warming(schedule)
    legacy_history = historical_warming(schedule.assign(observed_extreme=schedule.running_high_observed_f))
    history = pd.concat([history, legacy_history.add_prefix("legacy_")], axis=1)
    write(output, "issue_history", schedule[[*KEY, "stage", "minutes_left", "season", "regime", "actual", "label_at",
                                             "observed_extreme", "running_high_observed_f",
                                             *(f"raw_{source}" for source in SOURCES)]])
    cohorts, audit = calendar(schedule, settings)
    write(output, "coverage", audit)
    if not cohorts:
        return pd.DataFrame(), geo
    if prepared.is_file():
        frame = pd.read_parquet(prepared)
        if not (output / "targets.parquet").is_file():
            write_targets(output, frame)
        return frame, geo
    keep = np.logical_or.reduce(list(cohorts.values()))
    LOG.info("Preparing additional warming features for %d matched issues", keep.sum())
    frame = pd.read_parquet(benchmark / "prepared.parquet").loc[keep].copy().reset_index(drop=True)
    pd.testing.assert_frame_equal(schedule.loc[keep, KEY].reset_index(drop=True), frame[KEY])
    for column in ("observed_extreme", *HIGH_COLUMNS):
        frame[column] = schedule.loc[keep, column].reset_index(drop=True)
    frame["observed_max"] = frame.observed_extreme
    for label, mask in cohorts.items():
        frame[f"use_{slug(label)}"] = mask[keep]
    obs, diagnostics = observation_features(lake, frame, geo, settings)
    history = history.loc[keep].reset_index(drop=True)
    frame = pd.concat([frame, obs, diagnostics, history], axis=1)
    pressure = frame.KNYC__pressure_change_180
    change = frame.KNYC__temp_change_180
    frame["front_proxy"] = np.select([pressure.ge(2) & change.le(-8), pressure.le(-2) & change.ge(8)],
                                     ["cold frontal passage proxy", "warm frontal passage proxy"], default="other")
    frame["realized_weather"] = frame.realized_weather.mask(
        frame.realized_weather.eq("daylight cooling") & frame.hour.ge(12), "afternoon cooling")
    sources = tuple(src for src in SOURCES if any(src in PRIMARY[label] for label in cohorts))
    runs = source_runs(lake, benchmark, frame, definitions, settings, sources)
    frame = pd.concat([frame, forward_features(frame, Provider(runs, sources), settings["feature_batch_size"])], axis=1)
    write(output, "prepared", frame)
    write_targets(output, frame)
    return frame, geo


def partitions(frame):
    train, validation, test = [np.flatnonzero(frame.split.eq(split)) for split in SPLITS]
    days = frame.day.iloc[validation].sort_values().unique()
    if len(days) < 2:
        raise ValueError("Separate chronological selection and calibration windows are required")
    split = days[len(days) // 2]
    selection = validation[frame.day.iloc[validation].lt(split)]
    calibration = validation[frame.day.iloc[validation].ge(split)]
    first_calibration = frame.issue_at.iloc[calibration].min()
    selection = selection[frame.label_at.iloc[selection].lt(first_calibration)]
    if len(selection):
        train = train[frame.label_at.iloc[train].le(frame.issue_at.iloc[selection].min())]
    if len(test):
        calibration = calibration[frame.label_at.iloc[calibration].le(frame.issue_at.iloc[test].min())]
    if not len(train) or not len(selection) or not len(calibration):
        raise ValueError("Separate chronological selection and calibration windows are required")
    return train, selection, calibration, test


def save_prediction(output, name, rows, pmf, exceed, metadata):
    if not np.isfinite(pmf).all() or (pmf < -1e-7).any() or not np.allclose(pmf.sum(axis=1), 1.):
        raise ValueError(f"Invalid probability mass for {name}")
    write(output / "predictions", name, rows[KEY].assign(
        pmf=list(pmf.astype("float32")), p_exceed=np.asarray(exceed, dtype="float32")))
    json_write(output / "predictions" / f"{name}.json", metadata)


def already_saved(output, name):
    path = output / "predictions" / name
    return path.with_suffix(".parquet").exists() and path.with_suffix(".json").exists()


def publish(output, name, forecast, rows, settings, metadata, *, verify_floor=True, reference_high=None):
    high = rows.observed_extreme if reference_high is None else reference_high
    if verify_floor and (forecast.draws < floor_argument(rows, "max")[:, None]).any():
        raise ValueError("Reconstruction assigned temperature below the precision-aware floor")
    mass = forecast.mass(settings)
    exceed = (mass * (support(settings) > high.to_numpy()[:, None])).sum(axis=1)
    save_prediction(output, name, rows, mass, exceed, metadata)


def legacy_features(frame):
    """Replace the full high-derived feature path with the reported maximum for a matched ablation."""
    reported = frame.running_high_observed_f
    change = reported - frame.observed_extreme
    overrides = {"observed_extreme": reported, "KNYC__daily_high": reported,
                 "KNYC__deficit": reported - frame["KNYC__temp_f"],
                 "KNYC__hours_since_peak": frame.running_high_observed_age_hours}
    overrides.update({key: frame[key] - change for key in frame if key.endswith("__KNYC_remain_rise_from_high")})
    overrides.update({key.removeprefix("legacy_"): frame[key] for key in frame if key.startswith("legacy_warming_")})
    overrides.update({key: reported if key != HIGH_COLUMNS[4] else 0. for key in (*HIGH_COLUMNS[1:3], HIGH_COLUMNS[4])})
    return frame.assign(**overrides)


def fit_trees(output, label, frame, sources, settings, ids, methods, engines, ablations):
    train, selection, calibration, test = ids
    primary = {objective: tuple(methods) for objective in UPSIDE} if methods else DEFAULT_METHODS.copy()
    if not methods and label == "Trio":
        primary["high"] += ("point", "quantile")
    variants = [
        ("unconditioned", frame, {"direct": ("point",), "residual": ("point",)}),
        ("corrected", frame, primary),
    ]
    controls = {"latest": ("point",), "high": ("hurdle",)}
    if "unconditioned" in ablations:
        variants.append(("corrected", frame, {"direct": ("point",)}))
    if "legacy" in ablations:
        variants.append(("legacy", legacy_features(frame), controls))
    if "no_disagreement" in ablations and label == "Trio":
        variants.append(("no_disagreement", frame, controls))
    for variant, features, objectives in variants:
        columns = tree_columns(features, settings["station_ids"], sources,
                               "corrected" if variant == "no_disagreement" else variant)
        if variant == "no_disagreement":
            columns = [key for key in columns if not key.startswith("nwp__dis__")]
        columns = features.iloc[train][columns].nunique(dropna=False).loc[lambda count: count.gt(1)].index
        data = features[columns].astype("float32")
        for engine in engines:
            event_model = None
            for objective, requested in objectives.items():
                point_model = None
                for method in requested:
                    if method == "zero_inflated" and objective != "high":
                        continue
                    name = "_".join((slug(label), engine, objective, method))
                    if variant not in ("unconditioned", "corrected") or objective == "direct" and variant == "corrected":
                        name += "_" + variant
                    path = output / "models" / f"{name}.joblib"
                    saved = load(path) if path.is_file() else None
                    if saved is None:
                        LOG.info("Fitting %s", name)
                        started = perf_counter()
                        saved = trees.fit(engine, objective, method, data.iloc[train], features.iloc[train], sources,
                                          settings, variant="corrected" if variant == "no_disagreement" else variant,
                                          point=point_model, event_model=event_model)
                        saved.update(name=name, benchmark_variant=variant, settings=settings)
                        if method == "point":
                            trees.fit_point_spread(saved, data.iloc[selection], features.iloc[selection], settings)
                        rows = features.iloc[calibration]
                        pred = trees.predict(saved, rows, settings, x=data.iloc[calibration])
                        saved["calibration"] = fit_calibration(pred, rows, settings["seed"])
                        saved["training_seconds"] = perf_counter() - started
                        atomic(path, lambda stage: dump(saved, stage, compress=2))
                    if method == "point":
                        point_model = saved["center"]
                    event_model = saved.get("event", event_model)
                    if already_saved(output, name):
                        continue
                    rows = features.iloc[test]
                    started = perf_counter()
                    pred = trees.predict(saved, rows, settings, x=data.iloc[test])
                    fitted = calibrate(pred, rows, saved["calibration"])
                    seconds = perf_counter() - started
                    sample = rows.iloc[np.linspace(0, len(rows) - 1, min(len(rows), 24), dtype=int)]
                    latency = []
                    for index in sample.index:
                        start = perf_counter()
                        single = sample.loc[[index]]
                        calibrate(trees.predict(saved, single, settings), single, saved["calibration"]).mass(settings)
                        latency.append(1000 * (perf_counter() - start))
                    role = ROLES[objective] if variant == "corrected" else "benchmark"
                    metadata = dict(configuration=label, architecture=engine, objective=objective, method=method,
                                    role=role, variant=variant, training_seconds=saved["training_seconds"],
                                    batch_ms_per_issue=1000 * seconds / len(rows),
                                    single_issue_p50_ms=float(np.median(latency)),
                                    single_issue_p95_ms=float(np.percentile(latency, 95)))
                    for suffix, forecast, calibrated in (("", fitted, True), ("_uncalibrated", pred, False)):
                        publish(output, name + suffix, forecast, rows, settings,
                                metadata | {"calibrated": calibrated, "role": role if calibrated else "benchmark"},
                                verify_floor=variant != "unconditioned",
                                reference_high=frame.observed_extreme.iloc[test])


def run(lake, root, benchmark, phase, configurations, methods, families, *, resume=False, ablations=(), retrospective=False):
    if phase == "report":
        from .consolidated_evaluation import report

        output = read_pointer(root)
        with FileLock(output / "workflow.lock"):
            return report(lake, output, retrospective=retrospective)
    manifest = json.loads((benchmark / "configuration.json").read_text(encoding="utf-8"))
    definitions, settings = manifest["definitions"], manifest["settings"]
    settings.update(integrate_running_high_uncertainty=True, running_high_version="celsius-metar")
    settings.pop("legacy_running_high", None)
    definitions.pop("full_gnn", None)
    root.mkdir(parents=True, exist_ok=True)
    files = [benchmark / f"{name}.parquet" for name in ("prepared", "schedule")]
    files += [*observation_files(lake, settings), benchmark / "point_in_time_audit.parquet"]
    code = sorted(Path(__file__).parent.glob("remaining_upside*.py"))
    stamp = signature(files + [Path(__file__).parents[1] / "temperature.py"]
                      + [path for path in code if path.stem != "remaining_upside_evaluation"])
    run_id = hashlib.sha256(repr((benchmark.resolve(), manifest, stamp)).encode()).hexdigest()[:16]
    output = root / "runs" / run_id
    if resume and (output / "configuration.json").is_file():
        existing = json.loads((output / "configuration.json").read_text(encoding="utf-8"))
        if existing != manifest | {"benchmark": str(benchmark.resolve())}:
            raise ValueError("The existing run was prepared from a different deterministic snapshot")
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    with FileLock(output / "workflow.lock"):
        json_write(output / "configuration.json", manifest | {"benchmark": str(benchmark.resolve())})
        frame, _ = prepare(lake, benchmark, output, definitions, settings)
        if phase != "prepare" and not frame.empty:
            for label in configurations:
                flag = f"use_{slug(label)}"
                if flag not in frame:
                    LOG.info("%s is waiting for sufficient archived coverage", label)
                    continue
                local = frame.loc[frame[flag]].reset_index(drop=True)
                sources, ids = PRIMARY[label], partitions(local)
                engines = tuple(engine for engine in trees.ENGINES if engine in families)
                fit_trees(output, label, local, sources, settings, ids, methods, engines, ablations)
        if phase != "prepare":
            if not any((output / "predictions").glob("*.json")):
                raise ValueError(f"No forecasts were fitted. Inspect {output / 'coverage.parquet'} for eligible dates.")
            json_write(root / "latest.json", {"run": output.relative_to(root).as_posix()})
        if phase == "all":
            from .consolidated_evaluation import report

            report(lake, output, settings, retrospective=retrospective)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--benchmark", type=Path, help="Specific deterministic run directory containing prepared.parquet")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("prepare", "train", "report", "all"), default="all")
    parser.add_argument("--configuration", action="append", choices=tuple(PRIMARY))
    parser.add_argument("--method", action="append", choices=trees.METHODS)
    parser.add_argument("--family", action="append", choices=trees.ENGINES)
    parser.add_argument("--resume", action="store_true", help="Resume the run for these inputs and settings")
    parser.add_argument("--retrospective", action="store_true", help="Score the frozen retirement archives")
    parser.add_argument("--ablation", action="append", choices=ABLATIONS,
                        help="Run a matched feature, conditioning or NWP disagreement control")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = args.output or args.lake / DEFAULT_OUTPUT
    if args.resume and args.benchmark is None and (root / "latest.json").is_file():
        args.benchmark = Path(json.loads((read_pointer(root) / "configuration.json").read_text())["benchmark"])
    if (args.phase != "report" and args.benchmark is None
            and not (args.lake / DETERMINISTIC / STATION_FEED_POINTER).is_file()):
        parser.error("prepare a station-feed snapshot with deterministic_run --phase prepare "
                     "--station-feed-delay-minutes 2, or pass --benchmark explicitly")
    benchmark = None if args.phase == "report" else (
        args.benchmark or read_pointer(args.lake / DETERMINISTIC, STATION_FEED_POINTER))
    result = run(args.lake, root, benchmark, args.phase, args.configuration or tuple(PRIMARY),
                 args.method, args.family or trees.ENGINES, resume=args.resume,
                 ablations=args.ablation or (), retrospective=args.retrospective)
    print(result.resolve())


if __name__ == "__main__":
    main()
