"""Train Remaining Upside experiments from the deterministic benchmark snapshot."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from joblib import dump, load

from ..store import atomic
from . import full_gnn, remaining_upside_graph as graph, remaining_upside_trees as trees
from .boosted_gnn import SMOOTH
from .boosted_gnn_run import DEFAULT_BENCHMARK
from .clock_blend import pool_pair
from .deterministic_evaluation import archived
from .deterministic_features import TrioDisagreement
from .deterministic_models import PRIMARY, attribution_ids, slug
from .deterministic_nwp import SOURCES, Provider, prepare_runs
from .deterministic_run import (
    DEFAULT_OUTPUT as DETERMINISTIC, STATION_FEED_POINTER, json_write, observation_files, time_range,
)
from .extended_metrics import KEY
from .gnn_explainability import signature
from ..temperature import HIGH_COLUMNS, floor_argument, running_high
from ..features import read_observations
from .data import forecast_station_reports
from .ifs_run import station_registry
from .remaining_upside import OBJECTIVES, UPSIDE, calibrate, fit_calibration, targets
from .remaining_upside_features import forward_features, historical_warming, observation_features, tree_columns
from .run import write

LOG = logging.getLogger(__name__)
DEFAULT_OUTPUT = "forecast/remaining_upside"
SPLITS = ("train", "validation", "test")
GRAPH = ("static_gnn", "full_gnn")


def read_pointer(root, filename="latest.json"):
    return root / json.loads((root / filename).read_text(encoding="utf-8"))["run"]


def calendar(lake, frame, settings):
    known = frame[["KNYC__temp_f", "observed_extreme", "actual"]].notna().all(axis=1).to_numpy()
    frozen, _ = archived(lake, frame, settings)
    frozen_test = np.isin(np.arange(len(frame)), frozen) | frame.split.ne("test").to_numpy()
    available = {source: frame[f"{source}_available"].to_numpy(dtype=bool) for source in SOURCES}
    base = [known & frozen_test & frame.split.eq(split).to_numpy() for split in SPLITS]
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
               *(column for column in HIGH_COLUMNS if column in frame)]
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
    if HIGH_COLUMNS[0] not in schedule:
        first = schedule.start_at.min() - pd.Timedelta(minutes=4)
        raw = read_observations(lake, ["KNYC"], first, schedule.end_at.max(), ["temp_f"])
        schedule = schedule.join(running_high(forecast_station_reports(raw, "KNYC", settings), schedule,
                                              cutoff="observation_cutoff_utc"))
        schedule["observed_extreme"] = schedule[HIGH_COLUMNS[0]]
    cohorts, audit = calendar(lake, schedule, settings)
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
    history = historical_warming(schedule).loc[keep].reset_index(drop=True)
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
    split = days[len(days) // 2]
    selection = validation[frame.day.iloc[validation].lt(split)]
    calibration = validation[frame.day.iloc[validation].ge(split)]
    first_calibration = frame.issue_at.iloc[calibration].min()
    selection = selection[frame.label_at.iloc[selection].lt(first_calibration)]
    if not len(selection) or not len(calibration):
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


def publish(output, name, forecast, rows, settings, metadata):
    high = rows.observed_extreme.to_numpy()
    if (forecast.draws < floor_argument(rows, "max")[:, None]).any():
        raise ValueError("Reconstruction assigned temperature below the precision-aware floor")
    save_prediction(output, name, rows, forecast.mass(settings), forecast.exceed(high), metadata)


def fit_trees(output, label, frame, sources, settings, ids, methods, engines):
    train, selection, calibration, test = ids
    columns = tree_columns(frame, settings["station_ids"], sources)
    data = frame[columns].astype("float32")
    fitted_columns = data.iloc[train].nunique(dropna=False).gt(1)
    data = data.loc[:, fitted_columns]
    sample = attribution_ids(frame, test, settings)
    for engine in engines:
        event_model = None
        for objective in OBJECTIVES:
            point_path = output / "models" / f"{slug(label)}_{engine}_{objective}_point.joblib"
            point_model = load(point_path)["center"] if point_path.is_file() else None
            enabled = (("point",) if objective not in UPSIDE else
                       tuple(key for key in methods if key != "zero_inflated" or objective == "high"))
            for method in enabled:
                name = "_".join((slug(label), engine, objective, method))
                path = output / "models" / f"{name}.joblib"
                saved = load(path) if path.is_file() else None
                if saved and method in ("quantile", "hurdle") and tuple(saved.get("levels", ())) != trees.TREE_QUANTILES:
                    saved = None
                if saved and already_saved(output, name):
                    point_model = saved.get("center", point_model) if method == "point" else point_model
                    event_model = saved.get("event", event_model)
                    continue
                if saved is None:
                    LOG.info("Fitting %s", name)
                    saved = trees.fit(engine, objective, method, data.iloc[train], frame.iloc[train], sources,
                                      settings, point=point_model, event_model=event_model)
                    saved.update(name=name)
                    if method == "point":
                        trees.fit_point_spread(saved, data.iloc[selection], frame.iloc[selection], settings)
                    rows = frame.iloc[calibration]
                    pred = trees.predict(saved, rows, settings, x=data.iloc[calibration])
                    saved["calibration"] = fit_calibration(pred, rows, settings["seed"])
                    atomic(path, lambda stage: dump(saved, stage, compress=2))
                if method == "point":
                    point_model = saved["center"]
                event_model = saved.get("event", event_model)
                rows = frame.iloc[test]
                pred = trees.predict(saved, rows, settings, x=data.iloc[test])
                pred = calibrate(pred, rows, saved["calibration"])
                if method == "point" and len(sample):
                    shap, sensitivity = trees.explanations(saved, data.iloc[sample], frame.iloc[sample],
                                                           data.iloc[train], settings)
                    write(output / "explanations", f"{name}_shap", shap)
                    if not sensitivity.empty:
                        write(output / "explanations", f"{name}_sensitivity", sensitivity)
                metadata = dict(configuration=label, architecture=engine, objective=objective, method=method)
                if "levels" in saved:
                    metadata["levels"] = list(saved["levels"])
                publish(output, name, pred, rows, settings, metadata)


def fit_graphs(lake, benchmark, output, label, frame, sources, geo, definitions, settings, ids, kinds):
    todo = {kind: [objective for objective in ("direct", *UPSIDE)
                   if not already_saved(output, f"{slug(label)}_{kind}_{objective}")] for kind in kinds}
    if not any(todo.values()):
        return
    train, selection, calibration, test = ids
    config = definitions["full_gnn"]
    fit = full_gnn.training_ids(frame, train, config["training_stride"])
    use = np.unique(np.concatenate([fit, selection, calibration, test]))
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    runs = source_runs(lake, benchmark, frame, definitions, settings, sources)
    provider = TrioDisagreement(runs) if label == "Trio" else Provider(runs, sources)
    inputs = graph.GraphInputs(frame, provider, sources, settings)
    size = config["batch_size"]
    for kind, objectives in todo.items():
        if not objectives:
            continue
        LOG.info("Preparing %s graph inputs for %s", kind, label)
        features = inputs.prepare(kind, fit, use, size)
        for objective in objectives:
            name = f"{slug(label)}_{kind}_{objective}"
            path = output / "models" / f"{name}.pt"
            model, saved = graph.fit(features, geo, edges, fit, selection, objective, config, path)
            rows = frame.iloc[calibration]
            pred = graph.predict(model, features, saved, calibration, size)
            saved["calibration"] = fit_calibration(pred, rows, settings["seed"])
            atomic(path, lambda stage: torch.save(saved, stage))
            rows = frame.iloc[test]
            pred = calibrate(graph.predict(model, features, saved, test, size), rows, saved["calibration"])
            attribution = graph.explanations(model, features, saved, test, size, name)
            if not attribution.empty:
                write(output / "explanations", f"{name}_stations", attribution)
            publish(output, name, pred, rows, settings, dict(configuration=label, architecture=kind,
                                                            objective=objective, method="quantile"))
        del features


def blend(output, label, rows):
    prefix = slug(label)
    weight = SMOOTH.gnn_weight(rows.hour)
    for objective in ("residual", *UPSIDE):
        static_objective = "direct" if objective == "residual" else objective
        left = f"{prefix}_xgboost_{objective}_point"
        right = f"{prefix}_static_gnn_{static_objective}"
        if not all(already_saved(output, part) for part in (left, right)):
            continue
        parts = [pd.read_parquet(output / "predictions" / f"{part}.parquet") for part in (left, right)]
        for part in parts:
            pd.testing.assert_frame_equal(part[KEY], rows[KEY].reset_index(drop=True))
        mass = pool_pair(*(np.stack(part.pmf) for part in parts), weight)
        exceed = (1 - weight) * parts[0].p_exceed + weight * parts[1].p_exceed
        save_prediction(output, f"{prefix}_crazy_8_{objective}", rows, mass, exceed,
                        dict(configuration=label, architecture="crazy_8", objective=objective, method="blend",
                             blend_hours_et=[SMOOTH.start, SMOOTH.end], components=[left, right]))


def run(lake, root, benchmark, phase, configurations, methods, families, *, resume=False,
        integrate_running_high_uncertainty=False):
    manifest = json.loads((benchmark / "configuration.json").read_text(encoding="utf-8"))
    definitions, settings = manifest["definitions"], manifest["settings"]
    if integrate_running_high_uncertainty:
        settings["integrate_running_high_uncertainty"] = True
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(settings["threads"])
    files = [benchmark / f"{name}.parquet" for name in ("prepared", "schedule")]
    files += [lake / DEFAULT_BENCHMARK / "schedule.parquet", *observation_files(lake, settings)]
    code = sorted(Path(__file__).parent.glob("remaining_upside*.py"))
    stamp = signature(files + [Path(__file__).parents[1] / "temperature.py"]
                      + [path for path in code if path.stem != "remaining_upside_evaluation"])
    run_id = hashlib.sha256(repr((benchmark.resolve(), manifest, stamp)).encode()).hexdigest()[:16]
    output = read_pointer(root) if phase == "report" else root / "runs" / run_id
    if (resume and (output / "configuration.json").is_file()) or phase == "report":
        existing = json.loads((output / "configuration.json").read_text(encoding="utf-8"))
        if phase == "report" and existing["settings"].get("integrate_running_high_uncertainty"):
            settings["integrate_running_high_uncertainty"] = True
        if existing != manifest | {"benchmark": str(benchmark.resolve())}:
            raise ValueError("The existing run was prepared from a different deterministic snapshot")
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    with FileLock(output / "workflow.lock"):
        if phase == "report":
            from .remaining_upside_evaluation import report

            report(lake, output, settings)
            return output
        json_write(output / "configuration.json", manifest | {"benchmark": str(benchmark.resolve())})
        frame, geo = prepare(lake, benchmark, output, definitions, settings)
        json_write(root / "latest.json", {"run": output.relative_to(root).as_posix()})
        if phase != "prepare" and not frame.empty:
            for label in configurations:
                flag = f"use_{slug(label)}"
                if flag not in frame:
                    LOG.info("%s is waiting for sufficient archived coverage", label)
                    continue
                local = frame.loc[frame[flag]].reset_index(drop=True)
                sources, ids = PRIMARY[label], partitions(local)
                engines = tuple(engine for engine in trees.ENGINES if engine in families)
                kinds = tuple(kind for kind in GRAPH if kind in families)
                if engines:
                    fit_trees(output, label, local, sources, settings, ids, methods, engines)
                if kinds:
                    fit_graphs(lake, benchmark, output, label, local, sources, geo, definitions, settings, ids, kinds)
                blend(output, label, local.iloc[ids[-1]])
        if phase == "all":
            from .remaining_upside_evaluation import report

            report(lake, output, settings)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--benchmark", type=Path, help="Specific deterministic run directory containing prepared.parquet")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("prepare", "train", "report", "all"), default="all")
    parser.add_argument("--configuration", action="append", choices=tuple(PRIMARY))
    parser.add_argument("--method", action="append", choices=trees.METHODS)
    parser.add_argument("--family", action="append", choices=(*trees.ENGINES, *GRAPH))
    parser.add_argument("--resume", action="store_true", help="Resume the run for these inputs and settings")
    parser.add_argument("--integrate-running-high-uncertainty", action="store_true",
                        help="Mix compatible ASOS highs in quantile and continuous tree forecasts")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = args.output or args.lake / DEFAULT_OUTPUT
    if (args.resume or args.phase == "report") and not args.benchmark:
        args.benchmark = Path(json.loads((read_pointer(root) / "configuration.json").read_text())["benchmark"])
    if args.benchmark is None and not (args.lake / DETERMINISTIC / STATION_FEED_POINTER).is_file():
        parser.error("prepare a station-feed snapshot with deterministic_run --phase prepare "
                     "--station-feed-delay-minutes 2, or pass --benchmark explicitly")
    benchmark = args.benchmark or read_pointer(args.lake / DETERMINISTIC, STATION_FEED_POINTER)
    result = run(args.lake, root, benchmark, args.phase, args.configuration or tuple(PRIMARY),
                 args.method or trees.METHODS, args.family or (*trees.ENGINES, *GRAPH), resume=args.resume,
                 integrate_running_high_uncertainty=args.integrate_running_high_uncertainty)
    print(result.resolve())


if __name__ == "__main__":
    main()
