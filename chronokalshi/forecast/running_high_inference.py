"""Issue a trained gradient-boosting forecast from point-in-time lake inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import load

from ..temperature import HIGH_COLUMNS
from . import data, remaining_upside_trees as trees
from .deterministic_features import conditional_history, pair_name, sources_batch, weather_regime
from .deterministic_nwp import Provider, SOURCES, prepare_runs
from .extended_metrics import clock_slot
from .model_registry import ROLES
from .remaining_upside import calibrate
from .remaining_upside_features import forward_features, historical_warming, observation_features
from .remaining_upside_run import DEFAULT_OUTPUT, read_pointer
from .settlement_scores import support


def issue_features(lake, run, day, issue, sources, *, hindcast=False):
    config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    settings, definitions = config["settings"], config["definitions"]
    stop = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
    stamp = pd.Timestamp(issue)
    if stamp.tzinfo is None:
        raise ValueError("The issue timestamp requires a timezone offset")
    stamp = stamp.tz_convert("UTC")
    row = data.schedule(day, stop, settings["issue_minutes"]).loc[lambda table: table.issue_at.eq(stamp)]
    if row.empty:
        raise ValueError("The issue timestamp is outside the scheduled issues for this settlement day")
    row = row.reset_index(drop=True)
    cutoff = stamp - pd.Timedelta(minutes=settings["observation_delay_minutes"])
    if cutoff < row.start_at.iat[0]:
        raise ValueError("These models require an available high within the target climate day")
    weather, geo = data.observations(lake, run / "live_cache", settings, day, stop, "max", cutoff=cutoff)
    if tuple(geo.station) != tuple(settings["station_ids"]):
        raise ValueError("Live station registry differs from the training station registry")
    fields = [key for key in weather if key.partition("__")[0] in settings["station_ids"]]
    row = pd.concat([row, weather.iloc[[-1]].reset_index(drop=True)[
        [*fields, "observed_extreme", *HIGH_COLUMNS]]], axis=1)
    if row[["observed_extreme", "KNYC__temp_f"]].isna().any(axis=None):
        raise ValueError("The observation cutoff lacks a usable KNYC temperature or running high")
    row["observation_cutoff_utc"] = cutoff
    center = geo.iloc[0]
    row["solar_elevation"] = data.solar_elevation(pd.DatetimeIndex(row.issue_at), center.latitude, center.longitude)
    row = data.shared_features(row, geo, pd.read_parquet(lake / "metadata/edges.parquet"))
    row = data.add_labels(row, data.cli_labels(lake, "max"))
    if row.label_at.le(stamp).any():
        raise ValueError("The official result was already available at this issue")
    row["actual"] = np.nan
    row["label_at"] = pd.Series(pd.NaT, index=row.index, dtype="datetime64[ns, UTC]")
    row["regime"] = weather_regime(row)
    row["season"] = ("DJF", "MAM", "JJA", "SON")[(pd.Timestamp(day).month % 12) // 3]
    row["hour"] = clock_slot(row)

    window_start = stamp.floor("D")
    window_stop = window_start + pd.Timedelta(days=1)
    runs = {}
    for source in SOURCES:
        options = definitions[source].copy()
        if source == "ifs" and not hindcast:
            options["allow_hindcasts"] = False
        runs[source] = prepare_runs(lake, run / "live_cache", source, window_start, window_stop,
                                    tuple(geo.station), options)
    metadata, nwp = sources_batch(row, runs, Provider(runs, SOURCES))
    if not all(metadata[f"{source}_available"].iat[0] for source in sources):
        missing = [source for source in sources if not metadata[f"{source}_available"].iat[0]]
        raise ValueError(f"No eligible initialized NWP for {', '.join(missing)}")
    row = pd.concat([row, metadata, nwp], axis=1)

    obs, _ = observation_features(lake, row, geo, settings, retrospective=False)
    history = pd.read_parquet(run / "issue_history.parquet", filters=[("label_at", "<", stamp)])
    records = pd.concat([history, row.reindex(columns=history.columns)], ignore_index=True)
    warmed = historical_warming(records).iloc[[-1]].reset_index(drop=True)
    errors = {source: conditional_history(records, source)[-1] for source in SOURCES}
    nwp_history = {f"nwp__dis__history_{source}_{field}": errors[source][i]
                   for source in SOURCES for i, field in enumerate(("bias", "mae", "sample_days"))}
    for i, source in enumerate(SOURCES):
        for other in SOURCES[i + 1:]:
            nwp_history[f"nwp__dis__history_mae_{pair_name((source, other))}"] = errors[source][1] - errors[other][1]
    row = pd.concat([row, obs, warmed, pd.DataFrame([nwp_history])], axis=1)
    row = pd.concat([row, forward_features(row, Provider(runs, sources), 1)], axis=1)
    return row, settings


def forecast(lake, run, model, day, issue, *, hindcast=False):
    if not model.isidentifier():
        raise ValueError("Use a model name from the run's models directory")
    checkpoint = run / "models" / f"{model}.joblib"
    saved = load(checkpoint)
    if ROLES.get(saved["objective"]) != "primary" or saved.get("benchmark_variant") != "corrected":
        raise ValueError("Select a primary Latest or High gradient-boosting model")
    started = perf_counter()
    frame, settings = issue_features(lake, run, day, issue, saved["sources"], hindcast=hindcast)
    feature_ms = 1000 * (perf_counter() - started)
    started = perf_counter()
    result = calibrate(trees.predict(saved, frame, settings), frame, saved["calibration"])
    row = frame.iloc[0]
    mass = result.mass(settings)[0]
    high = row.observed_extreme
    outcomes = support(settings)
    details = {key: None if pd.isna(row[key]) else row[key] for key in ("running_high_observed_f", *HIGH_COLUMNS)}
    return dict(
        day=day, model=model, issue_at=row.issue_at, observation_cutoff_utc=row.observation_cutoff_utc,
        **details, nwp={source: dict(initialized_at=row[f"{source}_init"], available_at=row[f"{source}_release"],
                                    release_basis=row[f"{source}_basis"]) for source in saved["sources"]},
        feature_ms=feature_ms, inference_ms=1000 * (perf_counter() - started),
        p_exceed=float(mass[outcomes > high].sum()),
        pmf={int(value): float(prob) for value, prob in zip(outcomes, mass, strict=True) if prob > 0},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--hindcast", action="store_true", help="Allow retrospectively initialized IFS in replay")
    args = parser.parse_args(argv)
    result = forecast(args.lake, args.run or read_pointer(args.lake / DEFAULT_OUTPUT),
                      args.model, args.day, args.issue, hindcast=args.hindcast)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
