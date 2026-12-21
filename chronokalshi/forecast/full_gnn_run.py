"""Train or replay Full GNN on ChronoKalshi's archived issuance calendar."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter
import tomllib
from types import SimpleNamespace

from filelock import FileLock
import numpy as np
import pandas as pd
import torch

from ..store import atomic
from . import data
from .full_gnn import Inputs, VARIANTS, fit, load, predict
from .full_gnn_nwp import HOUR, HistoricalForecast, Schema, SingleRuns, partitions as nwp_partitions
from .gnn_explainability import AUX, signature
from .run import write

LOG = logging.getLogger(__name__)


def provider_for(lake, schema, frame, config):
    if config["provider"] == "historical":
        return HistoricalForecast(lake, lake / "forecast/cache/full_gnn", schema,
                                  frame.issue_at.min(), frame.issue_at.max())
    if config["provider"] == "single_runs":
        provider = SingleRuns(lake, schema, publication_lags=config.get("publication_lags"),
                               max_age_hours=config.get("max_run_age_hours", 36))
        first = frame.issue_at.min() - provider.max_age_hours * HOUR
        provider.cache_key = signature(p for model in schema.models for p in
                                       nwp_partitions(lake, provider.source, model, first, frame.issue_at.max()))
        return provider
    raise ValueError("Unknown Full GNN NWP provider")


def partitions(frame, settings):
    train = frame.split.eq("train").to_numpy()
    validation = frame.split.eq("validation")
    test = frame.split.eq("test").to_numpy()
    blend = frame.loc[frame.day.ge(settings["blend_start"]), "issue_at"].min()
    calibration = (validation & frame.day.lt(settings["blend_start"]) & frame.label_at.lt(blend)).to_numpy()
    if (frame.loc[train, "day"].nunique() < settings["minimum_training_days"] or
            frame.loc[test, "day"].nunique() < settings["minimum_test_days"] or not calibration.any()):
        raise ValueError("Insufficient chronological training, calibration or test dates")
    return train, calibration, np.flatnonzero(validation.to_numpy() | test)


def context(lake, benchmark, config):
    manifest = json.loads((benchmark / "manifest.json").read_text())
    settings = dict(manifest["settings"], threads=config["threads"])
    if settings["target"] != "max":
        raise ValueError("Full GNN research requires the benchmark for the daily maximum")
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, config["training_start"],
                                   settings["end"], settings["target"])
    if geo.station.tolist() != settings["station_ids"]:
        raise ValueError("Full GNN and the benchmark must have the same station order")
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = data.add_labels(data.shared_features(frame, geo, edges), data.cli_labels(lake, settings["target"]))
    frame["split"] = data.split_days(frame, settings, config["training_start"])
    archived = pd.read_parquet(benchmark / "schedule.parquet")
    compare = ["day", "issue_at", "actual", "split"]
    pd.testing.assert_frame_equal(frame.loc[frame.split.isin(["validation", "test"]), compare].reset_index(drop=True),
                                  archived[compare].reset_index(drop=True), check_dtype=False)
    archived.index = frame.index[frame.split.isin(["validation", "test"])]
    for field in ("stage", "season", "available_regime", "regimes"):
        frame[field] = archived[field].reindex(frame.index)
    schema = Schema(tuple(geo.station), tuple(config["models"]),
                    **({"fields": tuple(config["fields"])} if "fields" in config else {}))
    provider = provider_for(lake, schema, frame, config)
    # Keep only columns used by the model or evaluation after reconstructing baseline features.
    fields = ["day", "issue_at", "start_at", "end_at", "actual", "label_at", "split", "history",
              "checkpoint", "clock_et", "minutes_left", "stage", "season", "available_regime", "regimes",
              "KNYC__wind_from_deg", "KNYC__wind_kt", "KNYC__temp_f", "retro_temp_f", *AUX]
    return frame[fields].copy(), geo, edges, provider, settings, manifest


def result_provenance(name, provider):
    return ((None, None) if name in {"full_gnn_observation_only"} else (provider.source, provider.bias))


def train_run(lake, benchmark, output, config, variants, *, resume=False, train_only=False, report_only=False):
    torch.set_num_threads(config["threads"])
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    with FileLock(output / "run.lock"):
        frame, geo, edges, provider, settings, baseline = context(lake, benchmark, config)
        metadata = dict(config=config, benchmark=str(benchmark.resolve()), settings=settings,
                        baseline="stgnn_stitched", benchmark_fingerprint=signature([
                            benchmark / "manifest.json", benchmark / "schedule.parquet"]),
                        source=provider.source, bias=provider.bias, cache_key=getattr(provider, "cache_key", None))
        config_path = output / "configuration.json"
        if config_path.exists() and json.loads(config_path.read_text()) != metadata:
            raise ValueError("Use a different output directory after changing experiment inputs or configuration")
        atomic(config_path, lambda p: p.write_text(json.dumps(metadata, indent=2), encoding="utf-8"))
        train, validation, held = partitions(frame, settings)
        LOG.info("Prepared %s training dates, %s validation/test issuances, provider %s",
                 frame.loc[train, "day"].nunique(), len(held), provider.source)
        inputs = Inputs(frame, provider, settings)
        frame.pop("history")
        ordered = [name for name in VARIANTS if name in variants]
        if "full_gnn_aggregated_matched" in ordered and "full_gnn_aggregated" in ordered:
            ordered.remove("full_gnn_aggregated_matched")
            ordered.insert(ordered.index("full_gnn_aggregated") + 1, "full_gnn_aggregated_matched")
        shared_summary = None
        for name in ordered:
            checkpoint = model_dir / f"{name}.pt"
            forecasts = output / f"{name}_forecasts.parquet"
            if report_only:
                continue
            complete = forecasts.exists() and (output / f"{name}_timing.parquet").exists()
            if name == "full_gnn":
                complete &= (output / "full_gnn_traces.parquet").exists()
            if resume and checkpoint.exists() and (train_only or complete):
                continue
            model, features, saved = fit(name, inputs, geo, edges, train, validation, held, settings, model_dir,
                                         config, resume=resume, shared_features=shared_summary)
            shared_summary = features if (name == "full_gnn_aggregated" and
                                          "full_gnn_aggregated_matched" in ordered) else None
            if not train_only:
                _forecast(name, model, features, saved, held, output, config)
            del model, features, saved
        if not train_only:
            from .full_gnn_report import report

            report(inputs, geo, benchmark, output, settings, baseline, config, lake)


def _forecast(name, model, features, saved, held, output, config):
    torch_size = config["batch_size"]
    started = perf_counter()
    q, _, mass, traces = predict(model, features, saved, held, batch_size=torch_size, trace=name == "full_gnn")
    elapsed = perf_counter() - started
    one = held[:1]
    predict(model, features, saved, one)
    started = perf_counter()
    for _ in range(20):
        predict(model, features, saved, one)
    single_ms = (perf_counter() - started) * 50
    frame, provider = features.inputs.frame, features.inputs.provider
    outcome_min = saved["settings"]["outcome_min"] - 1
    support = np.arange(outcome_min, saved["settings"]["outcome_max"] + 2, dtype=np.int16)
    selected = mass > 0
    source, bias = result_provenance(name, provider)
    forecasts = frame.iloc[held][["day", "issue_at", "split", "actual"]].copy()
    forecasts = forecasts.assign(model=name, nwp_feature_source=source, nwp_bias=bias,
                                 quantiles=list(np.sort(q, axis=-1)),
                                 pmf_outcomes=[support[x] for x in selected],
                                 pmf_probabilities=[m[x] for m, x in zip(mass, selected)])
    write(output, f"{name}_forecasts", forecasts)
    if traces:
        trace = forecasts[["day", "issue_at", "split", "nwp_bias"]].copy()
        for field, values in traces.items():
            trace[field] = list(values.reshape(len(values), -1))
        write(output, "full_gnn_traces", trace)
    training = dict(saved["training"], inference_rows=len(held), batch_seconds=elapsed,
                    single_ms=single_ms, bytes=(output / "models" / f"{name}.pt").stat().st_size)
    write(output, f"{name}_timing", pd.DataFrame([training]))
    LOG.info("Archived %s forecasts in %.1fs", name, elapsed)


def replay(lake, checkpoint, day, issue, config):
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    settings = saved["settings"]
    torch.set_num_threads(config["threads"])
    cutoff = pd.Timestamp(issue)
    if cutoff.tz is None:
        raise ValueError("Pass --issue with a timezone offset or Z")
    cutoff = cutoff.tz_convert("UTC")
    stop = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, day, stop, settings["target"],
                                   cutoff=cutoff)
    frame = frame.loc[frame.issue_at.eq(cutoff)].copy()
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = data.shared_features(frame, geo, edges)
    if frame.empty or tuple(geo.station) != tuple(saved["schema"]["stations"]):
        raise ValueError("Issue or station ordering unavailable")
    schema = Schema(**saved["schema"])
    if saved["architecture"]["mode"] == "none":
        provider = SimpleNamespace(schema=schema, source=None, bias=None)
    else:
        provider = provider_for(lake, schema, frame, config)
    inputs = Inputs(frame, provider, settings)
    model, features, saved = load(checkpoint, inputs)
    q, _, mass, _ = predict(model, features, saved, [0])
    outcomes = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 2)
    source, bias = result_provenance(saved["training"]["model"], provider)
    return dict(day=day, issue_at=cutoff.isoformat(), model=saved["training"]["model"],
                inference_source=source, inference_bias=bias, checkpoint_source=saved["source"],
                checkpoint_bias=saved["bias"], quantiles=dict(zip(settings["quantiles"], map(float, np.sort(q[0])))),
                pmf={int(k): float(v) for k, v in zip(outcomes, mass[0]) if v > 0})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("config/full_gnn.toml"))
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--day")
    parser.add_argument("--issue")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))["full_gnn"]
    if args.checkpoint:
        if not args.day or not args.issue:
            parser.error("--checkpoint requires --day and --issue")
        print(json.dumps(replay(args.lake, args.checkpoint, args.day, args.issue, config), indent=2))
    else:
        run = args.benchmark or args.lake / "forecast/extended_probabilistic_max"
        train_run(args.lake, run, args.output or args.lake / "forecast/full_gnn_max", config, args.variants,
                  resume=args.resume, train_only=args.train_only, report_only=args.report_only)


if __name__ == "__main__":
    main()

