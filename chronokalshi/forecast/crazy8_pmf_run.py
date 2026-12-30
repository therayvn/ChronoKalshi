"""Train and evaluate the four Crazy 8 probability models from the local weather lake."""

import argparse
import json
import logging
from pathlib import Path
import tomllib

from filelock import FileLock
import numpy as np
import pandas as pd
import torch

from ..store import atomic
from ..temperature import floor_argument
from . import data
from . import crazy8_pmf as pmf
from . import crazy8_pmf_data as inputs
from .ifs_run import settings_from
from .models import feature_sets

LOG = logging.getLogger(__name__)


def weather_artifacts(root, output, calendar, settings, *, midnight_only=False):
    prefix = "midnight_" if midnight_only else ""
    manifest = output / f"{prefix}weather_cache.json"
    description = {"calendar": [calendar["start"], calendar["end"]], "settings": settings,
                   "observation_version": data.observation_cache_version(settings)}
    names = ("weather.parquet", "history.npy", "nwp_nodes.npy", "daily_weather.parquet")
    paths = [output / f"{prefix}{name}" for name in names]
    if not manifest.exists() or json.loads(manifest.read_text()) != description or not all(p.exists() for p in paths):
        frame, history, nodes, diagnostics, _, _ = inputs.prepare_weather(root, output, calendar, settings,
                                                                          midnight_only=midnight_only)
        for path, table in ((paths[0], frame), (paths[3], diagnostics)):
            atomic(path, lambda file: table.to_parquet(file, index=False))
        for path, values in ((paths[1], history), (paths[2], nodes)):
            atomic(path, lambda file: np.save(file.open("wb"), values))
        atomic(manifest, lambda file: file.write_text(json.dumps(description, indent=2)))
        return frame, history, nodes
    return pd.read_parquet(paths[0]), np.load(paths[1], mmap_mode="r"), np.load(paths[2], mmap_mode="r")


def class_targets(values, support):
    rounded = pmf.integer_bin(values)
    valid = np.isfinite(rounded) & (rounded >= support[0]) & (rounded <= support[-1])
    return np.where(valid, rounded - support[0], -1).astype("int64")


def weather_folds(root, output, frame, history, nodes, calendar, training, support, feasible):
    station_order = json.loads((root / "forecast/ifs_hres_single_run_max/configuration.json").read_text())["settings"]["station_ids"]
    geo = pd.read_parquet(root / "metadata/stations.parquet")
    edges = pd.read_parquet(root / "metadata/edges.parquet")
    fields = list(dict.fromkeys(feature_sets(frame, station_order)["residual"] +
                                [column for column in frame if column.startswith("nwp_path_")]))
    x = np.ascontiguousarray(frame[fields].to_numpy(dtype="float32", na_value=np.nan, copy=True))
    x[~np.isfinite(x)] = np.nan
    aux = frame[inputs.GRAPH_AUX].to_numpy(dtype="float32")
    state = history[:, -1, :, [0, 3, 4]].transpose(1, 2, 0).copy()
    state[:, :, 0] = (state[:, :, 0] - 60.) / 20.
    state = np.concatenate([np.nan_to_num(state), np.isfinite(history[:, -1, :, :1])], axis=-1).astype("float32")
    graph = history, aux, nodes, state, geo, edges, station_order
    labels = class_targets(frame.actual, support)
    valid = (labels >= 0) & feasible[np.arange(len(frame)), labels]
    starts = [*calendar["fold_starts"], calendar["validation_start"]]
    ends = [*starts[1:], calendar["end"]]
    bank = {name: np.zeros_like(feasible, dtype="float32") for name in (pmf.XGB_PMF, pmf.GNN_PMF)}
    embedding = np.full((len(frame), 48), np.nan, dtype="float32")
    ledger = []
    for start, end in zip(starts, ends, strict=True):
        eligible = inputs.fit_before(frame, start)
        fit = np.flatnonzero(eligible & valid)
        forecast = np.flatnonzero(inputs.day_cohort(frame, start, end))
        cutoff = frame.issue_at.iloc[forecast].min()
        if frame.label_at.iloc[fit].max() >= cutoff or frame.day.iloc[fit].max() >= start:
            raise ValueError(f"Weather holdout leakage in fold {start}")
        path = output / "models" / start
        path.mkdir(parents=True, exist_ok=True)
        cache = path / "forecasts.npz"
        if cache.exists() and (path / "static_gnn.pt").exists() and (path / "xgboost.ubj").exists():
            with np.load(cache) as saved:
                present = np.isin(saved["issues"], forecast)
                existing = saved["issues"][present]
                if not np.array_equal(saved["fit"], fit):
                    raise ValueError(f"Cached issue keys differ in {start}")
                xp, gp, ep = (saved[name][present] for name in ("xgb", "gnn", "embedding"))
            extra = np.setdiff1d(forecast, existing)
            if len(extra):
                additions = pmf.replay_weather(x, graph, feasible, extra, path, fields)
                order = np.argsort(np.r_[existing, extra])
                xp, gp, ep = [np.concatenate([cached, new])[order]
                              for cached, new in zip((xp, gp, ep), additions, strict=True)]
        else:
            LOG.info("Training weather fold %s with %d issue rows", start, len(fit))
            xp, gp, ep = pmf.fit_weather(x, graph, labels, feasible, fit, forecast, training, path, fields)
            atomic(cache, lambda file: np.savez_compressed(file.open("wb"), issues=forecast, fit=fit,
                                                          xgb=xp, gnn=gp, embedding=ep))
        bank[pmf.XGB_PMF][forecast], bank[pmf.GNN_PMF][forecast], embedding[forecast] = xp, gp, ep
        ledger.append(dict(stage="weather", forecast_start=start, forecast_end=end,
                           train_first=frame.day.iloc[fit].min(), train_last=frame.day.iloc[fit].max(),
                           max_label_at=frame.label_at.iloc[fit].max(), first_issue=cutoff,
                           fit_rows=len(fit), forecast_rows=len(forecast),
                           fit_days=frame.day.iloc[fit].nunique(),
                           measurement_conflicts=int((eligible & (labels >= 0) & ~valid).sum()),
                           nwp_fit_rows=int(frame.availability_basis.iloc[fit].ne("missing").sum())))
    return bank, embedding, ledger


def run(root, output, config, phase):
    calendar, training = config["calendar"], config["training"]
    output.mkdir(parents=True, exist_ok=True)
    settings = settings_from(Path("config/ifs_forecast.toml"))[0]
    settings["ifs"]["allow_hindcasts"] = False
    settings["threads"] = training["threads"]
    support = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 2)
    configuration = dict(config=config, weather=settings, integer_support=support.tolist(),
                         observation_version=data.observation_cache_version(settings))
    torch.set_num_threads(training["threads"])
    with FileLock(output / "run.lock"):
        path = output / "training_configuration.json"
        if path.exists() and json.loads(path.read_text()) != configuration:
            raise ValueError("Use a fresh output directory when changing the training configuration")
        atomic(path, lambda file: file.write_text(json.dumps(configuration, indent=2)))
        frame, history, nodes = weather_artifacts(root, output, calendar, settings)
        if phase == "prepare":
            return
        if phase == "all":
            midnight, midnight_history, midnight_nodes = weather_artifacts(root, output, calendar, settings,
                                                                            midnight_only=True)
            frame = pd.concat([frame, midnight], ignore_index=True)
            history = np.concatenate([history, midnight_history])
            nodes = np.concatenate([nodes, midnight_nodes])
        slack = settings["measurement_slack_f"]
        feasible = pmf.feasible_grid(support, floor_argument(frame, "max", slack), slack)
        bank, embedding, ledger = weather_folds(root, output, frame, history, nodes, calendar, training, support, feasible)
        if phase == "all":
            from .crazy8_pmf_experiment import finish

            finish(root, output, frame, support, feasible, bank, embedding, ledger, calendar, training)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/crazy8_pmf.toml"))
    parser.add_argument("--phase", choices=["prepare", "weather", "all"], default="all")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.lake, args.output or args.lake / "forecast/crazy8_pmf", tomllib.loads(args.config.read_text()), args.phase)


if __name__ == "__main__":
    main()
