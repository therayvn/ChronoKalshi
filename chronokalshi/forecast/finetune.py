"""Small CPU LoRA experiment on KNYC temperature trajectories."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

from . import data
from .evaluate import archive, evaluate
from .models import Prediction
from .nwp import MODELS, future_grid
from .run import write
from .trajectories import coherent_samples


def run(root, destination, settings, checkpoint, steps, *, resolution_trial=False):
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(settings["threads"])
    target = settings["target"]
    frame, geo = data.observations(root, root / "forecast/cache", settings,
                                   settings["primary_start"], settings["primary_end"], target)
    stations = settings["station_ids"] = geo.station.tolist()
    labels = data.cli_labels(root, target)
    frame["previous_cli"] = np.nan
    frame = data.add_labels(frame, labels)
    frame["split"] = data.split_days(frame, settings, settings["primary_start"])
    train, validation = (frame.split.eq(name).to_numpy() for name in ("train", "validation"))
    predict = frame.split.isin(["validation", "test"]).to_numpy()
    frame["regimes"] = ""
    frame["season"] = "JJA"
    if settings["context_minutes"] != settings["trajectory_minutes"]:
        raise ValueError("Chronos training requires matching context and trajectory clocks")
    valid = future_grid(frame, settings["trajectory_minutes"])
    issue = frame.issue_at.array.as_unit("ns").asi8
    step = pd.Timedelta(minutes=settings["trajectory_minutes"]).value
    positions = (valid - issue[:, None] + step - 1) // step
    forecast_horizon = int(positions.max())
    context = settings["context_steps"]
    train_rows = frame.loc[train & frame.issue_at.lt(frame.loc[validation, "issue_at"].min())]
    series = train_rows.drop_duplicates("issue_at").set_index("issue_at").KNYC__temp_f.sort_index()
    series = series.reindex(pd.date_range(series.index.min(), series.index.max(),
                                         freq=f"{settings['context_minutes']}min")).to_numpy(dtype=np.float32)
    window = context + forecast_horizon + 4
    samples = [series[i:i + window].copy() for i in range(0, len(series) - window + 1, 4)
               if np.isfinite(series[i:i + window]).sum() > window * .85]
    if steps and len(samples) < 8:
        raise ValueError("Too few complete training trajectories before validation")
    destination.mkdir(parents=True, exist_ok=True)
    pipeline = Chronos2Pipeline.from_pretrained(str(checkpoint), device_map="cpu", local_files_only=True)
    started = perf_counter()
    if steps:
        fitted = pipeline.fit(samples, prediction_length=forecast_horizon, context_length=context,
            finetune_mode="lora", lora_config={"r": 4, "lora_alpha": 8, "target_modules": ["q", "v"]},
            num_steps=steps, batch_size=4, min_past=12, learning_rate=5e-5,
            output_dir=destination / "models", optim="adamw_torch", disable_tqdm=True)
    else:
        fitted = pipeline
    fit_seconds = perf_counter() - started if steps else 0.
    shape = (len(frame), context, len(stations), len(data.NODE))
    history = np.stack(frame.history).reshape(shape)[:, :, 0, 0]
    indices = np.flatnonzero(predict & np.isfinite(history[:, -1]) & (positions > 0).any(axis=1))
    centers, spreads = {}, {}
    started = perf_counter()
    for batch in np.array_split(indices, max(1, int(np.ceil(len(indices) / 32)))):
        quantiles, _ = fitted.predict_quantiles([history[i] for i in batch],
            quantile_levels=[.1, .5, .9], prediction_length=forecast_horizon, batch_size=64)
        for index, quantile in zip(batch, quantiles):
            steps_here = positions[index]
            future = steps_here > 0
            array = quantile[0].numpy()[steps_here[future] - 1]
            center, spread = np.full(valid.shape[1], np.nan), np.ones(valid.shape[1])
            center[future] = array[:, 1]
            spread[future] = np.maximum((array[:, 2] - array[:, 0]) / 2.56, .5)
            centers[index], spreads[index] = center, spread
    inference_seconds = perf_counter() - started
    draws, trajectories = coherent_samples(frame, centers, spreads, validation, predict, settings, valid)
    artifact = destination / "models/finetuned-ckpt" if steps else checkpoint
    name = f"chronos_knyc_{settings['trajectory_minutes']}min" if resolution_trial else "chronos_finetuned_lora"
    model = Prediction(name, "chronos", "trajectory", draws, predict, trajectories=trajectories)
    products = {name: {"provenance": {}} for name in (*MODELS, "stitched")}
    frame = frame.merge(data.settlement_outcomes(root, target), on="day", how="left")
    evaluate(archive(frame, [model], products, settings, destination), settings, destination)
    write(destination, "training", pd.DataFrame([dict(model=model.name, artifact=str(artifact), cpu=True,
        training_windows=len(samples) if steps else 0, train_days=frame.loc[train, "day"].nunique() if steps else 0, steps=steps,
        train_seconds=fit_seconds, batch_seconds=inference_seconds, inference_rows=len(indices))]))
    (destination / "manifest.json").write_text(json.dumps({"settings": settings, "steps": steps,
        "pretrained_checkpoint": str(checkpoint)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("config/forecast.toml"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--compare-resolution", type=int, choices=[5, 15, 60],
                        help="Run a zero-shot trajectory experiment at the chosen cadence, keeping hourly issuance")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = tomllib.loads(args.config.read_text())["experiment"]
    model_path = args.lake / "forecast/hf/hub/models--amazon--chronos-2/snapshots"
    discovered = sorted(p.parent for p in model_path.glob("*/model.safetensors"))
    checkpoint = args.checkpoint or (discovered[-1] if discovered else None)
    if checkpoint is None:
        parser.error("Supply the local Chronos-2 checkpoint with --checkpoint")
    name, steps = "finetune", args.steps
    cadence = args.compare_resolution
    if cadence:
        settings.update(context_minutes=cadence, trajectory_minutes=cadence, context_steps=1440 // cadence)
        name, steps = f"chronos_{cadence}min", 0
    elif steps < 1:
        parser.error("Supply a positive number of fine-tuning steps")
    run(args.lake, args.lake / f"forecast/{name}_{settings['target']}", settings, checkpoint, steps,
        resolution_trial=cadence is not None)


if __name__ == "__main__":
    main()
