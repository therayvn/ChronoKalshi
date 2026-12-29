"""Rebuild evaluation outputs from completed archives and saved score rows."""

import argparse
import json
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from ..store import atomic
from ..features import read_files
from . import data, nwp
from .evaluate import evaluate
from .run import write


def replay(directory, lake, settings, *, recover=False, metadata_only=False):
    if not metadata_only:
        scores = pd.read_parquet(directory / "scores.parquet")
        evaluate(scores, settings, directory)
    if not recover:
        return
    target = settings["target"]
    suite = directory.name.rsplit("_", 1)[0]
    start = settings["primary_start"] if suite == "primary" else settings["start"]
    end = settings["primary_end"] if suite == "primary" else settings["end"]
    labels = data.cli_labels(lake, target)
    frame = data.schedule(start, end, settings["issue_minutes"]).merge(labels, on="day", how="left")
    frame["split"] = data.split_days(frame, settings, start)
    labels_by_split = frame.groupby("split").agg(rows=("day", "size"), dates=("day", "nunique"),
        labels=("actual", "count"), first_day=("day", "min"), last_day=("day", "max")).reset_index()
    write(directory, "splits", labels_by_split)
    station_table = pd.read_parquet(lake / "metadata/stations.parquet")
    settings["station_ids"] = station_table.sort_values("station", key=lambda s: s.where(s.ne("KNYC"), "")).station.tolist()
    settlement = data.settlement_outcomes(lake, target)
    write(directory, "settlement_reconciliation", labels.merge(settlement, on="day", how="left"))
    schedule = pd.read_parquet(directory / "schedule.parquet")
    if "settlement_f" not in schedule:
        write(directory, "schedule", schedule.merge(settlement, on="day", how="left", validate="many_to_one"))
    training_file = directory / "training.parquet"
    old_training = pd.read_parquet(training_file) if training_file.exists() else pd.DataFrame()
    if old_training.empty or "available_test_predictions" in old_training:
        train = frame.loc[frame.split.eq("train")].reset_index(drop=True)
        native = nwp.select(train, nwp.initialized_rows(lake), settings["station_ids"], settings, target)
        eligible_nwp = train.index.isin(native["stitched"]["deterministic"])
        cache_name = data.observation_cache_version(settings)
        cache = lake / "forecast/cache"
        files = [*(cache / cache_name).glob("*.parquet"),
                 *(cache / data.observation_cache_version(settings, version=5)).glob("*.parquet")]
        temperatures = read_files((path for path in files if path.stem[:10] < settings["validation_start"]),
                                  ["day", "issue_at", "KNYC__temp_f"]).drop_duplicates(["day", "issue_at"])
        eligible_obs = train.merge(temperatures, on=["day", "issue_at"], how="left").KNYC__temp_f.notna().to_numpy()
        availability = pd.read_parquet(directory / "availability.parquet")
        model_counts = availability.groupby(["model", "family", "distribution_kind", "diagnostic"],
            as_index=False).available.sum().rename(columns={"available": "available_test_predictions",
                                                           "distribution_kind": "distribution"})
        folds = pd.read_parquet(directory / "mos_folds.parquet")
        recovered = []
        for row in model_counts.to_dict(orient="records"):
            name = row["model"]
            base = name.removesuffix("_residual_calibrated").removesuffix("_point")
            artifact = next((directory / "models" / f"{base}{suffix}" for suffix in (".joblib", ".pt", ".json")
                             if (directory / "models" / f"{base}{suffix}").exists()), None)
            row["available_predictions"] = row["available_test_predictions"]
            row["reason"] = None if row["available_predictions"] else "no_eligible_test_forecasts"
            if artifact is not None:
                conditioned = any(word in name for word in ("_nwp", "_full", "_residual_matched",
                                                            "_residual_extended", "stgnn_residual"))
                selected = eligible_nwp if conditioned else eligible_obs
                row.update(artifact=str(artifact), bytes=artifact.stat().st_size,
                           train_days=train.loc[selected, "day"].nunique(), train_rows=int(selected.sum()))
                if name.startswith("chronos"):
                    row["train_days"] = np.nan if "xgboost" not in name else len(train.day.unique())
                    row["train_rows"] = np.nan
                if name == "mos_stgnn" and len(folds):
                    row["train_days"] = int(folds.fold.ne("frozen").sum())
                    row["train_rows"] = int(folds.loc[folds.fold.ne("frozen"), "predictions"].sum())
            recovered.append(row)
        write(directory, "training", pd.DataFrame(recovered))
    archive_paths = sorted(directory.glob("archive/*/*/forecasts.parquet"))
    if suite == "primary":
        for work in archive_paths:
            partitions = pd.read_parquet(work)
            if "settlement_f" not in partitions:
                partitions = partitions.merge(settlement, on="day", how="left", validate="many_to_one")
                atomic(work, lambda path: partitions.to_parquet(path, index=False, compression="zstd"))
    if not (directory / "manifest.json").exists():
        meta = directory / "run_metadata.json"
        record = json.loads(meta.read_text()) if meta.exists() else dict(
            settings=settings, suite=suite, start=start, end=end, target=target,
            feature_seconds=None, elapsed_seconds=None, models=len({p.parent.parent for p in archive_paths}),
            source="NWS CLINYC", version="0.2.0", recovered_metadata=True)
        atomic(directory / "manifest.json", lambda path: path.write_text(json.dumps(record, indent=2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/forecast.toml"))
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    settings = tomllib.loads(args.config.read_text())["experiment"]
    settings["target"] = args.directory.name.rsplit("_", 1)[-1]
    replay(args.directory, args.lake, settings, recover=args.recover or args.metadata_only,
           metadata_only=args.metadata_only)


if __name__ == "__main__":
    main()
