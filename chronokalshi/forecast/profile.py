"""Measure CPU fit and inference costs on the matched feature cohort."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np

from . import data, nwp
from .models import tree_models
from .neural import neural_models
from .run import write


def shap_interactions(frame, artifact, directory):
    from joblib import load
    from xgboost import DMatrix

    fitted = load(artifact)
    columns = fitted["features"]
    details = []
    test = frame.loc[frame.split.eq("test") & frame.nwp__stitched_point.notna()]
    if test.empty:
        return
    groups = np.array([column.split("__")[0] if "__" in column else "calendar_running"
                       for column in columns])
    names = np.unique(groups)
    for stage, rows in test.groupby("stage"):
        sample = rows.iloc[np.linspace(0, len(rows) - 1, min(8, len(rows)), dtype=int)]
        matrix = DMatrix(sample[columns].astype("float32"))
        pairs = fitted["point"].get_booster().predict(matrix, pred_interactions=True)
        strength = np.abs(pairs[:, :-1, :-1]).mean(axis=0)
        for j, left in enumerate(names):
            for right in names[j:]:
                interaction = strength[np.ix_(groups == left, groups == right)]
                if left == right:
                    interaction = np.where(np.eye(len(interaction), dtype=bool), 0., interaction)
                details.append(dict(model=artifact.stem, stage=stage, first_group=left, second_group=right,
                                    mean_abs_interaction=float(interaction.sum()), forecasts=len(sample)))
    write(directory, "shap_interactions", pd.DataFrame(details))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/forecast/primary_max"))
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--interactions-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = json.loads((args.run / "manifest.json").read_text())["settings"]
    start, end = settings["primary_start"], settings["primary_end"]
    t0 = perf_counter()
    frame, geo = data.observations(args.lake, args.lake / "forecast/cache", settings, start, end, settings["target"])
    edges = pd.read_parquet(args.lake / "metadata/edges.parquet")
    frame = data.shared_features(frame, geo, edges)
    frame = data.add_labels(frame, data.cli_labels(args.lake, settings["target"]))
    frame["split"] = data.split_days(frame, settings, start)
    train = frame.split.eq("train").to_numpy()
    validation = frame.split.eq("validation").to_numpy()
    predict = frame.split.isin(["validation", "test"]).to_numpy()
    products = nwp.select(frame, nwp.initialized_rows(args.lake), settings["station_ids"], settings, settings["target"])
    frame = nwp.features(frame, products, settings, settings["target"])
    features_elapsed = perf_counter() - t0
    shap_interactions(frame, args.run / "models/xgboost_full_matched.joblib", args.run)
    if args.interactions_only:
        return
    path = args.run / "cpu_profile_models"
    path.mkdir(exist_ok=True)
    trees, _ = tree_models(frame, train, validation, predict, settings, path,
                           designs=["knyc", "network", "full"], attribution=False)
    neural, *_ = neural_models(frame, products, geo, edges, train, validation, predict,
                               settings, path, observation_only=True)
    snapshots = [dict(model=p.name, family=p.family, **p.details) for p in [*trees, *neural]
                 if p.kind == "quantile"]
    write(args.run, "cpu_profile", pd.DataFrame(snapshots).assign(
        cached_feature_seconds=features_elapsed, feature_rows=len(frame), threads=settings["threads"]))


if __name__ == "__main__":
    main()
