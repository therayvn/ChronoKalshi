"""Measure CPU fit and inference costs on the matched feature cohort."""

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


def main(argv=None):
    raise SystemExit("This forecast workflow is retired. See docs/running_high.md for training and replay.")


if __name__ == "__main__":
    main()
