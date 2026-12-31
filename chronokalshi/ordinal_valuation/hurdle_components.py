"""Out-of-fold conditional PMFs for training the experimental hurdle booster."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from ..forecast import remaining_upside_trees as trees
from ..forecast.artifacts import signature, write
from ..forecast.extended_metrics import KEY
from ..forecast.remaining_upside_features import tree_columns
from .data import BACKBONES, SOURCES, expanding_folds, load_snapshot
from .hurdle_joint import HurdleComponents

LOG = logging.getLogger(__name__)
OUTPUT = Path("forecast/ordinal_hurdle_joint")


def prepare(lake, output, snapshot=None):
    source, rows, settings, audit = snapshot if snapshot is not None else load_snapshot(lake, training=True)
    dependencies = [source / "prepared.parquet", source / "configuration.json", audit, Path(__file__),
                    Path(__file__).with_name("data.py"), Path(__file__).with_name("hurdle_joint.py"),
                    Path(trees.__file__)]
    root = output / "components" / signature(dependencies)
    root.mkdir(parents=True, exist_ok=True)
    data = rows[tree_columns(rows, settings["station_ids"], SOURCES)].astype("float32")
    folds = list(expanding_folds(rows, settings["test_start"]))
    with FileLock(root / "workflow.lock"):
        for engine in BACKBONES:
            if (root / f"{engine}.parquet").is_file():
                continue
            saved = []
            for i, (train, _, valid) in enumerate(folds, start=1):
                name = f"{engine}_fold_{i}"
                path = root / f"{name}.parquet"
                if path.is_file():
                    saved.append(pd.read_parquet(path))
                    continue
                LOG.info("Fitting %s conditional components for fold %d/%d", engine, i, len(folds))
                cohort = rows.iloc[valid]
                last_label = rows.label_at.iloc[train].max()
                last_day = rows.day.iloc[train].max()
                if not (last_label < cohort.issue_at.min() and last_day < cohort.day.min()):
                    raise ValueError("Hurdle component fit crosses a climate-date boundary")
                columns = data.iloc[train].nunique(dropna=False).loc[lambda counts: counts.gt(1)].index
                fitted = trees.fit(engine, "high", "hurdle", data.iloc[train][columns], rows.iloc[train], SOURCES, settings)
                components = HurdleComponents.predict(fitted, cohort, settings)
                low, high = components.mass(settings)
                table = cohort[KEY].assign(last_fit_label=last_label, last_fit_day=last_day, fold=i,
                                           low=list(low.astype("float32")), high=list(high.astype("float32")),
                                           margin=components.margin)
                write(root, name, table)
                saved.append(table)
            write(root, engine, pd.concat(saved, ignore_index=True))
    return root


def aligned_components(root, engine, rows):
    data = pd.read_parquet(root / f"{engine}.parquet")
    if (data.duplicated(KEY).any() or not data.last_fit_label.lt(data.issue_at).all()
            or not data.last_fit_day.lt(data.day).all() or not data.groupby("day").fold.nunique().eq(1).all()):
        raise ValueError(f"Invalid out-of-fold hurdle components for {engine}")
    index = pd.MultiIndex.from_frame(rows[KEY]).get_indexer(pd.MultiIndex.from_frame(data[KEY]))
    low, high = np.stack(data.low), np.stack(data.high)
    if ((index < 0).any() or not np.isfinite(data.margin).all()
            or not all(np.isfinite(mass).all() and (mass >= 0).all() and np.allclose(mass.sum(axis=1), 1., atol=2e-6)
                       for mass in (low, high))):
        raise ValueError(f"Hurdle components differ from the audited weather snapshot for {engine}")
    return index, low, high, data.margin.to_numpy()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(prepare(Path("data"), Path("data") / OUTPUT).resolve())
