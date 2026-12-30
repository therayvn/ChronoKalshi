"""Point-in-time inputs and expanding-window backbone predictions."""

import argparse
import json
import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from filelock import FileLock

from ..forecast import remaining_upside_trees as trees
from ..forecast.artifacts import signature, write
from ..forecast.extended_metrics import KEY
from ..forecast.remaining_upside import calibrate, fit_calibration
from ..forecast.remaining_upside_features import tree_columns
from ..forecast.remaining_upside_run import partitions, read_pointer
from ..forecast.settlement_prices import archived_market, price_snapshots
from ..forecast.settlement_scores import support
from ..temperature import HIGH_COLUMNS

LOG = logging.getLogger(__name__)
BACKBONES = ("lightgbm", "xgboost")
SOURCES = ("hrrr",)
MIN_HISTORY = 180
BASE_CALIBRATION_DAYS = 30
FOLD_DAYS = 90


class FundamentalDistributionProvider(Protocol):
    """Return issue-keyed official-temperature PMFs on the supplied integer grid."""

    def predictions(self, backbone: str) -> pd.DataFrame: ...


def history_before(rows, first_issue, first_day):
    """Admit complete climate-date groups only after all their labels have arrived."""
    last_label = rows.groupby("day").label_at.transform("max")
    return rows.day.lt(first_day) & last_label.lt(first_issue)


def expanding_folds(rows, test_start):
    days = np.sort(rows.loc[rows.day.lt(test_start), "day"].unique())
    for start in range(MIN_HISTORY, len(days), FOLD_DAYS):
        first_day = days[start]
        validation = rows.day.isin(days[start:start + FOLD_DAYS])
        first_issue = rows.loc[validation, "issue_at"].min()
        available = rows.loc[history_before(rows, first_issue, first_day)]
        calibration_days = np.sort(available.day.unique())[-BASE_CALIBRATION_DAYS:]
        calibration = available.loc[available.day.isin(calibration_days)]
        train = available.loc[history_before(available, calibration.issue_at.min(), calibration_days[0])]
        yield train.index.to_numpy(), calibration.index.to_numpy(), rows.index[validation].to_numpy()


def meta_partitions(rows, test_start):
    """Freeze head, calibration and selection windows before observing test outcomes."""
    days = np.sort(rows.loc[rows.day.lt(test_start), "day"].unique())
    if len(days) < 120:
        raise ValueError("At least 120 eligible out-of-fold climate dates are required")
    boundaries = [days[0], days[int(.55 * len(days))], days[int(.77 * len(days))], test_start]
    parts = {}
    for phase, first, last in zip(("head", "calibration", "selection"), boundaries, boundaries[1:]):
        next_issue = rows.loc[rows.day.ge(last), "issue_at"].min()
        parts[phase] = (rows.day.ge(first) & history_before(rows, next_issue, last)).to_numpy()
    parts["test"] = rows.day.ge(test_start).to_numpy()
    return parts


def load_snapshot(lake, *, training=False):
    run = read_pointer(lake / "forecast/running_high")
    manifest = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    audit = Path(manifest["benchmark"]) / "point_in_time_audit.parquet"
    if not pd.read_parquet(audit).violations.eq(0).all():
        raise ValueError("The source feature snapshot failed its point-in-time audit")
    path = run / "prepared.parquet"
    schema = pq.ParquetFile(path).schema_arrow.names
    # IFS-dependent and retrospective diagnostic columns never enter either estimator.
    columns = [name for name in schema if not name.startswith(("nwp__ifs__", "nwp__dis__"))]
    if not training:
        from .features import input_columns

        columns = list(dict.fromkeys([*input_columns(schema), *KEY, *HIGH_COLUMNS, "actual", "label_at",
                                      "start_at", "end_at", "observation_cutoff_utc", "peak_timing",
                                      "observed_peak_at", "hrrr_basis", "nbm_basis"]))
    rows = pd.read_parquet(path, columns=columns, filters=[("use_hrrr", "==", True)])
    rows = rows.sort_values(KEY).reset_index(drop=True)
    checks = {
        "duplicate issue": rows.duplicated(KEY),
        "invalid CLINYC label": rows.label_at.isna() | rows.label_at.lt(rows.end_at) |
        rows.issue_at.gt(rows.end_at) | rows.issue_at.lt(rows.start_at) | rows.issue_at.ge(rows.label_at) |
        rows.actual.isna() | rows.actual.ne(np.rint(rows.actual)),
        "future observation": rows.observation_cutoff_utc.gt(rows.issue_at) |
        rows[HIGH_COLUMNS[-1]].gt(rows.observation_cutoff_utc),
    }
    if training:
        for source in ("hrrr", "nbm"):
            checks[source] = rows[f"{source}_release"].isna() | rows[f"{source}_release"].gt(rows.issue_at)
            checks[source] |= rows[f"{source}_basis"].eq("retrospective")
    for label, violations in checks.items():
        if violations.any():
            raise ValueError(f"{label}: {violations.sum()} issues failed provenance checks")
    if rows.groupby("day").actual.nunique().ne(1).any():
        raise ValueError("A climate date has multiple official labels")
    settings = manifest["settings"]
    grid = support(settings)
    if not rows.actual.between(grid[0], grid[-1]).all():
        raise ValueError("Official outcome is outside the settlement support")
    return run, rows, settings, audit


def _predict(engine, rows, settings, train, calibration_rows, validation, data):
    columns = data.iloc[train].nunique(dropna=False).loc[lambda counts: counts.gt(1)].index
    x = data[columns]
    model = trees.fit(engine, "high", "hurdle", x.iloc[train], rows.iloc[train], SOURCES, settings)
    held_out = rows.iloc[calibration_rows]
    correction = fit_calibration(trees.predict(model, held_out, settings, x=x.iloc[calibration_rows]),
                                 held_out, settings["seed"])
    cohort = rows.iloc[validation]
    forecast = calibrate(trees.predict(model, cohort, settings, x=x.iloc[validation]), cohort, correction)
    quantiles = forecast.draws[np.arange(len(cohort))[:, None],
        (forecast.weights.cumsum(axis=1)[:, :, None] < np.array(settings["quantiles"])).sum(axis=1)]
    return cohort[KEY].assign(pmf=list(forecast.mass(settings).astype("float32")),
                              quantiles=list(quantiles.astype("float32")))


def _provenance(part, rows, train, calibration_rows, validation, source):
    cutoff = rows.label_at.iloc[np.r_[train, calibration_rows]].max()
    final_fit_day = rows.day.iloc[np.r_[train, calibration_rows]].max()
    first_issue = rows.issue_at.iloc[validation].min()
    if not (cutoff < first_issue and final_fit_day < rows.day.iloc[validation].min()):
        raise ValueError("Backbone fit crosses a held-out boundary")
    return part.assign(last_fit_label=cutoff, last_fit_day=final_fit_day, source=source,
                       fit_days=rows.day.iloc[train].nunique(), calibration_days=rows.day.iloc[calibration_rows].nunique())


class ExpandingBackboneCache:
    def __init__(self, root):
        self.root = root

    def predictions(self, backbone):
        frame = pd.read_parquet(self.root / f"{backbone}.parquet")
        if (frame.duplicated(KEY).any() or not frame.last_fit_label.lt(frame.issue_at).all()
                or not frame.last_fit_day.lt(frame.day).all()
                or frame.groupby("day").source.nunique().ne(1).any()):
            raise ValueError(f"Ineligible backbone predictions: {backbone}")
        return frame


def prepare_backbones(lake, output):
    run, rows, settings, audit = load_snapshot(lake, training=True)
    sources = [run / "prepared.parquet", run / "configuration.json", audit, Path(__file__),
               Path(trees.__file__), Path(__file__).parents[1] / "forecast/remaining_upside_run.py"]
    for engine in BACKBONES:
        name = f"hrrr_{engine}_high_hurdle"
        sources.extend((run / "predictions" / f"{name}.parquet", run / "predictions" / f"{name}.json"))
    root = output / "backbones" / signature(sources)
    root.mkdir(parents=True, exist_ok=True)
    columns = tree_columns(rows, settings["station_ids"], SOURCES)
    data = rows[columns].astype("float32")
    folds = list(expanding_folds(rows, settings["test_start"]))
    production = partitions(rows)
    with FileLock(root / "workflow.lock"):
        for engine in BACKBONES:
            if (root / f"{engine}.parquet").is_file():
                continue
            parts = []
            for fold, (train, cal, valid) in enumerate(folds, 1):
                tag = f"{engine}_fold_{fold}"
                path = root / f"{tag}.parquet"
                if path.is_file():
                    parts.append(pd.read_parquet(path))
                    continue
                LOG.info("%s fold %d/%d, %s to %s", engine, fold, len(folds),
                         rows.day.iloc[valid].min(), rows.day.iloc[valid].max())
                part = _provenance(_predict(engine, rows, settings, train, cal, valid, data),
                                   rows, train, cal, valid, f"expanding fold {fold}")
                write(root, tag, part)
                parts.append(part)
            train, _, cal, test = production
            path = run / "predictions" / f"hrrr_{engine}_high_hurdle"
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if (meta["configuration"], meta["architecture"], meta["objective"], meta["method"],
                meta["variant"], meta["calibrated"]) != ("HRRR", engine, "high", "hurdle", "corrected", True):
                raise ValueError(f"Unexpected held-out cache provenance: {path}")
            cached = pd.read_parquet(path.with_suffix(".parquet"), columns=[*KEY, "pmf"])
            pd.testing.assert_frame_equal(rows.iloc[test][KEY].reset_index(drop=True), cached[KEY])
            parts.append(_provenance(cached, rows, train, cal, test, "production held-out cache"))
            write(root, engine, pd.concat(parts, ignore_index=True))
    return ExpandingBackboneCache(root)


def market_inputs(lake, rows, grid):
    events, contracts, prices = archived_market(lake)
    audit, listings, group, winner, quoted, _ = price_snapshots(rows, events, contracts, prices, grid)
    aligned = audit.market_window & audit.actual.eq(rows.actual) & (winner >= 0)
    archive = lake / "forecast/kalshi_market_evaluation/hourly_contract_prices.parquet"
    quote_fields = ["yes_bid_close", "yes_ask_close", "quote_age"]
    quote = pd.read_parquet(archive, columns=[*KEY, "ticker", "source", "candle_end_at", *quote_fields])
    quote = quote.loc[quote.source.eq("midpoint") & quote.candle_end_at.le(quote.issue_at)
                      & quote.quote_age.between(0, 60)].set_index([*KEY, "ticker"])
    return aligned.to_numpy(), listings, group, winner, quoted, audit, quote[quote_fields]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(prepare_backbones(args.lake, args.output or args.lake / "forecast/ordinal_bucket_valuation").root)
