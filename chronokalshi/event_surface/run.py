"""Build the minute replay and execute the covariance study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from ..conviction.weather import time
from ..mioe import HORIZONS
from ..mioe.data import save
from .data import build, export_changes
from .evaluation import (conditional_surface, daily_covariances, evaluate_predictions, signs,
                         walk_forward)
from .models import fit_predict
from .portfolio import backtest, complete_sets
from .sample import Sample, day_sample, outer


TABLES = ("scores", "signs", "hedges", "clock_covariance", "volatility", "pair_surface",
          "drivers", "sensitivities", "trades", "coverage", "folds")


def coverage(sample, horizon):
    frame = sample.features[["day", "coverage", "quote_coverage", "expected_minutes",
                             "observed", "nwp_release", "c8_mean_gap", "compatible"]].copy()
    for key in ("expected_minutes", "observed", "nwp_release", "c8_mean_gap"):
        frame[key] = frame[key].notna()
    frame["coherent_move"] = np.isfinite(sample.move).all(axis=1)
    frame["raw_move"] = np.isfinite(sample.raw_move).mean(axis=1)
    frame["midpoint_move"] = np.isfinite(sample.midpoint_move).mean(axis=1)
    return frame.groupby("day").mean().reset_index().assign(horizon=horizon)


def examples(sample, forecast, clock_cov):
    realized = clock_cov.query("series == 'Realized' and i < j").sort_values(["day", "i", "j", "band"]).copy()
    groups = realized.groupby(["day", "i", "j"])
    realized["previous"] = groups.rho.shift()
    gap = realized.band - groups.band.shift()
    candidates = realized.loc[(gap == 1) & (signs(realized.rho) * signs(realized.previous) == -1)].copy()
    candidates["shift"] = (candidates.rho - candidates.previous).abs()
    selected = candidates.sort_values("shift", ascending=False).drop_duplicates("day").head(8)
    rows = []
    for day in selected.day:
        eligible = sample.features.day.eq(day).to_numpy()
        f = sample.features.loc[eligible]
        for name, matrices in {"EWMA": forecast[eligible], "Move cross-product": outer(sample.move[eligible])}.items():
            for i, j in np.ndindex(matrices.shape[1:]):
                rows.append(pd.DataFrame(dict(
                    day=day, at=f["at"], hour=f.hour, series=name,
                    i=i, j=j, cov=matrices[:, i, j], observed=f.observed, nwp_release=f.nwp_release,
                )))
    return selected, pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def study_horizon(args, settings, events, horizon):
    output = args.output
    target = output / str(horizon)
    target.mkdir(parents=True, exist_ok=True)
    paths = [(output / "minutes" / f"{day}.parquet",
              args.dataset / "days" / f"{day}.weather.parquet") for day in events.day]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sample = Sample.combine(pool.map(
            lambda paths: day_sample(*paths, horizon, stride=args.stride,
                                     min_coverage=args.coverage), paths))
    print(f"{horizon}m: loaded {len(sample.p):,} origins", flush=True)
    calendar = settings["calendar"]
    full_predictions = {}
    valid_test = np.zeros(len(sample.p), dtype=bool)
    fold_rows = []
    for train, test, dates in walk_forward(sample.features.day, args.first_test or calendar["validation_start"],
                                          calendar["end"], calendar["fold_days"], calendar["embargo_days"]):
        days = sample.features.day[train].nunique()
        if days < settings["model"]["min_train_days"] or not test.any():
            continue
        testing = sample.subset(test)
        training = sample.subset(train)
        forecasts = fit_predict(training, testing, settings["model"]["seed"], use_ml=not args.no_ml)
        for name, forecast in forecasts.items():
            if name not in full_predictions:
                n = sample.p.shape[1]
                full_predictions[name] = np.full((len(sample.p), n, n), np.nan, dtype="float32")
            full_predictions[name][test] = forecast
        valid_test |= test
        cutoff, start, stop = dates
        fold_rows.append(dict(horizon=horizon, train_cutoff=cutoff, test_start=start, test_end=stop,
                              train_days=days, test_days=testing.features.day.nunique(),
                              train_c8_days=training.features.loc[training.features.c8_mean_gap.notna(),
                                                                 "day"].nunique(),
                              test_c8_days=testing.features.loc[testing.features.c8_mean_gap.notna(),
                                                                "day"].nunique()))
        print(f"{horizon}m: scored {start} to {stop} using {days} earlier days", flush=True)
    if not valid_test.any():
        raise ValueError("No walk-forward folds. Check the calendar and minimum training days.")
    test = sample.subset(valid_test)
    forecasts = {name: value[valid_test].astype(float) for name, value in full_predictions.items()}
    del sample, full_predictions
    scores, sign_scores, hedges = evaluate_predictions(test, forecasts, horizon)
    clock_cov = daily_covariances(test, forecasts, horizon)
    vol, pairs, drivers, greeks = conditional_surface(test, horizon, forecasts["EWMA"])
    trades = backtest(test, forecasts, horizon, settings["execution"], settings["model"]["seed"])
    for name, table in zip(TABLES, (scores, sign_scores, hedges, clock_cov, vol, pairs, drivers, greeks, trades,
                                    coverage(test, horizon), pd.DataFrame(fold_rows)), strict=True):
        save(table, target / f"{name}.parquet")
    if horizon == 30:
        selected, frames = examples(test, forecasts["EWMA"], clock_cov)
        save(selected, target / "examples.parquet")
        save(frames, target / "animation.parquet")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", type=Path, default=Path("data/conviction/dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/event_surface"))
    parser.add_argument("--config", type=Path, default=Path("config/mioe.toml"))
    parser.add_argument("--first-test", help="Override the first out-of-sample date")
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--stride", type=int, choices=(5, 10, 15, 30, 60), default=15)
    parser.add_argument("--coverage", type=float, default=2/3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse completed horizon studies")
    parser.add_argument("--rebuild-minutes", action="store_true")
    parser.add_argument("--no-ml", action="store_true", help="Run the non-ML models only")
    parser.add_argument("--skip-baskets", action="store_true", help="Skip the independent complete-set scan")
    parser.add_argument("--changes-only", action="store_true", help="Export horizon labels without fitting models")
    args = parser.parse_args(argv)
    if not (0 < args.coverage <= 1) or args.workers < 1:
        parser.error("Coverage must be in (0, 1] and workers must be positive")
    with args.config.open("rb") as handle:
        settings = tomllib.load(handle)
    calendar = settings["calendar"]
    events = pd.read_parquet(args.dataset / "events.parquet").sort_values("day")
    events = events.loc[events.day.between(calendar["start"], calendar["end"])].copy()
    if events.empty or events.buckets.nunique() != 1:
        raise ValueError("The study requires a nonempty archive with a common partition width")
    for col in ("trading_close", "settled_at"):
        events[col] = time(events[col])
    build(args.root, args.dataset, args.output, settings, events, workers=args.workers,
          rebuild=args.rebuild_minutes)
    save(events, args.output / "events.parquet")
    if args.changes_only:
        export_changes(args.output, events.day, stride=args.stride, min_coverage=args.coverage,
                       workers=args.workers, rebuild=not args.resume)
        return
    for horizon in dict.fromkeys(args.horizons):
        target = args.output / str(horizon)
        needed = [f"{table}.parquet" for table in TABLES]
        if horizon == 30:
            needed += ["examples.parquet", "animation.parquet"]
        if not (args.resume and all((target / name).exists() for name in needed)):
            study_horizon(args, settings, events, horizon)
    if not args.skip_baskets:
        export_changes(args.output, events.day, stride=args.stride, min_coverage=args.coverage,
                       workers=args.workers, rebuild=not args.resume)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            baskets = pool.map(lambda day: complete_sets(args.output / "minutes" / f"{day}.parquet",
                                                         settings["execution"]), events.day)
            save(pd.DataFrame(baskets), args.output / "complete_sets.parquet")


if __name__ == "__main__":
    main()
