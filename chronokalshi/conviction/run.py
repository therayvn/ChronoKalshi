"""Reproducible build, holdout, and expanding-window commands."""

import argparse
from dataclasses import replace
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import tomllib

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import HORIZONS
from .backtest import Replay, scenario_factory
from .controller import Strategy
from .conviction import ConvictionWeights, regime, validation_prior
from .dataset import KEY, build, refresh_weather
from .evaluation import (aggregate_markouts, attribution, energy_check, financial, forecast_summary,
                         forecast_tables, paired_intervals)
from .execution import Execution
from .models import Calibration, Consensus, Markout, Residual
from .neural import GRU, input_fields
from .portfolio import Limits


def load_settings(path):
    return tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(cfg):
    data = {"data": {k: v for k, v in cfg["data"].items()
                     if k not in {"start", "validation_start", "test_start", "end"}},
            "latency_seconds": cfg["execution"]["latency_seconds"]}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def splits(events, cfg):
    data = cfg["data"]
    start, val, test, end = (data[k] for k in ("start", "validation_start", "test_start", "end"))
    if not start < val < test <= end:
        raise ValueError("Expected start < validation_start < test_start <= end")
    table = events.loc[events.day.between(start, end)].copy()
    if table.day.duplicated().any():
        raise ValueError("A settlement date must belong to exactly one fold")
    table["split"] = np.select([table.day.lt(val), table.day.lt(test)], ["train", "validation"], default="test")
    # Delayed resolutions may cross boundaries. Availability, not just nominal date, purges them.
    settled = pd.to_datetime(table.settled_at, utc=True)
    boundary = lambda day: pd.Timestamp(day, tz="America/New_York").tz_convert("UTC")
    eligible = ~((table.split.eq("train") & settled.ge(boundary(val)))
                 | (table.split.eq("validation") & settled.ge(boundary(test))))
    table.loc[~eligible, "split"] = "purged"
    return table


def load_day(dataset, row, targets=True):
    prefix = Path(dataset) / "days" / row.day
    market = pd.read_parquet(prefix.with_suffix(".market.parquet"))
    weather = pd.read_parquet(prefix.with_suffix(".weather.parquet"))
    frame = market.merge(weather, on="decision_at", how="left", validate="many_to_one")
    if "wx_KNYC_minute_trend_30" in frame:
        frame["wx_price_vs_heating"] = frame.history_change_30 * frame.wx_KNYC_minute_trend_30
    if targets:
        y = pd.read_parquet(prefix.with_suffix(".targets.parquet"))
        if not frame[KEY].equals(y[KEY]):
            raise ValueError(f"Targets are misaligned on {row.day}")
        frame = pd.concat([frame, y.drop(columns=[*KEY, "bucket"])], axis=1)
        frame["actual"] = row.actual
    return frame


def feature_view(frame):
    targets = {"win", "actual"} | {f"{name}_{h}" for h in HORIZONS
                                   for name in ("price", "markout", "spread", "volatility", "volume_15")}
    return frame.drop(columns=sorted(targets & set(frame)))


class Writer:
    def __init__(self, path):
        self.path, self.sink = path, None

    def append(self, frame):
        if frame.empty:
            return
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.sink is None:
            self.sink = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        self.sink.write_table(table.cast(self.sink.schema))

    def close(self):
        if self.sink is not None:
            self.sink.close()


def registries(cfg):
    lim = Limits(**{k: v for k, v in cfg["portfolio"].items() if k not in {"initial_cash", "contract_limits"}})
    execution = Execution.configurations(cfg["execution"])
    optional = dict(contract_limits=cfg["portfolio"].get("contract_limits", {}),
                    conviction_weights=ConvictionWeights(**cfg.get("conviction", {})))
    requested = cfg["experiment"].get("executions", ["bid_ask", "frictionless", "liquidity", "stress", "trade_proxy"])
    strategies = [
        Strategy("no_trade", mode="cash"),
        Strategy("static_consensus", "consensus"),
        Strategy("static_calibration", "calibration"),
        Strategy("static_fundamental", "residual_full"),
        Strategy("static_gru"),
        Strategy("static_single_leg", single_leg=True),
        Strategy("static_unit", single_leg=True, fixed_quantity=True),
        Strategy("static_hourly", entry_minutes=60),
        Strategy("fixed_gru", mode="fixed"),
        Strategy("mpc_gru", mode="mpc"),
    ]
    replays = []
    allowed = cfg["experiment"].get("strategies", [strategy.name for strategy in strategies])
    for strategy in strategies:
        if strategy.name not in allowed:
            continue
        controlled = {"static_gru": set(requested), "fixed_gru": {"bid_ask", "frictionless", "liquidity"},
                      "mpc_gru": {"bid_ask", "liquidity", "stress"}}
        profiles = [profile for profile in requested if profile in controlled.get(strategy.name, {"bid_ask"})]
        for profile in profiles:
            replays.append(Replay(strategy, execution[profile], lim, cfg["portfolio"]["initial_cash"],
                                  cfg["mpc"], cfg["experiment"]["seed"], **optional))
    if "bid_ask" in requested and cfg["experiment"].get("risk_frontier", True):
        for aversion in (0., .5, 1.):
            s = Strategy(f"static_gru_risk_{aversion:g}")
            replays.append(Replay(s, execution["bid_ask"], replace(lim, risk_aversion=aversion),
                                  cfg["portfolio"]["initial_cash"], cfg["mpc"], cfg["experiment"]["seed"], **optional))
    return replays


def fit_models(dataset, rows, cfg, out):
    spec = cfg["experiment"]
    blocks, tables = [], []
    stride = spec["training_stride"]
    for row in rows.itertuples(index=False):
        frame = load_day(dataset, row)
        step = np.arange(len(frame)) // row.buckets
        take = (step % stride == 0) & frame.distribution_coverage.ge(.5).to_numpy()
        tables.append(frame.loc[take].drop(columns=["price_at", "actual"]).copy())
        neural_fields = [*input_fields(frame), "event", "decision_at", "bucket", "market_probability", "win",
                         *[f"{metric}_{h}" for h in HORIZONS for metric in ("markout", "volatility", "volume_15")]]
        slim = frame.loc[:, list(dict.fromkeys(neural_fields))].copy()
        # Keep the full five-minute sequence; only prediction supervision is strided.
        for c in slim.select_dtypes(include=["float"]).columns:
            slim[c] = slim[c].astype("float32")
        blocks.append(slim)
    train = pd.concat(tables, ignore_index=True)
    del tables
    models = {"consensus": Consensus(), "calibration": Calibration().fit(train)}
    for variant in ("market_snapshot", "market", "local", "full"):
        key = f"residual_{variant}"
        models[key] = Residual(spec, variant).fit(train)
        print(f"Trained {key} on {len(train):,} bucket observations", flush=True)
    for variant in ("market", "full"):
        models[f"markout_{variant}"] = Markout(spec, variant, models[f"residual_{variant}"],
                                               cfg["execution"]).fit(train)
        print(f"Trained markout_{variant}", flush=True)
    template = pd.DataFrame(columns=train.columns)
    del train
    models["gru"] = GRU(spec, cfg["execution"]).fit(blocks, template)
    joblib.dump(models, out / "models.joblib", compress=3)
    return models


def fit_donors(dataset, validation, models, cfg, out):
    from .scenarios import ScenarioBank
    rng = np.random.default_rng(cfg["experiment"]["seed"])
    bank, prior_rows = ScenarioBank(), []
    for row in validation.itertuples(index=False):
        frame = load_day(dataset, row)
        forecast = models["gru"].predict(feature_view(frame))
        bank.add_day(frame, forecast, rng)
        # Pick one wager per observed distribution so residuals cannot cancel by construction.
        candidates = frame[["decision_at", "hour", "win", "spread", "market_probability",
                            "distribution_coverage"]].copy()
        candidates["probability"] = forecast.probability
        candidates["regime"] = frame.get("wx_regime_heating", pd.Series(np.nan, index=frame.index)).map(regime)
        candidates["liquidity_group"] = np.digitize(candidates.spread.fillna(.1), [.02, .06])
        candidates["hour_group"] = candidates.hour.astype(int) // 4
        candidates["edge"] = candidates.probability - candidates.market_probability
        candidates = candidates.loc[candidates.distribution_coverage.eq(1)]
        prior_rows.append(candidates.loc[candidates.groupby("decision_at").edge.idxmax()])
    bank.finalize()
    prior = validation_prior(pd.concat(prior_rows, ignore_index=True))
    joblib.dump((bank, prior), out / "scenarios.joblib", compress=3)
    return bank, prior


def write_metadata(out, cfg, events, bank, models, dataset):
    try:
        change = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, check=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        change = None
    package = Path(__file__).parent
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))}
    fields = {name: list(getattr(model, "fields", [])) for name, model in models.items()}
    dataset_files = ["events.parquet", "coverage.parquet", "settlement_audit.parquet"]
    data_hashes = {p: hashlib.sha256((dataset / p).read_bytes()).hexdigest() for p in dataset_files}
    metadata = dict(settings=cfg, split_dates=events.groupby("split").day.agg(["min", "max", "size"]).to_dict("index"),
                    git_commit=change, sources=sources, features=fields, dataset_fingerprint=fingerprint(cfg),
                    dataset_files=data_hashes, scenario_donors={n: len(d["rank"]) for n, d in bank.donors.items()},
                    gru_training_loss=models["gru"].training_loss,
                    packages={p: importlib.metadata.version(p) for p in ("numpy", "pandas", "xgboost", "torch", "plotly")})
    (out / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run(dataset, out, cfg, reuse_models=False):
    dataset, out = Path(dataset), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = dataset / "dataset.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if (saved["fingerprint"] != fingerprint(cfg) or cfg["data"]["start"] < saved["start"]
                or cfg["data"]["end"] > saved["end"]):
            raise ValueError("The dataset has different alignment settings or a narrower date range")
    if cfg["execution"]["latency_seconds"] >= 60 * cfg["data"]["decision_minutes"]:
        raise ValueError("This replay requires latency shorter than the decision interval")
    mpc = cfg["mpc"]
    if mpc["horizon_minutes"] not in HORIZONS or mpc["checkpoint_minutes"] not in HORIZONS or (
            mpc["checkpoint_minutes"] >= mpc["horizon_minutes"]):
        raise ValueError("MPC horizons must be supported and checkpoint must precede the primary horizon")
    events = splits(pd.read_parquet(dataset / "events.parquet"), cfg)
    train, validation, test = (events.loc[events.split.eq(name)] for name in ("train", "validation", "test"))
    if any(x.empty for x in (train, validation, test)):
        raise ValueError("Need at least one resolved settlement date per chronological split")
    events.to_parquet(out / "splits.parquet", index=False)
    if reuse_models:
        previous = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
        if previous["settings"] != cfg:
            raise ValueError("Model reuse requires the original training and validation settings")
    models = joblib.load(out / "models.joblib") if reuse_models else fit_models(dataset, train, cfg, out)
    bank, prior = (joblib.load(out / "scenarios.joblib") if reuse_models
                   else fit_donors(dataset, validation, models, cfg, out))
    write_metadata(out, cfg, events, bank, models, dataset)
    replays = registries(cfg)
    tables = ("settlement_predictions", "settlement_scores", "markout_predictions")
    (out / "predictions").mkdir(exist_ok=True)
    marks_columns = ["day", "decision_at", "ticker", "price", "model", "horizon", "actual", "predicted",
                     "future_price", "predicted_price", "error", "direction_correct", "break_even_cost",
                     "positive_net_actual", "q10", "q50", "q90", "positive_after_cost", "conditional_uncertainty",
                     "predicted_volatility", "actual_volatility", "predicted_volume", "actual_volume"]
    writers = {key: Writer(out / "predictions" / f"{key}.parquet") for key in tables}
    scores, mark_metrics, joint = [], [], []
    try:
        for day_index, row in enumerate(test.itertuples(index=False)):
            frame = load_day(dataset, row)
            tape = pd.read_parquet(dataset / "days" / f"{row.day}.execution.parquet")
            inputs = feature_view(frame)
            forecasts = {name: model.predict(inputs) for name, model in models.items()}
            source = scenario_factory(bank, forecasts["gru"], row.buckets, cfg["experiment"]["seed"], mpc["scenarios"])
            for name, forecast in forecasts.items():
                prices, settlement, mark = forecast_tables(frame, forecast, name, cfg["execution"])
                writers[tables[0]].append(prices)
                writers[tables[1]].append(settlement)
                writers[tables[2]].append(mark.reindex(columns=marks_columns))
                scores.append(settlement)
                mark_metrics.append(forecast_summary(settlement, mark)[1].assign(day=row.day))
            n = row.buckets
            if source is not None:
                rng = np.random.default_rng(np.random.SeedSequence([cfg["experiment"]["seed"], day_index]))
                cols = ["hour", "market_entropy", "market_variance", "wx_regime_heating", "wx_KNYC_temperature"]
                for ix in range(0, len(frame) // n, max(1, 60 // cfg["data"]["decision_minutes"])):
                    current = frame.iloc[ix * n:(ix + 1) * n]
                    if current.price.isna().any():
                        continue
                    draw = source(ix, row, current.iloc[0].reindex(cols).to_numpy(dtype=float),
                                  current.price.to_numpy(), current.spread.to_numpy(), current.volume_15.to_numpy(),
                                  current.bucket_center.to_numpy(), current.bucket_low.fillna(-np.inf).to_numpy(),
                                  current.bucket_high.fillna(np.inf).to_numpy())
                    realized = current[[f"price_{h}" for h in HORIZONS]].to_numpy().T
                    result = energy_check(draw, realized, int(current.win.to_numpy().argmax()), rng)
                    if result:
                        joint.append(dict(day=row.day, at=current.decision_at.iat[0], **result))
            # Reuse the same random paths for all execution modes and timed strategies at each decision.
            cache = {}
            def shared(i, *args):
                if i not in cache:
                    cache[i] = source(i, *args)
                return cache[i]
            for replay in replays:
                fc = forecasts[replay.strategy.model]
                replay.replay_day(row, inputs, tape, fc, forecasts["residual_full"], shared if source else None,
                                  prior, cfg["data"]["decision_minutes"])
            if (day_index + 1) % 10 == 0 or day_index + 1 == len(test):
                print(f"Evaluated {day_index + 1}/{len(test)} settlement dates through {row.day}", flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    scores = pd.concat(scores, ignore_index=True)
    mark = pd.concat(mark_metrics, ignore_index=True)
    forecasts = scores.groupby("model", as_index=False).agg(
        settlement_days=("day", "nunique"), decisions=("brier", "size"), brier=("brier", "mean"),
        crps=("crps", "mean"), log_loss=("log_loss", "mean"))
    markouts = aggregate_markouts(mark)
    intervals = paired_intervals(scores, mark, cfg["experiment"]["bootstrap_draws"], cfg["experiment"]["seed"])
    aggregate = tuple(pd.concat(frames, ignore_index=True) for frames in zip(*(r.finish() for r in replays), strict=True))
    days, fills, inventory, orders, equity = aggregate
    economy, curves = financial(days, fills, orders, equity, cfg["portfolio"]["initial_cash"],
                                cfg["experiment"]["bootstrap_draws"], cfg["experiment"]["seed"])
    ablations = attribution(days, scores, mark, cfg["experiment"]["bootstrap_draws"], cfg["experiment"]["seed"])
    for name, output in dict(forecast_summary=forecasts, markout_summary=markouts, forecast_intervals=intervals,
                             scenario_scores=pd.DataFrame(joint), financial_summary=economy, pnl=curves, fills=fills,
                             positions=inventory, orders=orders, equity=equity, attribution=ablations,
                             daily_markouts=mark).items():
        output.to_parquet(out / f"{name}.parquet", index=False)
    return economy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "refresh-weather", "run", "walk-forward",
                                            "research", "research-final"))
    parser.add_argument("--data", default="data")
    parser.add_argument("--dataset", default="data/conviction/dataset")
    parser.add_argument("--out")
    parser.add_argument("--config", default="config/conviction.toml")
    parser.add_argument("--reuse-models", action="store_true")
    parser.add_argument("--fold-days", type=int, default=30)
    parser.add_argument("--weather-after", help="Refresh weather from this YYYY-MM-DD settlement date")
    parser.add_argument("--market-days", nargs="+", help="Rebuild only these settlement dates in an existing dataset")
    parser.add_argument("--final-start", help="Prespecified untouched start date for a frozen research run")
    parser.add_argument("--final-end", help="Prespecified untouched end date for a frozen research run")
    parser.add_argument("--frozen", help="Development output directory containing the frozen research fit")
    parser.add_argument("--settlement-observations", help="Optional rule-matched, timestamped temperature parquet")
    args = parser.parse_args()
    cfg = load_settings(args.config)
    if args.command in {"research", "research-final"}:
        from .research import development, final_evaluation
        with threadpool_limits(limits=1, user_api="blas"):
            if args.command == "research":
                development(args.dataset, args.out or "data/conviction/research", cfg, args.fold_days,
                            args.final_start, args.final_end, args.settlement_observations)
            else:
                if not args.frozen:
                    parser.error("research-final requires --frozen")
                final_evaluation(args.dataset, args.out or "data/conviction/research_final", args.frozen,
                                 args.settlement_observations)
        return
    args.out = args.out or "data/conviction/holdout"
    if args.command in {"build", "refresh-weather"}:
        if args.command == "build":
            build(args.data, args.dataset, cfg, args.market_days)
        else:
            refresh_weather(args.data, args.dataset, cfg, args.weather_after)
        (Path(args.dataset) / "dataset.json").write_text(json.dumps(
            {"fingerprint": fingerprint(cfg), "start": cfg["data"]["start"], "end": cfg["data"]["end"]}), encoding="utf-8")
    elif args.command == "run":
        with threadpool_limits(limits=1, user_api="blas"):
            run(args.dataset, args.out, cfg, args.reuse_models)
    else:
        found = pd.read_parquet(Path(args.dataset) / "events.parquet")
        test = pd.Timestamp(cfg["data"]["test_start"])
        val_delta = test - pd.Timestamp(cfg["data"]["validation_start"])
        end = pd.Timestamp(cfg["data"]["end"])
        with threadpool_limits(limits=1, user_api="blas"):
            while test <= end:
                fold_end = min(end, test + pd.Timedelta(days=args.fold_days - 1))
                dates = dict(validation_start=str((test - val_delta).date()), test_start=str(test.date()),
                             end=str(fold_end.date()))
                fold = {**cfg, "data": {**cfg["data"], **dates}}
                eligible = found.day.between(dates["test_start"], dates["end"])
                if eligible.any():
                    run(args.dataset, Path(args.out) / dates["test_start"], fold)
                test = fold_end + pd.Timedelta(days=1)


if __name__ == "__main__":
    main()
