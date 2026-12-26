"""Build and run the independent market-implied opportunity study."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import tomllib
from zlib import crc32

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..conviction.dataset import market_paths
from ..conviction.portfolio import Limits
from .data import build, distribution_timeline, save, tape_for
from .decisions import Decision, policies
from .evaluation import (ev_calibration, financial, paired, select_components, settlement_metrics,
                         transition_metrics)
from .execution import Replay, profiles
from .models import Correction, FEATURE_GROUPS, Transitions
from .probability import basket_screen

CALIBRATIONS = {**{f"logit_{group}": (group, "logit") for group in FEATURE_GROUPS},
                **{f"{model}_all": ("all", model) for model in ("gam", "lightgbm", "neural")}}
COMPARISONS = [
    *[(name, "MIOE-0 independent") for name in ("MIOE-1", "MIOE-1 market only", "MIOE-1 plus Crazy 8",
                                                "MIOE-2", "MIOE-2 GAM", "MIOE-2 LightGBM", "MIOE-2 neural")],
    ("MIOE-0 joint", "MIOE-0 independent"), ("MIOE-1 plus Crazy 8", "MIOE-1 market only"),
    ("MIOE-1", "MIOE-1 plus Crazy 8"), ("MIOE-3", "No trade"),
    ("MIOE-1", "Matched random"),
    *[("MIOE-3 candidate", f"MIOE-3 without {name}") for name in
      ("calibration", "transitions", "portfolio", "dynamic exits", "passive", "MPC")],
    *[(f"Calibration features {name}", "Calibration features market") for name in
      ("crazy8", "forecasts", "stations", "fundamentals")],
    ("MIOE-2", "Calibration features market"),
]


def settings_from(path):
    with path.open("rb") as handle:
        settings = tomllib.load(handle)
    calendar, model, portfolio, execution = (settings[key] for key in ("calendar", "model", "portfolio", "execution"))
    if not calendar["start"] < calendar["validation_start"] < calendar["test_start"] <= calendar["end"]:
        raise ValueError("Configure nonoverlapping train, validation and final test dates")
    if calendar["fold_days"] < 1 or calendar["embargo_days"] < 0:
        raise ValueError("Walk-forward folds must be positive and embargo nonnegative")
    for col in ("training_minutes", "decision_minutes", "transition_bank_minutes"):
        if model[col] <= 0 or model[col] % 5:
            raise ValueError(f"{col} must be a positive multiple of the archive decision grid (five minutes)")
    if min(portfolio["initial_cash"], portfolio["max_order"], portfolio["max_gross"],
           portfolio["max_contract"], model["scenarios"], execution["quote_capacity"]) <= 0:
        raise ValueError("Capital, position, execution, and scenario limits must be positive")
    if not 0 < portfolio["cvar_alpha"] <= 1 or not 0 <= execution["passive_fill_chance"] <= 1:
        raise ValueError("Invalid CVaR alpha or passive probability")
    return settings


def load_day(dataset, day, interval):
    block = pd.read_parquet(dataset / "days" / f"{day}.parquet",
                            filters=[("minute_of_day", "in", list(range(0, 1440, interval)))])
    return block.sort_values(["decision_at", "bucket"], ignore_index=True)


def prior_days(events, first, first_decision, embargo):
    last = (pd.Timestamp(first) - pd.Timedelta(days=embargo)).date().isoformat()
    return events.loc[events.day.lt(last) & events.settled_at.lt(first_decision), "day"]


def fit_fold(history, training_dates, settings):
    hist = history.loc[history.day.isin(training_dates) &
                       history.price_coverage.ge(settings["market"]["minimum_reference_fraction"])].copy()
    if hist.empty:
        raise ValueError("The first fold has no eligible prior dates")
    model = settings["model"]
    split_at = training_dates.iloc[-min(35, max(10, int(len(training_dates) * .14)))]
    bank = hist.loc[hist.day.ge(split_at) & hist.minute_of_day.mod(model["transition_bank_minutes"]).eq(0)]
    fit = hist.loc[hist.day.lt(split_at)]
    transitions = {group: Transitions(group, model).fit(fit, bank) for group in ("market", "crazy8", "all")}
    corrections = {name: Correction(group, method, model).fit(hist)
                   for name, (group, method) in CALIBRATIONS.items()}
    return transitions, corrections, split_at


def benchmarks_legacy(root, events):
    path = root / "conviction/holdout/pnl.parquet"
    if not path.exists():
        return pd.DataFrame()
    pnl = pd.read_parquet(path)
    pnl = pnl.loc[pnl.day.isin(events.day) & pnl.execution.eq("bid_ask") &
                  pnl.strategy.isin(("static_gru", "mpc_gru"))].copy()
    pnl["strategy"] = pnl.strategy.map({"static_gru": "Existing conviction engine",
                                       "mpc_gru": "Existing stochastic MPC"})
    pnl["evidence"] = "legacy_execution_and_policy"
    return pnl


def add_markouts(fills, tapes, close):
    for row in fills:
        if row["method"] == "settlement" or row["at"] + pd.Timedelta(minutes=15) >= close:
            continue
        tape = tapes[row["ticker"]]
        at = row["at"]
        future, _ = tape.quotes([at.value + 15 * 60_000_000_000], 2)
        bid, ask = future[0, :2]
        if np.isfinite(bid) and np.isfinite(ask) and 0 < bid <= ask < 1:
            mid = (bid + ask) / 2
            reference = mid if row["side"] > 0 else 1 - mid
            row["markout_15"] = (reference - row["price"]) if row["open_qty"] else (row["price"] - reference)


def replay_fold(dataset, events, transitions, corrections, replays, policy_set, paths, settings, surface_dir=None):
    settle_scores, mark_scores, diagnostics = [], [], []
    for number, event in enumerate(events.itertuples(index=False), start=1):
        block = load_day(dataset, event.day, settings["model"]["decision_minutes"])
        if block.empty:
            continue
        tickers = block.iloc[:event.buckets].ticker.to_numpy()
        tapes = tape_for(event, tickers, paths, settings["market"])
        fill_first = {key: len(replay.fills) for key, replay in replays.items()}
        for replay in replays.values():
            replay.drain(block.decision_at.iloc[0], tapes)
            replay.register(event, tickers)
        predictions = {"market": block.p_market.to_numpy(float), "Crazy 8": block.p_crazy8.to_numpy(float)}
        predictions.update({name: model.predict(block) for name, model in corrections.items() if model.fitted})
        forecasts = {group: {h: model.predict(block, h) for h in sorted(model.donors)}
                     for group, model in transitions.items()}
        surface_rows = []
        for i in range(0, len(block), event.buckets):
            index = slice(i, i + event.buckets)
            current = block.iloc[index]
            at = current.decision_at.iloc[0]
            current_p = {name: p[index] for name, p in predictions.items()}
            current_f = {group: {h: type(pred)(*(getattr(pred, field.name)[index] for field in fields(pred)))
                                 for h, pred in horizons.items()} for group, horizons in forecasts.items()}
            rng = np.random.default_rng(settings["model"]["seed"] + crc32(str(at).encode()))
            decision = Decision(current, current_p, current_f, transitions, settings, at, event.trading_close, rng)
            if current.price_coverage.iloc[0] >= settings["market"]["minimum_reference_fraction"]:
                settle_scores.extend(settlement_metrics(current, current_p))
            # Score every supported horizon on the held-out clock.
            mark_scores.extend(transition_metrics(current, current_f))
            edges = basket_screen(decision.raw_bid, decision.raw_ask, current.quote_time_ns.to_numpy(),
                                  settings["execution"]["taker_rate"], buffer=settings["execution"]["slippage"])
            diagnostics.append(dict(day=event.day, event=event.event, decision_at=at, hour=current.hour.iloc[0],
                                    price_sum=current.market_price_sum.iloc[0],
                                    reference_coverage=current.price_coverage.iloc[0],
                                    mean_spread=current.spread.mean(), volume=current.volume_15.sum(min_count=1),
                                    basket_yes=edges[0], basket_no=edges[1]))
            matched = None
            for policy in policy_set:
                key = policy.name, policy.profile
                replay = replays[key]
                replay.drain(at, tapes)
                replay.mark(at, event, decision.mark, decision.probability)
                if ((policy.valuation in CALIBRATIONS and policy.valuation not in current_p)
                        or (policy.transition and not current_f.get(policy.transition))):
                    continue
                action, _ = decision.choices(policy, replay, event, matched=matched)
                if policy.name == "MIOE-1" and policy.profile == "base":
                    matched = action
                if (surface_dir is not None and policy.name == "MIOE-3 candidate"
                        and at.minute == 0 and at.hour % 2 == 0):
                    _, rows = decision.choices(policy, replay, event, surface=True)
                    surface_rows.extend(dict(day=event.day, decision_at=at, **row) for row in rows)
                if action is not None:
                    replay.submit(at, event, action)
        for key, replay in replays.items():
            replay.drain(event.trading_close, tapes)
            add_markouts(replay.fills[fill_first[key]:], tapes, event.trading_close)
        if surface_rows:
            save(pd.DataFrame(surface_rows), surface_dir / f"{event.day}.parquet")
        if number % 20 == 0 or number == len(events):
            print(f"Replayed {number}/{len(events)} dates through {event.day}", flush=True)
    return settle_scores, mark_scores, diagnostics


def run(root, dataset, out, settings, smoke_days=None):
    events = pd.read_parquet(dataset / "events.parquet").sort_values("day", ignore_index=True)
    calendar = settings["calendar"]
    events = events.loc[events.day.between(calendar["start"], calendar["end"])]
    holdout = events.loc[events.day.ge(calendar["test_start"])]
    if holdout.empty:
        raise ValueError("The dataset lacks final test dates")
    first_test = holdout.day.iloc[0]
    first_test_at = load_day(dataset, first_test, settings["model"]["decision_minutes"]).decision_at.min()
    validation_dates = prior_days(events, first_test, first_test_at, calendar["embargo_days"])
    validation = events.loc[events.day.ge(calendar["validation_start"]) & events.day.isin(validation_dates)]
    if smoke_days:
        validation, holdout = validation.head(smoke_days), holdout.head(smoke_days)
    if validation.empty or holdout.empty:
        raise ValueError("The dataset lacks validation or final test dates")
    out.mkdir(parents=True, exist_ok=True)
    (out / "configuration.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    paths = {kind: market_paths(root, kind) for kind in ("candles", "trades")}
    interval = settings["model"]["training_minutes"]
    # Final-period data are loaded later, after validation model selection.
    training = events.loc[events.day.lt(calendar["test_start"])]
    history = pd.concat([load_day(dataset, day, interval) for day in training.day], ignore_index=True)
    limits = Limits(**{f.name: settings["portfolio"][f.name] for f in fields(Limits)
                       if f.name in settings["portfolio"]})
    execution_profiles = profiles(settings["execution"])
    fold_audit = []
    selected = None, "market"
    for period, rows in (("validation", validation), ("test", holdout)):
        policy_set = policies(settings, selected, sensitivities=period == "test")
        # The random control uses MIOE-1's contemporaneous submitted action.
        policy_set.sort(key=lambda p: p.random)
        replays = {(p.name, p.profile): Replay(p.name, execution_profiles[p.profile], limits,
                                               settings["portfolio"]["initial_cash"],
                                               settings["market"]["execution_quote_age_minutes"],
                                               settings["model"]["seed"] + crc32(p.name.encode()))
                   for p in policy_set}
        chunks = ([rows.iloc[i:i + calendar["fold_days"]] for i in range(0, len(rows), calendar["fold_days"])]
                  if period == "validation" else [rows])
        totals = ([], [], [])
        for chunk in chunks:
            first = chunk.day.iloc[0]
            first_at = load_day(dataset, first, settings["model"]["decision_minutes"]).decision_at.min()
            training_dates = prior_days(events, first, first_at, calendar["embargo_days"])
            print(f"Fitting {period} fold before {first} on {len(training_dates)} settled dates", flush=True)
            with threadpool_limits(limits=settings["model"]["threads"]):
                transition, correction, bank_start = fit_fold(history, training_dates, settings)
            fold_audit.append(dict(period=period, first_day=first, last_day=chunk.day.iloc[-1],
                                   first_decision=first_at, train_first=training_dates.iloc[0],
                                   train_last=training_dates.iloc[-1], train_days=len(training_dates),
                                   latest_train_settlement=events.loc[events.day.isin(training_dates), "settled_at"].max(),
                                   residual_bank_start=bank_start, neural_fitted=correction["neural_all"].fitted))
            print(f"Replaying {len(chunk)} {period} dates", flush=True)
            results = replay_fold(dataset, chunk, transition, correction, replays, policy_set, paths, settings,
                                  out / "test/surfaces" if period == "test" else None)
            for total, result in zip(totals, results, strict=True):
                total.extend(result)
        for replay in replays.values():
            replay.drain(pd.Timestamp.max.tz_localize("UTC"), {})
        tables = {name: pd.DataFrame([row for replay in replays.values() for row in getattr(replay, name)])
                  for name in ("pnl", "fills", "orders", "equity", "positions")}
        for name, frame in zip(("settlement_scores", "transition_scores", "market_diagnostics"), totals, strict=True):
            tables[name] = pd.DataFrame(frame)
        if tables["fills"].empty:
            tables["fills"] = pd.DataFrame(columns=["strategy", "execution", "method", "open_qty", "close_qty"])
        if tables["orders"].empty:
            tables["orders"] = pd.DataFrame(columns=["strategy", "execution", "method", "predicted_ev"])
        tables["financial"], tables["execution_metrics"] = financial(
            *(tables[name] for name in ("pnl", "fills", "orders", "equity")), settings)
        tables["comparisons"] = paired(tables["pnl"], COMPARISONS, settings)
        tables["ev_calibration"] = ev_calibration(tables["orders"], tables["fills"])
        tables["legacy_benchmarks"] = benchmarks_legacy(root, rows)
        for name, frame in tables.items():
            save(frame, out / period / f"{name}.parquet")
        if period == "validation":
            selected = select_components(tables["financial"], tables["comparisons"])
            (out / "selection.json").write_text(json.dumps(dict(transition=selected[0], calibration=selected[1],
                                                                 smoke_days=smoke_days), indent=2),
                                                encoding="utf-8")
            print(f"Frozen final-period components {selected}", flush=True)
        save(pd.DataFrame(fold_audit), out / "folds.parquet")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit", "timeline", "run", "all"))
    parser.add_argument("--config", type=Path, default=Path("config/mioe.toml"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--shared-dataset", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--official-floor", type=Path)
    parser.add_argument("--day", action="append", help="Settlement date for the raw-update timeline")
    parser.add_argument("--resume-build", action="store_true")
    parser.add_argument("--smoke-days", type=int)
    args = parser.parse_args()
    settings = settings_from(args.config)
    dataset = args.dataset or args.data / "mioe/dataset"
    if args.command in ("build", "all"):
        build(args.data, args.shared_dataset or args.data / "conviction/dataset", dataset,
              settings, args.official_floor, args.resume_build)
    if args.command == "audit":
        print(pd.read_parquet(dataset / "inventory.parquet").to_string(index=False))
    if args.command == "timeline":
        if not args.day:
            parser.error("timeline requires one or more --day arguments")
        events = pd.read_parquet(dataset / "events.parquet")
        requested = set(args.day)
        if requested - set(events.day):
            parser.error(f"Dates absent from the audit: {', '.join(sorted(requested - set(events.day)))}")
        paths = {kind: market_paths(args.data, kind) for kind in ("candles", "trades")}
        output = args.out or args.data / "mioe/timeline"
        observations = pd.read_parquet(args.official_floor) if args.official_floor else None
        for event in events.loc[events.day.isin(requested)].itertuples(index=False):
            market = load_day(dataset, event.day, 5)
            partition = market.iloc[:event.buckets]
            tapes = tape_for(event, partition.ticker, paths, settings["market"])
            timeline = distribution_timeline(event, partition, tapes, settings["market"], settings["execution"],
                                             observations)
            save(timeline, output / f"{event.day}.parquet")
    if args.command in ("run", "all"):
        out = args.out or args.data / ("mioe/smoke" if args.smoke_days else "mioe/study")
        run(args.data, dataset, out, settings, args.smoke_days)


if __name__ == "__main__":
    main()
