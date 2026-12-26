"""Expanding-date experiments and a frozen later evaluation for the Conviction Engine."""

from dataclasses import replace
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

from .backtest import Replay
from .controller import Order, Strategy
from .dataset import KEY
from .evaluation import block_interval, financial, forecast_tables
from .execution import Execution
from .portfolio import Limits
from .research_execution import (ExecutableScreen, aligned_tape, audit_fills, make_policy, opportunities)
from .research_features import EVENT_FEATURES, SettlementScreen, settlement_observations, weather_features
from .research_scenarios import cached_factory, diagnostics, fit_banks, fit_dynamics, forecast
from .run import fingerprint, load_day, splits


DEFAULT = dict(horizon_minutes=60, replay_stride=2, scenario_stride=12, scenarios=32,
               validation_days=107, min_provider_dates=20, min_active_dates=10, block_days=7,
               weather_delay_minutes=30, turnover_penalty=.005, uncertainty_multiples=[0., .25, .5],
               scenario_widths=[1., 1.25, 1.5, 2.])
DIAGNOSTIC_END = "2026-12-17"
TIMED = ("fixed", "rebalanced", "cap_two", "selective", "market", "persistence")
SCENARIOS = ("conditional", "persistence", "recalibrated", "committed")


def spec_for(cfg):
    spec = {**DEFAULT, **cfg.get("research", {})}
    grid = cfg["data"]["decision_minutes"] * spec["replay_stride"]
    if (spec["replay_stride"] < 2 or spec["horizon_minutes"] <= 0 or spec["horizon_minutes"] % grid
            or spec["scenario_stride"] < 1 or spec["scenarios"] < 2 or spec["validation_days"] < 4
            or spec["block_days"] < 1 or spec["min_active_dates"] < 1 or spec["min_provider_dates"] < 2
            or spec["weather_delay_minutes"] < 0 or spec["turnover_penalty"] < 0
            or cfg["execution"]["latency_seconds"] >= 60 * cfg["data"]["decision_minutes"]):
        raise ValueError("Invalid research horizon, stride, latency, delay, or sample settings")
    return spec


def execution_profiles(cfg):
    profiles = Execution.configurations(cfg["execution"])
    baseline = profiles["bid_ask"]
    return (baseline, profiles["liquidity"], profiles["stress"], replace(baseline, name="delayed"))


def prepare(dataset, events, observations, cfg, spec, *, delay_sensitivity=False):
    interval = cfg["data"]["decision_minutes"]
    for row in events.sort_values("day").itertuples(index=False):
        frame = load_day(dataset, row)
        tape = pd.read_parquet(dataset / "days" / f"{row.day}.execution.parquet")
        if not frame[KEY].equals(tape[KEY]) or not frame.decision_at.is_monotonic_increasing:
            raise ValueError(f"Unsorted or misaligned replay on {row.day}")
        grid = frame.decision_at.iloc[::row.buckets]
        delay = tape.fill_at - frame.decision_at
        if (len(frame) != len(grid) * row.buckets or not frame.groupby("decision_at").win.sum().eq(1).all()
                or frame.loc[frame.win.eq(1), "ticker"].ne(row.winner).any()
                or not delay.eq(pd.Timedelta(seconds=cfg["execution"]["latency_seconds"])).all()
                or frame.decision_at.ge(min(row.settled_at, row.trading_close)).any()
                or frame.price_at.gt(frame.decision_at).any()
                or tape.loc[tape.fill_at.ge(min(row.settled_at, row.trading_close)), ["bid", "ask", "price"]]
                .notna().any().any()
                or not np.allclose(frame.groupby("decision_at").market_probability.sum(), 1.)):
            raise ValueError(f"Point-in-time or settlement invariant failed on {row.day}")
        frame = frame.assign(provider=row.provider)
        current = weather_features(frame, row, observations, interval, 0)
        cold = weather_features(frame, row, observations, interval, spec["weather_delay_minutes"]) if delay_sensitivity else None
        yield row, current, tape, cold


def reduced(frame, n, stride):
    reduced_frame = frame.loc[np.arange(len(frame)) // n % stride == 0].copy()
    floating = reduced_frame.select_dtypes(include=["float64"]).columns
    return reduced_frame.astype(dict.fromkeys(floating, "float32"), copy=False)


def fit(dataset, train, validation, observations, cfg, spec):
    seed = cfg["experiment"]["seed"]
    baseline = execution_profiles(cfg)[0]
    train_rows, trade_rows = [], []
    stride = cfg["experiment"]["training_stride"]
    for row, frame, tape, _ in prepare(dataset, train, observations, cfg, spec):
        split, aligned = aligned_tape(frame, tape, row.buckets, spec["replay_stride"])
        if not split.empty:
            candidates = opportunities(split, aligned, row, baseline, spec["horizon_minutes"])
            sample = np.arange(len(split)) // row.buckets % 3 == 0
            trade_rows.append(candidates.loc[np.tile(sample, 2)])
        train_rows.append(reduced(frame, row.buckets, stride))
    train_data = pd.concat(train_rows, ignore_index=True)
    del train_rows
    trade = ExecutableScreen().fit(pd.concat(trade_rows, ignore_index=True))
    del trade_rows
    validation = validation.sort_values("day")
    valid = pd.concat([reduced(frame, row.buckets, stride) for row, frame, _, _ in
                       prepare(dataset, validation, observations, cfg, spec)], ignore_index=True)
    settlement = SettlementScreen().fit(train_data, valid, cfg["experiment"], spec["min_provider_dates"])
    dynamics = fit_dynamics(train_data)
    del train_data, valid
    cut = max(1, len(validation) // 2)
    def validation_days(rows):
        return ((row, frame, tape) for row, frame, tape, _ in prepare(dataset, rows, observations, cfg, spec))
    donor = validation_days(validation.iloc[:cut])
    calibration = validation_days(validation.iloc[cut:])
    banks, scale = fit_banks(donor, calibration, settlement, dynamics, baseline, spec, seed)
    buffer = select_buffer(prepare(dataset, validation, observations, cfg, spec), trade, cfg, spec)
    return dict(settlement=settlement, trade=trade, dynamics=dynamics, banks=banks, scale=scale, buffer=buffer,
                train_days=train.day.tolist(), validation_days=validation.day.tolist())


def paired_opportunities(frame, tape, row, execution, spec):
    base_frame, base_tape = aligned_tape(frame, tape, row.buckets, spec["replay_stride"])
    _, delay_tape = aligned_tape(frame, tape, row.buckets, spec["replay_stride"], spec["replay_stride"] - 1)
    candidates = opportunities(base_frame, base_tape, row, execution, spec["horizon_minutes"])
    return base_frame, base_tape, delay_tape, candidates


def common_exit_deadlines(frame, tape, row, horizon):
    times = pd.DatetimeIndex(frame.decision_at.iloc[::row.buckets])
    fills = pd.DatetimeIndex(tape.fill_at.iloc[::row.buckets])
    indices = times.searchsorted(fills + pd.Timedelta(minutes=horizon))
    return list(fills.append(pd.DatetimeIndex([min(row.trading_close, row.settled_at)]))[indices])


def replay_for(name, execution, cfg, spec, scenario=False):
    portfolio = cfg["portfolio"]
    limits = Limits(**{key: value for key, value in portfolio.items() if key not in {"initial_cash", "contract_limits"}})
    mode = "cash" if name == "no_trade" else "mpc" if scenario else "fixed"
    if scenario:
        limits = replace(limits, max_order=min(limits.max_order, 1), max_contract=min(limits.max_contract, 1),
                         max_gross=min(limits.max_gross, 1), beam_steps=1)
    strategy = Strategy(name, mode=mode, entry_minutes=(60 if scenario else 0), single_leg=scenario,
                        retry_exit=False, rebalance_before_exit=name == "rebalanced",
                        commit_scenario=name == "mpc_committed")
    return Replay(strategy, execution, limits, portfolio["initial_cash"], cfg["mpc"], cfg["experiment"]["seed"],
                  contract_limits=portfolio.get("contract_limits"))


def policy_replay(replay, row, frame, tape, predictions, quote_scores, deadlines, cfg, spec, buffer):
    name = replay.strategy.name
    signal = "market" if name == "market" else "persistence" if name == "persistence" else "events"
    horizon = None if name == "hold" else spec["horizon_minutes"]
    cap = min(2, replay.limits.max_contract, replay.limits.max_order) if name == "cap_two" else 1
    policy = make_policy(quote_scores, row.buckets, horizon, replay.limits, signal, buffer=buffer,
                         turnover=spec["turnover_penalty"] if name == "selective" else 0.,
                         rebalance=name == "rebalanced", position_cap=cap,
                         latest_fill=deadlines, close=min(row.trading_close, row.settled_at))
    replay.replay_day(row, frame, tape, predictions, predictions, None, {}, cfg["data"]["decision_minutes"],
                      policy=policy)


def select_buffer(days, trade, cfg, spec):
    execution = execution_profiles(cfg)[1]
    validation = []
    for row, frame, tape, _ in days:
        base, aligned, delayed, candidates = paired_opportunities(frame, tape, row, execution, spec)
        if not base.empty:
            validation.append((row, base, aligned, delayed, trade.predict(candidates)))
    errors = []
    for _, _, _, _, scores in validation:
        subset = scores.loc[scores.eligible]
        if len(subset):
            errors.append(np.mean((subset.events - subset.net) ** 2))
    trade.uncertainty = float(np.sqrt(np.mean(errors))) if errors else 0.
    selected, best = np.inf, 0.
    for multiple in spec["uncertainty_multiples"]:
        buffer = float(multiple * trade.uncertainty)
        replay = replay_for("selective", execution, cfg, spec)
        for row, frame, tape, delayed, scores in validation:
            p = forecast(frame, frame.market_probability.to_numpy())
            deadlines = common_exit_deadlines(frame, delayed, row, spec["horizon_minutes"])
            policy_replay(replay, row, frame, tape, p, scores, deadlines, cfg, spec, buffer)
        if validation:
            pnl, _, _, _, _ = replay.finish()
            active = len({r["day"] for r in replay.orders if r["filled"]})
            total = pnl.net_pnl.sum()
            if active >= spec["min_active_dates"] and total > best:
                selected, best = buffer, total
    return selected


def forecast_output(frame, row, screen, cfg):
    for name, probability in screen.predict(frame).items():
        reliability, daily, _ = forecast_tables(frame, forecast(frame, probability), name, cfg["execution"],
                                                settlement_only=True, complete_only=False)
        strata = frame.loc[frame.win.eq(1), ["decision_at", "ifs_covered", "aifs_covered", "verified_weather",
                                             "weather_source", "distribution_coverage"]]
        daily = daily.merge(strata, on="decision_at", validate="one_to_one")
        yield (daily.assign(provider=row.provider),
               reliability.assign(provider=row.provider).loc[:, ["day", "distribution_coverage", "hour", "model",
                                                                  "provider", "forecast", "win"]])


def save_tables(out, **tables):
    for name, table in tables.items():
        table.to_parquet(out / f"{name}.parquet", index=False)


def interval_rows(table, metric, comparison, baseline, by, cfg, spec):
    rng = np.random.default_rng(cfg["experiment"]["seed"])
    draws = cfg["experiment"]["bootstrap_draws"]
    for key, cohort in table.groupby(by, observed=True):
        key = (key,) if len(by) == 1 else key
        wide = cohort.groupby(["day", comparison])[metric].mean().unstack().sort_index()
        if baseline not in wide:
            continue
        for name in wide:
            values = (wide[name] - wide[baseline]).dropna()
            if not len(values):
                continue
            difference = values.to_numpy()
            lo, hi = block_interval(difference, draws, rng)
            block_lo, block_hi = block_interval(difference, draws, rng, spec["block_days"])
            best = values.max() if metric in {"net_pnl", "net"} else values.min()
            yield dict(zip(by, key), treatment=name, baseline=baseline, metric=metric, days=len(values),
                       nonzero_delta_days=int((values != 0).sum()), delta=float(values.mean()), lower=lo, upper=hi,
                       block_lower=block_lo, block_upper=block_hi, without_best_date=float(
                           (values.sum() - best) / (len(values) - 1)) if len(values) > 1 else np.nan)


def matched_events(rows):
    work = rows.loc[rows.eligible].copy()
    if work.empty:
        return pd.DataFrame()
    work["spread_group"] = np.digitize(work.spread, [.02, .06])
    work["price_group"] = np.digitize(work.price, [.1, .3, .7, .9])
    work["hour_group"] = work.decision_at.dt.tz_convert("America/New_York").dt.hour
    work["peak_group"] = np.where(work.minutes_to_peak <= 60, "within hour", "later")
    work["quiet"] = ~work[list(EVENT_FEATURES)].any(axis=1)
    work["abs_market_error"] = (work.market - work.net).abs()
    work["abs_event_error"] = (work.events - work.net).abs()
    keys = ["fold", "day", "provider", "side", "hour_group", "spread_group", "price_group", "peak_group"]
    outcomes = ["net", "abs_market_error", "abs_event_error"]
    control = work.loc[work.quiet].groupby(keys, observed=True)[outcomes].mean()
    groups = []
    for event in EVENT_FEATURES:
        affected = work.loc[work[event].eq(1)].groupby(keys, observed=True)[outcomes].mean()
        difference = affected.subtract(control).dropna().reset_index()
        groups.append(difference.assign(event=event))
    return pd.concat(groups, ignore_index=True)


def evaluate(dataset, events, observations, cfg, spec, bundle, fold):
    seed = cfg["experiment"]["seed"]
    profiles = execution_profiles(cfg)
    replays = {execution.name: [replay_for(name, execution, cfg, spec) for name in ("no_trade", "hold", *TIMED)]
               for execution in profiles}
    scenarios = [replay_for(f"mpc_{name}", profiles[0], cfg, spec, scenario=True) for name in SCENARIOS]
    forecast_rows, calibration_rows, executable, scenario_rows, audit_rows = [], [], [], [], []
    for row, full, tape, delayed_weather in prepare(dataset, events, observations, cfg, spec, delay_sensitivity=True):
        support_columns = ["ifs_covered", "aifs_covered", "verified_weather"]
        common_support = (full[support_columns] & delayed_weather[support_columns]).loc[
            full.win.eq(1)].set_axis(full.loc[full.win.eq(1), "decision_at"])
        for label, features in (("recorded", full), ("extra_weather_delay", delayed_weather)):
            for scores, reliability in forecast_output(features, row, bundle["settlement"], cfg):
                for field in support_columns:
                    scores[f"matched_{field}"] = scores.decision_at.map(common_support[field])
                forecast_rows.append(scores.assign(availability=label))
                if label == "recorded":
                    calibration_rows.append(reliability.loc[reliability.distribution_coverage.eq(1)])
        base, base_tape, delayed, candidates = paired_opportunities(full, tape, row, profiles[0], spec)
        predictions = bundle["trade"].predict(candidates)
        if len(predictions):
            executable.append(predictions.assign(provider=row.provider))
        row_p = forecast(base, base.market_probability.to_numpy())
        deadlines = common_exit_deadlines(base, delayed, row, spec["horizon_minutes"])
        for profile in profiles:
            actual_tape = delayed if profile.name == "delayed" else base_tape
            for replay in replays[profile.name]:
                if base.empty:
                    empty_policy = lambda ix, state, book: Order(state.inventory)
                    fallback = forecast(full, full.market_probability.to_numpy())
                    replay.replay_day(row, full, tape, fallback, fallback, None, {}, cfg["data"]["decision_minutes"],
                                      policy=empty_policy)
                    continue
                policy_replay(replay, row, base, actual_tape, row_p, predictions, deadlines, cfg, spec,
                              bundle["buffer"] if replay.strategy.name == "selective" else 0.)
        # The scenario comparison keeps a common decision clock and execution assumptions.
        p = bundle["settlement"].predict(full)["residual_shrunk"]
        for name, replay in zip(SCENARIOS, scenarios, strict=True):
            bank_name = "persistence" if name == "persistence" else "conditional"
            predictions = forecast(full, p, bundle["dynamics"] if name != "persistence" else None)
            source = cached_factory(bundle["banks"][bank_name], predictions, row, seed, spec["scenarios"],
                                    bundle["scale"] if name == "recalibrated" else None)
            if source is None:
                replay.replay_day(row, full, tape, predictions, predictions, None, {}, cfg["data"]["decision_minutes"],
                                  policy=lambda ix, state, book: Order(state.inventory))
                continue
            scenario_rows.extend(dict(day=row.day, provider=row.provider, scenario=name, **result) for result in
                                 diagnostics(full, tape, row, source, spec["scenario_stride"], profiles[0], seed))
            replay.replay_day(row, full, tape, predictions, forecast(full, full.market_probability.to_numpy()),
                              source, {}, cfg["data"]["decision_minutes"])
    results = []
    for replay in [*(r for group in replays.values() for r in group), *scenarios]:
        result = replay.finish()
        days, fills = result[:2]
        audit_rows.append(dict(strategy=replay.strategy.name, execution=replay.execution.name,
                               **audit_fills(fills, days, events, cfg["portfolio"]["initial_cash"], replay.execution)))
        results.append(result)
    days, fills, positions, orders, equity = (pd.concat(parts, ignore_index=True) for parts in zip(*results, strict=True))
    providers = events.set_index("day").provider
    tables = dict(forecast_scores=pd.concat(forecast_rows, ignore_index=True),
                  reliability_rows=pd.concat(calibration_rows, ignore_index=True),
                  opportunities=pd.concat(executable, ignore_index=True) if executable else pd.DataFrame(),
                  scenario_scores=pd.DataFrame(scenario_rows), audit=pd.DataFrame(audit_rows),
                  pnl=days.assign(provider=days.day.map(providers)), fills=fills, positions=positions,
                  orders=orders, equity=equity)
    return {name: table.assign(fold=fold) for name, table in tables.items()}


def summarize(out, results, split_table, cfg, spec):
    scores = results["forecast_scores"]
    common = scores.loc[scores.distribution_coverage.eq(1)]
    scores = pd.concat([scores.assign(coverage="deployment_all"), common.assign(coverage="all_complete"),
                        common.loc[common.matched_ifs_covered].assign(coverage="common_ifs"),
                        common.loc[common.matched_aifs_covered].assign(coverage="common_aifs"),
                        common.loc[common.matched_verified_weather].assign(coverage="common_verified_weather")])
    scores = pd.concat([scores.assign(cohort=scores.provider), scores.assign(cohort="pooled")])
    keys = ["availability", "coverage", "cohort", "model"]
    daily_forecasts = scores.groupby([*keys, "day"], observed=True)[["crps", "log_loss", "brier"]].mean().reset_index()
    forecast_summary = daily_forecasts.groupby(keys, observed=True).agg(
        dates=("day", "size"), crps=("crps", "mean"), log_loss=("log_loss", "mean"), brier=("brier", "mean")).reset_index()
    forecast_intervals = pd.DataFrame([
        line for metric in ("log_loss", "crps", "brier") for baseline in ("consensus", "temperature")
        for line in interval_rows(daily_forecasts, metric, "model", baseline, keys[:-1], cfg, spec)])
    reliability = results["reliability_rows"]
    reliability["probability_bin"] = np.digitize(reliability.forecast, [.02, .05, .1, .25, .5, .75, .9, .98])
    reliability["hour_group"] = reliability.hour.astype(int) // 4
    reliability = reliability.groupby(["provider", "model", "probability_bin", "hour_group"], observed=True).agg(
        days=("day", "nunique"), observations=("win", "size"), predicted=("forecast", "mean"), actual=("win", "mean")
    ).reset_index()

    finance, curves = [], []
    for fold in results["pnl"].fold.unique():
        days, fills, orders, equity = (results[k].loc[results[k].fold.eq(fold)] for k in ("pnl", "fills", "orders", "equity"))
        frame, curve = financial(days, fills, orders, equity, cfg["portfolio"]["initial_cash"],
                                 cfg["experiment"]["bootstrap_draws"], cfg["experiment"]["seed"])
        finance.append(frame.assign(fold=fold, contracts_traded=frame.turnover,
                                    other_execution_costs=frame.transaction_costs - frame.fees))
        curves.append(curve)
    finance, curves = pd.concat(finance, ignore_index=True), pd.concat(curves, ignore_index=True)
    day_results = results["pnl"]
    day_results = pd.concat([day_results.assign(cohort=day_results.provider), day_results.assign(cohort="pooled")])
    trade_intervals = pd.DataFrame([
        line for baseline in ("no_trade", "fixed", "mpc_conditional")
        for line in interval_rows(day_results, "net_pnl", "strategy", baseline, ["execution", "cohort"], cfg, spec)])
    pooled = trade_intervals.loc[trade_intervals.baseline.eq("no_trade") & trade_intervals.cohort.eq("pooled")]
    trade_gates = finance.groupby(["strategy", "execution"], observed=True).trading_days.sum().reset_index()
    trade_gates = trade_gates.merge(pooled, left_on=["strategy", "execution"], right_on=["treatment", "execution"])
    trade_gates["passes_replay_screen"] = (trade_gates.trading_days.ge(spec["min_active_dates"])
                                            & trade_gates.block_lower.gt(0)
                                            & trade_gates.without_best_date.gt(0))
    supported = (trade_gates.loc[trade_gates.execution.isin(["bid_ask", "liquidity", "stress", "delayed"])]
                 .groupby("strategy").passes_replay_screen.agg(["all", "size"]))
    trade_gates["passes_all_execution_profiles"] = trade_gates.strategy.map(supported["all"] & supported["size"].eq(4))

    executable = results["opportunities"]
    target_summary, target_intervals, events, event_intervals, action_calibration = (pd.DataFrame() for _ in range(5))
    if not executable.empty:
        observed = executable.loc[executable.eligible].copy()
        observed["net_error_market"] = (observed.market - observed.net).abs()
        observed["net_error_events"] = (observed.events - observed.net).abs()
        observed["net_error_persistence"] = (observed.persistence - observed.net).abs()
        for endpoint in ("entry", "exit"):
            use = observed.entry_eligible_proxy if endpoint == "exit" else True
            for name in ("baseline", "probability"):
                observed[f"{endpoint}_brier_{name}"] = (
                    (observed[f"{endpoint}_{name}"] - observed[f"{endpoint}_eligible_proxy"]) ** 2).where(
                        use if endpoint == "exit" else observed.eligible)
        names = ["net_error_market", "net_error_events", "net_error_persistence",
                 "entry_brier_baseline", "entry_brier_probability", "exit_brier_baseline", "exit_brier_probability"]
        target_summary = observed.groupby(["fold", "provider", "day"], observed=True)[names].mean().reset_index()
        target_intervals = pd.DataFrame([line for metric, names_, baseline in (
            ("net_mae", names[:3], "net_error_persistence"), ("entry_brier", names[3:5], "entry_brier_baseline"),
            ("exit_brier", names[5:], "exit_brier_baseline"))
            for line in interval_rows(target_summary.melt(id_vars=["provider", "day"], value_vars=names_,
                                                          var_name="model", value_name=metric),
                                      metric, "model", baseline, ["provider"], cfg, spec)])
        events = matched_events(executable)
        if not events.empty:
            daily = events.groupby(["provider", "peak_group", "event", "day"], observed=True).net.mean().reset_index()
            comparison = pd.concat([daily.assign(model="event"), daily.assign(model="quiet", net=0.)])
            event_intervals = pd.DataFrame(interval_rows(comparison, "net", "model", "quiet",
                                                         ["provider", "peak_group", "event"], cfg, spec))
        # The action study uses labeled opportunities including modeled zero returns for missed entry.
        selected = observed.copy()
        selected["predicted_bin"] = np.digitize(selected.events, [-.1, -.05, -.025, 0, .025, .05, .1])
        action_calibration = selected.groupby(["provider", "predicted_bin"], observed=True).agg(
            dates=("day", "nunique"), opportunities=("day", "size"), predicted=("events", "mean"),
            realized=("net", "mean"), entry_proxy_rate=("entry_eligible_proxy", "mean")).reset_index()
    orders = results["orders"]
    if len(orders):
        actions = orders.loc[orders.reason.eq("screen_entry") & orders.strategy.isin(
            ["fixed", "market", "persistence", "selective"])].merge(
                results["pnl"][["fold", "execution", "strategy", "day", "provider", "net_pnl"]],
                on=["fold", "execution", "strategy", "day"], validate="one_to_one")
    else:
        actions = pd.DataFrame()

    scenario_scores = results["scenario_scores"]
    scenario_intervals = pd.DataFrame()
    if len(scenario_scores):
        scenario_intervals = pd.DataFrame([
            line for metric in ("energy", "central_80_coverage", "terminal_brier", "access_brier", "spread_mae")
            if metric in scenario_scores for line in interval_rows(scenario_scores, metric, "scenario", "conditional",
                                                                    ["provider"], cfg, spec)])
    save_tables(out, **{**results, "reliability_rows": reliability}, splits=split_table,
                forecast_daily=daily_forecasts, forecast_summary=forecast_summary, forecast_intervals=forecast_intervals,
                financial_summary=finance, trade_intervals=trade_intervals, trade_gates=trade_gates, equity_daily=curves,
                executable_daily=target_summary, executable_intervals=target_intervals, matched_events=events,
                event_intervals=event_intervals, action_calibration=action_calibration, submitted_actions=actions,
                scenario_intervals=scenario_intervals)
    figure = px.line(curves.loc[curves.execution.eq("bid_ask")].sort_values("day"), x="day", y="equity",
                     color="strategy", facet_row="fold", labels={"equity": "Simulated equity ($)"},
                     title="Bid/ask replay by chronological fold")
    figure.write_html(out / "equity.html", include_plotlyjs=True)


def boundaries(cfg, events, first, last, validation_days):
    validation = (date.fromisoformat(first) - timedelta(days=validation_days)).isoformat()
    fold = {"data": {**cfg["data"], "validation_start": validation, "test_start": first, "end": last}}
    table = splits(events, fold)
    return table, [table.loc[table.split.eq(name)] for name in ("train", "validation", "test")]


def file_identity(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def sources_identity():
    return {p.name: file_identity(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def fit_settings(bundle):
    return dict(temperature_power=bundle["settlement"].power, weather_weights=bundle["settlement"].weights,
                scenario_calibration=bundle["scale"], return_uncertainty=bundle["trade"].uncertainty,
                selected_buffer=float(bundle["buffer"]) if np.isfinite(bundle["buffer"]) else None)


def check_dataset(dataset, cfg, first, last):
    manifest = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    if manifest["fingerprint"] != fingerprint(cfg) or not manifest["start"] <= first <= last <= manifest["end"]:
        raise ValueError("Dataset does not cover the requested dates with the configured availability and latency")


def development(dataset, out, cfg, fold_days, final_start=None, final_end=None, observation_path=None):
    dataset, out = Path(dataset), Path(out)
    spec = spec_for(cfg)
    data = cfg["data"]
    if fold_days < 1 or bool(final_start) != bool(final_end):
        raise ValueError("Specify a positive fold length and either both final dates or neither")
    if final_start:
        final_start, final_end = (date.fromisoformat(value).isoformat() for value in (final_start, final_end))
    if final_start and not max(DIAGNOSTIC_END, data["end"]) < final_start <= final_end:
        raise ValueError(f"Final dates must follow all development dates and {DIAGNOSTIC_END}")
    check_dataset(dataset, cfg, data["start"], data["end"])
    out.mkdir(parents=True, exist_ok=False)
    observations = settlement_observations(observation_path, data["start"], data["end"])
    sources = sources_identity()
    available = pd.read_parquet(dataset / "events.parquet", filters=[
        ("day", ">=", data["start"]), ("day", "<=", data["end"])])
    start, end = date.fromisoformat(data["test_start"]), date.fromisoformat(data["end"])
    results, splits_used, fits = [], [], {}
    while start <= end:
        stop = min(end, start + timedelta(days=fold_days - 1))
        tag = start.isoformat()
        table, (train, validation, test) = boundaries(cfg, available, tag, stop.isoformat(), spec["validation_days"])
        if len(test):
            if min(len(train), len(validation)) < 2:
                raise ValueError(f"Insufficient training or validation dates for fold {tag}")
            print(f"Research fold {tag} through {stop} with {len(test)} evaluation dates", flush=True)
            bundle = fit(dataset, train, validation, observations, cfg, spec)
            results.append(evaluate(dataset, test, observations, cfg, spec, bundle, tag))
            splits_used.append(table.assign(fold=tag))
            fits[tag] = fit_settings(bundle)
        start = stop + timedelta(days=1)
    if not results:
        raise ValueError("No eligible evaluation dates")
    summarize(out, {name: pd.concat([r[name] for r in results], ignore_index=True)
                    for name in results[0]}, pd.concat(splits_used, ignore_index=True), cfg, spec)
    if sources != sources_identity():
        raise ValueError("Research code changed during evaluation; rerun before freezing")
    manifest = dict(settings=cfg, research=spec, sources=sources, fitted=False, fold_fits=fits,
                    development_end=data["end"], known_diagnostic_end=DIAGNOSTIC_END,
                    aligned_observation_input=observation_path is not None,
                    final_start=final_start, final_end=final_end, execution_evidence="archive proxy")
    if final_start:
        boundary = min(final_start, (end + timedelta(days=1)).isoformat())
        _, (train, validation, _) = boundaries(cfg, available, boundary, boundary, spec["validation_days"])
        if min(len(train), len(validation)) < 2:
            raise ValueError("Insufficient development dates for the frozen fit")
        bundle = fit(dataset, train, validation, observations, cfg, spec)
        if sources != sources_identity():
            raise ValueError("Research code changed during the frozen fit")
        model_path = out / "frozen.joblib"
        joblib.dump(bundle, model_path, compress=3)
        manifest.update(fitted=True, bundle_sha256=file_identity(model_path), frozen_fit=fit_settings(bundle),
                        train_days=bundle["train_days"], validation_days=bundle["validation_days"])
    (out / "research.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def final_evaluation(dataset, out, frozen, observation_path=None):
    dataset, out, frozen = Path(dataset), Path(out), Path(frozen)
    metadata = json.loads((frozen / "research.json").read_text(encoding="utf-8"))
    model_path = frozen / "frozen.joblib"
    if (not metadata["fitted"] or metadata["sources"] != sources_identity()
            or metadata["bundle_sha256"] != file_identity(model_path)):
        raise ValueError("The frozen research artifact, code, or fit does not match its manifest")
    first, last = metadata["final_start"], metadata["final_end"]
    if first <= max(metadata["development_end"], DIAGNOSTIC_END):
        raise ValueError("The final holdout overlaps previously scored dates")
    if metadata["aligned_observation_input"] != (observation_path is not None):
        raise ValueError("Final evaluation must use the frozen rule-matched observation input setting")
    cfg, spec = metadata["settings"], metadata["research"]
    check_dataset(dataset, cfg, first, last)
    events = pd.read_parquet(dataset / "events.parquet", filters=[("day", ">=", first), ("day", "<=", last)])
    if events.empty or events.day.duplicated().any():
        raise ValueError("The final holdout requires unique resolved settlement dates")
    observations = settlement_observations(observation_path, first, last)
    out.mkdir(parents=True, exist_ok=False)
    bundle = joblib.load(model_path)
    # Exclusive claim prevents concurrent or repeated scoring with the same frozen fit.
    with (frozen / "final-evaluation.json").open("x", encoding="utf-8") as claim:
        json.dump(dict(output=str(out.resolve()), start=first, end=last, status="started"), claim)
    results = evaluate(dataset, events, observations, cfg, spec, bundle, "final")
    summarize(out, results, events.assign(split="final", fold="final"), cfg, spec)
    (out / "research.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (frozen / "final-evaluation.json").write_text(json.dumps(
        dict(output=str(out.resolve()), start=first, end=last, status="complete"), indent=2), encoding="utf-8")
