"""Archived observation clocks, weather forecast adapters, and transition labels."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..conviction.dataset import TRADE, market_paths, read_candles
from ..conviction.weather import read, time
from ..forecast.clock_blend import SmoothClockBlend
from ..store import atomic
from . import EASTERN, HORIZONS
from .probability import basket_timeline, coherent

WEATHER_FIELDS = (
    "temp_f", "max_so_far", "trend_15", "trend_60", "acceleration", "rh_pct",
    "wind_kt", "dewpoint_f", "cloud_fraction", "remaining_max", "heating_potential",
    "shortwave_radiation_mean", "cloud_cover_mean", "wind_speed_10m_mean",
    "relative_humidity_2m_mean", "max_revision", "recent_error", "disagreement",
    "temperature", "anomaly", "regime_heating",
)
PMF_NAMES = ("crazy8", "gnn", "xgb", "crazy8_direct")
KEY = ["day", "issue_at"]


def save(frame, path):
    atomic(path, lambda temporary: frame.to_parquet(temporary, index=False))


@dataclass
class SeriesTape:
    quote_at: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    volume: np.ndarray
    mark_at: np.ndarray
    mark: np.ndarray
    trade_at: np.ndarray
    trade_price: np.ndarray
    trade_size: np.ndarray
    trade_side: np.ndarray

    def quotes(self, clock, max_age):
        at = np.asarray(clock, dtype="int64")
        if not len(self.quote_at):
            return np.full((len(at), 4), np.nan), np.full(len(at), -1, dtype="int64")
        index = np.searchsorted(self.quote_at, at, side="right") - 1
        chosen = index.clip(min=0)
        age = (at - self.quote_at[chosen]) / 60e9
        valid = (index >= 0) & (age <= max_age)
        end = np.searchsorted(self.quote_at, at, side="right")
        start = np.searchsorted(self.quote_at, at - int(15 * 60e9), side="right")
        prefix = np.r_[0., np.nancumsum(self.volume)]
        count = np.r_[0, np.cumsum(np.isfinite(self.volume))]
        recent_volume = np.where(count[end] > count[start], prefix[end] - prefix[start], np.nan)
        return np.column_stack((np.where(valid, self.bid[chosen], np.nan),
                                np.where(valid, self.ask[chosen], np.nan), recent_volume,
                                np.where(index >= 0, age, np.nan))), np.where(index >= 0, self.quote_at[chosen], -1)

    def last(self, clock, age=60):
        if not len(self.mark_at):
            return np.full(len(clock), np.nan), np.full(len(clock), -1, dtype="int64")
        index = np.searchsorted(self.mark_at, clock, side="right") - 1
        pos = index.clip(min=0)
        seen = (index >= 0) & (clock - self.mark_at[pos] <= age * 60e9)
        return np.where(seen, self.mark[pos], np.nan), np.where(seen, self.mark_at[pos], -1)


def tape_for(event, tickers, paths, config):
    candles = read_candles(paths["candles"].get(event.event, []))
    candles = candles.loc[candles.period_minutes.eq(1)].copy()
    candles["clock"] = time(candles.candle_end_at) + pd.Timedelta(seconds=config["candle_delay_seconds"])
    candles = candles.loc[candles.clock.lt(event.trading_close)].sort_values("clock", kind="stable")
    trades = read(paths["trades"].get(event.event, []), TRADE)
    known = trades.trade_id.notna()
    trades = pd.concat([trades.loc[known].drop_duplicates("trade_id"), trades.loc[~known]])
    trades["clock"] = time(trades.created_time) + pd.Timedelta(seconds=config["trade_delay_seconds"])
    block = trades.is_block_trade.astype("string").str.lower().isin(("true", "1"))
    trades = trades.loc[~block & trades.clock.lt(event.trading_close)].sort_values("clock", kind="stable")
    trades["side"] = (trades.taker_outcome_side.fillna(trades.taker_side).astype("string").str.lower()
                      .map({"yes": 1, "no": -1}).fillna(0))
    result = {}
    for ticker in tickers:
        c = candles.loc[candles.ticker.eq(ticker)].drop_duplicates("clock", keep="last")
        t = trades.loc[trades.ticker.eq(ticker)]
        cprice = c.loc[c.volume.gt(0) & c.price_close.between(0, 1), ["clock", "price_close"]]
        tprice = t.loc[pd.to_numeric(t.yes_price_dollars, errors="coerce").between(0, 1)]
        marks = pd.concat([cprice, tprice[["clock", "yes_price_dollars"]].rename(
            columns={"yes_price_dollars": "price_close"})]).sort_values("clock", kind="stable")
        result[ticker] = SeriesTape(
            time(c.clock).array.asi8, c.yes_bid_close.to_numpy(float), c.yes_ask_close.to_numpy(float),
            c.volume.to_numpy(float), time(marks.clock).array.asi8, marks.price_close.to_numpy(float),
            time(tprice.clock).array.asi8, tprice.yes_price_dollars.to_numpy(float),
            pd.to_numeric(tprice.count_fp, errors="coerce").to_numpy(float), tprice.side.to_numpy(int),
        )
    return result


def valid_quotes(bid, ask):
    # Kalshi candle boundaries can contain 0/1 sentinels for missing sides.
    return (bid > 0) & (ask < 1) & (bid <= ask)


def forecast_rows(root):
    base = root / "forecast/ifs_hres_single_run_max"
    if not (base / "schedule.parquet").exists():
        return {}, None
    config = json.loads((base / "configuration.json").read_text(encoding="utf-8"))["settings"]
    grid = np.arange(config["outcome_min"] - 1, config["outcome_max"] + 2, dtype=float)
    grid[[0, -1]] = [-np.inf, np.inf]
    schedule = pd.read_parquet(base / "schedule.parquet", columns=[
        *KEY, "split", "availability_basis", "available_time_utc"])
    eligible = schedule.split.eq("test") & schedule.availability_basis.isin(("recorded", "estimated"))
    eligible &= time(schedule.available_time_utc).le(time(schedule.issue_at))
    schedule = schedule.loc[eligible, KEY]
    result = {}
    for name, path in {
        "gnn": base / "predictions/stgnn_static.parquet",
        "xgb": base / "predictions/xgboost_residual_ifs_residual_calibrated.parquet",
        "crazy8_direct": root / "forecast/crazy8_pmf/predictions/crazy8_pmf.parquet",
    }.items():
        if path.exists():
            rows = pd.read_parquet(path, columns=[*KEY, "pmf"])
            if name != "crazy8_direct":
                rows = rows.merge(schedule, on=KEY, validate="one_to_one")
            else:
                # The saved direct-PMF artifact contains the frozen operational test predictions.
                rows = rows.loc[rows.day.ge("2026-10-01")]
            rows["issue_at"] = time(rows.issue_at)
            result[name] = {key: group.sort_values("issue_at") for key, group in rows.groupby("day")}
    result["crazy8"] = {}
    components = result.get("xgb", {}).keys() & result.get("gnn", {}).keys()
    for day in components:
        paired = result["xgb"][day].merge(result["gnn"][day], on=KEY, suffixes=("_xgb", "_gnn"),
                                          validate="one_to_one").sort_values("issue_at")
        if paired.empty:
            continue
        local = paired.issue_at.dt.tz_convert(EASTERN)
        weight = SmoothClockBlend().gnn_weight(local.dt.hour + local.dt.minute / 60)
        paired["pmf"] = list(np.stack(paired.pmf_xgb) * (1 - weight[:, None])
                             + np.stack(paired.pmf_gnn) * weight[:, None])
        result["crazy8"][day] = paired[[*KEY, "pmf"]]
    return result, grid


def maps_for_day(event, clock, partition, forecasts, support, max_age):
    outputs = {}
    width = len(partition)
    low = partition.bucket_low.fillna(-np.inf).to_numpy()
    high = partition.bucket_high.fillna(np.inf).to_numpy()
    if support is not None:
        bins = (support[:, None] >= low) & (support[:, None] <= high)
        if not np.all(bins.sum(axis=1) == 1):
            raise ValueError(f"Invalid bucket partition on {event.day}")
    for name in PMF_NAMES:
        rows = forecasts.get(name, {}).get(event.day)
        outputs[name] = (forecast_bucket_mass(rows, clock, bins, max_age, width) if rows is not None
                         else np.full((len(clock), width), np.nan))
    return outputs


def forecast_bucket_mass(rows, clock, bins, max_age, width):
    issue = rows.issue_at.array.asi8
    index = np.searchsorted(issue, clock.asi8, side="right") - 1
    ages = clock.asi8 - issue[index.clip(min=0)]
    eligible = (index >= 0) & (ages <= max_age * 60e9)
    mass = np.full((len(clock), width), np.nan)
    pmfs = np.stack(rows.pmf)
    if pmfs.shape[1] != len(bins):
        raise ValueError("Saved weather forecast support disagrees with the benchmark grid")
    mass[eligible] = pmfs[index[eligible]] @ bins
    return mass


def official_floor(event, clock, observations):
    if observations.empty:
        return np.full(len(clock), -np.inf)
    subset = observations.loc[observations.day.eq(event.day) & observations.provider.eq(event.provider)
                              & observations.observed_at.le(observations.available_at)].sort_values("available_at")
    if subset.empty:
        return np.full(len(clock), -np.inf)
    index = np.searchsorted(time(subset.available_at).array.asi8, clock.as_unit("ns").asi8, side="right")
    maximum = np.r_[-np.inf, np.maximum.accumulate(subset.lower_bound_f.to_numpy(float))]
    return maximum[index]


def distribution_timeline(event, partition, tapes, config, execution, observations=None):
    """Project the daily partition at every archived quote and trade update."""
    blocks = [np.union1d(tape.quote_at, tape.mark_at) for tape in tapes.values()]
    ticks = np.unique(np.concatenate(blocks))
    ticks = ticks[ticks < event.trading_close.value]
    clocks = pd.DatetimeIndex(pd.to_datetime(ticks, utc=True))
    snapshots = [tape.quotes(ticks, np.inf) for tape in tapes.values()]
    quote = np.stack([value for value, _ in snapshots], axis=1)
    raw_bid, raw_ask, volume, age = quote.transpose(2, 0, 1)
    timestamps = np.stack([stamp for _, stamp in snapshots], axis=1)
    marks = np.stack([tape.last(ticks)[0] for tape in tapes.values()], axis=1)
    quoted = valid_quotes(raw_bid, raw_ask)
    fresh = quoted & (age <= config["valuation_quote_age_minutes"])
    executable = quoted & (age <= config["execution_quote_age_minutes"])
    reference = np.where(fresh, (raw_bid + raw_ask) / 2, marks)
    floors = official_floor(event, clocks, observations if observations is not None else pd.DataFrame())
    possible = partition.bucket_high.fillna(np.inf).to_numpy()[None, :] >= floors[:, None]
    p, estimate, intervals = coherent(reference, np.where(fresh, raw_bid, np.nan),
                                      np.where(fresh, raw_ask, np.nan), possible)
    bid = np.where(executable, raw_bid, np.nan)
    ask = np.where(executable, raw_ask, np.nan)
    baskets = basket_timeline(bid, ask, timestamps, execution["taker_rate"], buffer=execution["slippage"])
    n = len(partition)
    return pd.DataFrame(dict(
        day=event.day, event=event.event, decision_at=clocks.repeat(n),
        ticker=np.tile(partition.ticker.to_numpy(), len(clocks)), raw_bid=raw_bid.ravel(), raw_ask=raw_ask.ravel(),
        last_trade=marks.ravel(), reference=reference.ravel(), quote_age_minutes=age.ravel(),
        quote_time_ns=timestamps.ravel(), probability_estimate=np.where(np.isfinite(reference), estimate,
                                                                       np.nan).ravel(),
        p_market=p.ravel(), possible=possible.ravel(), intervals_compatible=np.repeat(intervals, n),
        executable_bid=bid.ravel(), executable_ask=ask.ravel(), printed_volume_15=volume.ravel(),
        basket_yes_floor=np.repeat(baskets[:, 0], n), basket_no_floor=np.repeat(baskets[:, 1], n),
    ))


def panel_for(event, dataset, paths, config, forecasts, support, floors):
    path = dataset / "days" / event.day
    market = pd.read_parquet(path.with_suffix(".market.parquet")).sort_values(["decision_at", "bucket"])
    weather_file = path.with_suffix(".weather.parquet")
    weather_columns = [col for col in pq.read_schema(weather_file).names if
                       col == "decision_at" or col.endswith(WEATHER_FIELDS)]
    weather = pd.read_parquet(weather_file, columns=weather_columns)
    market = market.merge(weather, on="decision_at", how="left", validate="many_to_one")
    clock = pd.DatetimeIndex(time(market.decision_at.drop_duplicates()))
    partition = market.iloc[:event.buckets]
    tickers = partition.ticker.to_numpy()
    if len(market) != len(clock) * len(tickers) or not np.array_equal(
            market.ticker.to_numpy().reshape(-1, len(tickers)), np.broadcast_to(tickers, (len(clock), len(tickers)))):
        raise ValueError(f"Bucket identity changed within {event.day}")
    tapes = tape_for(event, tickers, paths, config)
    snapshots = [tapes[ticker].quotes(clock.asi8, config["valuation_quote_age_minutes"]) for ticker in tickers]
    values = np.stack([quote for quote, _ in snapshots], axis=1)
    stamps = np.stack([stamp for _, stamp in snapshots], axis=1)
    bid, ask, volume, age = values.transpose(2, 0, 1)
    good = valid_quotes(bid, ask)
    fresh = good & (age <= config["execution_quote_age_minutes"])
    market["raw_bid"], market["raw_ask"] = bid.ravel(), ask.ravel()
    market["quote_time_ns"] = stamps.ravel()
    market["exec_bid"] = np.where(fresh, bid, np.nan).ravel()
    market["exec_ask"] = np.where(fresh, ask, np.nan).ravel()
    market["quote_age"], market["volume_15"] = age.ravel(), volume.ravel()
    last = market.last_trade.to_numpy(float).reshape(bid.shape)
    reference = np.where(good, (bid + ask) / 2, last)
    lower_bound = official_floor(event, clock, floors)
    possible = partition.bucket_high.fillna(np.inf).to_numpy()[None, :] >= lower_bound[:, None]
    probability, estimate, compatible = coherent(reference, np.where(good, bid, np.nan),
                                                np.where(good, ask, np.nan), possible)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(probability > 0, probability * np.log(probability), 0.).sum(axis=1)
    centers = partition.bucket_center.to_numpy(float)
    mean = probability @ centers
    market["reference"] = reference.ravel()
    market["probability_estimate"] = np.where(np.isfinite(reference), estimate, np.nan).ravel()
    market["p_market"] = probability.ravel()
    market["possible"] = possible.ravel()
    market["official_floor"] = np.repeat(np.where(np.isfinite(lower_bound), lower_bound, np.nan), event.buckets)
    market["price_coverage"] = np.repeat(np.isfinite(reference).mean(axis=1), event.buckets)
    market["quote_compatible"] = np.repeat(compatible, event.buckets)
    market["market_entropy"] = np.repeat(entropy, event.buckets)
    market["market_mean"] = np.repeat(mean, event.buckets)
    market["market_variance"] = np.repeat((probability * (centers - mean[:, None]) ** 2).sum(axis=1),
                                         event.buckets)
    market["market_price_sum"] = np.repeat(np.where(np.isfinite(reference).all(axis=1), reference.sum(axis=1),
                                                  np.nan), event.buckets)
    market["market_acceleration"] = 2 * market.history_change_15 - market.history_change_30
    for name, mass in maps_for_day(event, clock, partition, forecasts, support,
                                   config["forecast_age_minutes"]).items():
        market[f"p_{name}"] = mass.ravel()
        market[f"{name}_disagreement"] = (mass - probability).ravel()
        forecast_mean = mass @ centers
        market[f"{name}_uncertainty"] = np.repeat(
            (mass * (centers - forecast_mean[:, None]) ** 2).sum(axis=1), event.buckets)
    market["minute_of_day"] = market.decision_at.dt.hour * 60 + market.decision_at.dt.minute
    market["win"] = market.ticker.eq(event.winner)
    if not market.loc[market.win, "possible"].all():
        raise ValueError(f"Supplied official lower bound conflicts with settlement on {event.day}")
    labels = {}
    for horizon in HORIZONS:
        future = clock.asi8 + int(horizon * 60e9)
        open_ = future < event.trading_close.value
        snapshots = [tapes[ticker].quotes(future, config["execution_quote_age_minutes"]) for ticker in tickers]
        values = np.stack([quote for quote, _ in snapshots], axis=1)
        future_stamps = np.stack([stamp for _, stamp in snapshots], axis=1)
        fb, fa, vol, _ = values.transpose(2, 0, 1)
        quote_ok = valid_quotes(fb, fa) & open_[:, None]
        trades = [tapes[ticker].last(future) for ticker in tickers]
        lp = np.stack([mark for mark, _ in trades], axis=1)
        lt = np.stack([stamp for _, stamp in trades], axis=1)
        reference_at = time(market.price_at).array.asi8.reshape(bid.shape)
        new_mark = np.where(quote_ok, future_stamps, lt) > reference_at
        future_mark = np.where(quote_ok, (fb + fa) / 2, lp)
        for field, result in {
            "mark": np.where(new_mark & open_[:, None], future_mark, np.nan),
            "bid": np.where(quote_ok, fb, np.nan), "ask": np.where(quote_ok, fa, np.nan),
            "liquid": np.where(open_[:, None], quote_ok, np.nan),
            "volume": np.where(open_[:, None], vol, np.nan),
        }.items():
            labels[f"y_{field}_{horizon}"] = result.astype("float32").ravel()
    columns = market.select_dtypes("float").columns
    market[columns] = market[columns].astype("float32")
    return pd.concat([market, pd.DataFrame(labels, index=market.index)], axis=1)


def audit(dataset, root, events):
    coverage = pd.read_parquet(dataset / "coverage.parquet")
    coverage = coverage.loc[coverage.day.isin(events.day)]
    return coverage, pd.DataFrame([
        ("minute_bid_ask", "observed", "Completed candles with a modeled publication delay"),
        ("trade_price_volume_side", "observed", "Exchange trade prints. Executed imbalance is available"),
        ("depth_queue_inventory", "unavailable", "Historical displayed size, standing imbalance and queue absent"),
        ("empirical_fill_and_impact", "unavailable", "No historical orders or fills for counterfactual actions"),
        ("aggressive_order", "quote_replay", "Observed endpoint price with assumed capacity, latency and impact"),
        ("passive_order", "scenario", "Through-price prints and assumed queue participation"),
        ("simultaneous_basket", "scenario", "Shared candle timestamp with hypothetical atomic execution"),
        ("settlement", "observed", "Validated official payouts and resolution timestamps"),
        ("station_features", "timing_proxy", "Receipt when available, otherwise source delays from the shared lake"),
        ("nwp", "mixed_timing", "Recorded or estimated release; retrospective/stitched excluded upstream"),
        ("official_intraday_floor", "optional", "Requires a timestamped, rule-matched verified lower bound"),
        ("forecast_pmfs", "out_of_sample", "Saved frozen operational issues; partial calendar coverage"),
        ("fee_history", "scenario", "Configurable published general formula; historical exceptions unaudited"),
        ("order_book_archive_directories", "inventory", ", ".join(
            sorted(p.name for p in (root / "normalized/kalshi").glob("*book*"))) or "none"),
    ], columns=["field", "status", "basis"])


def build(root, dataset, output, settings, floor_file=None, resume=False):
    output.mkdir(parents=True, exist_ok=True)
    (output / "days").mkdir(exist_ok=True)
    calendar = settings["calendar"]
    events = pd.read_parquet(dataset / "events.parquet").sort_values("day")
    events = events.loc[events.day.between(calendar["start"], calendar["end"])]
    for col in ("settled_at", "trading_close"):
        events[col] = time(events[col])
    coverage, inventory = audit(dataset, root, events)
    save(coverage, output / "source_coverage.parquet")
    save(inventory, output / "inventory.parquet")
    paths = {kind: market_paths(root, kind) for kind in ("candles", "trades")}
    forecasts, support = forecast_rows(root)
    floors = pd.read_parquet(floor_file) if floor_file else pd.DataFrame()
    if not floors.empty:
        for col in ("observed_at", "available_at"):
            floors[col] = time(floors[col])
        if not np.isfinite(floors.lower_bound_f).all():
            raise ValueError("Official bounds must be finite")
    for i, event in enumerate(events.itertuples(index=False)):
        target = output / "days" / f"{event.day}.parquet"
        if not (resume and target.exists()):
            panel = panel_for(event, dataset, paths, settings["market"], forecasts, support, floors)
            save(panel, target)
        if i % 100 == 0:
            print(f"Prepared {i + 1}/{len(events)} dated market panels", flush=True)
    save(events, output / "events.parquet")
    return events
