"""Decision-clock features, executable-price proxies, and separately stored targets."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..forecast.market_history import midpoints, settlement_audit
from . import EASTERN, HORIZONS
from .weather import WeatherLake, asof, local_bounds, read, time

KEY = ["event", "decision_at", "ticker"]
CANDLE = ["ticker", "candle_end_at", "period_minutes", "yes_bid_close", "yes_ask_close",
          "price_close", "volume", "open_interest"]
CANDLE_ALIASES = {"yes_bid_close": "yes_bid_close_dollars", "yes_ask_close": "yes_ask_close_dollars",
                  "price_close": "price_close_dollars", "volume": "volume_fp", "open_interest": "open_interest_fp"}
TRADE = ["ticker", "created_time", "trade_id", "yes_price_dollars", "no_price_dollars",
         "count_fp", "taker_outcome_side", "taker_side", "is_block_trade"]
EXEC = ["bid", "ask", "price", "midpoint", "volume_15", "quote_age", "quote_confirmed"]


def market_paths(root, kind):
    paths = sorted((Path(root) / "normalized/kalshi" / kind).glob("series=*/event=*/rows.parquet"))
    result = {}
    for path in paths:
        result.setdefault(path.parent.name.removeprefix("event="), []).append(path)
    return result


def read_candles(paths):
    rows = read(paths, [*CANDLE, *CANDLE_ALIASES.values()])
    for canonical, fixed_point in CANDLE_ALIASES.items():
        preferred = pd.to_numeric(rows[fixed_point], errors="coerce").astype(float)
        legacy = pd.to_numeric(rows[canonical], errors="coerce").astype(float)
        rows[canonical] = preferred.combine_first(legacy)
    return rows[CANDLE]


def snapshots(grid, candle, trade, cfg):
    c = candle.loc[candle.period_minutes.eq(1)].copy()
    c["candle_end_at"] = time(c.candle_end_at)
    c["available_at"] = c.candle_end_at + pd.Timedelta(seconds=cfg["candle_delay_seconds"])
    c = c.sort_values("available_at").drop_duplicates("available_at", keep="last")
    t = trade.copy()
    t["created_time"] = time(t.created_time)
    t["available_at"] = t.created_time + pd.Timedelta(seconds=cfg["trade_delay_seconds"])
    if len(t):
        known = t.trade_id.notna()
        t = pd.concat([t.loc[known].drop_duplicates("trade_id"), t.loc[~known]]).sort_values("available_at")
    block = t.is_block_trade.astype("string").str.lower().isin(["true", "1"])
    t = t.loc[~block]
    c["volume"] = pd.to_numeric(c.volume, errors="coerce")
    c["open_interest"] = pd.to_numeric(c.open_interest, errors="coerce")
    c["bid"] = pd.to_numeric(c.yes_bid_close, errors="coerce")
    c["ask"] = pd.to_numeric(c.yes_ask_close, errors="coerce")
    quote = asof(grid, c, ["bid", "ask", "volume", "open_interest"])
    quote_age = (grid - pd.DatetimeIndex(time(quote.available_at))).total_seconds() / 60
    good = quote.bid.gt(0) & quote.ask.lt(1) & quote.bid.le(quote.ask) & (quote_age <= cfg["quote_age_minutes"])
    quote["bid"] = quote.bid.where(good)
    quote["ask"] = quote.ask.where(good)
    quote["midpoint"] = (quote.bid + quote.ask) / 2

    t["execution"] = pd.to_numeric(t.yes_price_dollars, errors="coerce")
    c["execution"] = pd.to_numeric(c.price_close, errors="coerce")
    trade_prices = pd.concat([c.loc[c.volume.gt(0), ["available_at", "execution"]], t[["available_at", "execution"]]])
    trades = asof(grid, trade_prices.loc[trade_prices.execution.between(0, 1)], ["execution"])
    trade_age = (grid - pd.DatetimeIndex(time(trades.available_at))).total_seconds() / 60
    last = trades.execution.where(trade_age <= cfg["trade_age_minutes"])
    quote["last_trade"] = last
    quote["price"] = quote.midpoint.combine_first(last)
    quote["price_at"] = time(quote.available_at).where(quote.midpoint.notna(), time(trades.available_at))
    quote["quote_confirmed"] = good
    quote["execution_source"] = np.select([good, last.notna()], ["minute_quote", "recent_trade"], default="missing")
    quote["spread"] = quote.ask - quote.bid
    quote["no_bid"] = 1 - quote.ask
    quote["no_ask"] = 1 - quote.bid
    quote["quote_age"] = quote_age
    quote["trade_age"] = trade_age
    quote["depth"] = np.nan
    quote["order_book_imbalance"] = np.nan

    # Estimate interval volume from candle totals. An unobserved interval stays missing.
    cut = grid - pd.Timedelta(minutes=15)
    ci = pd.DatetimeIndex(c.available_at).as_unit("ns")
    right, left = ci.searchsorted(grid, side="right"), ci.searchsorted(cut, side="right")
    cv = np.r_[0., c.volume.fillna(0).cumsum().to_numpy()]
    counts = np.r_[0, c.volume.notna().cumsum().to_numpy()]
    quote["volume_15"] = np.where(counts[right] > counts[left], cv[right] - cv[left], np.nan)
    tv = pd.to_numeric(t.count_fp, errors="coerce").astype(float)
    side = (t.taker_outcome_side.fillna(t.taker_side).astype("string").str.lower()
            .map({"yes": 1., "no": -1.}).astype(float))
    ti = pd.DatetimeIndex(t.available_at).as_unit("ns")
    right, left = ti.searchsorted(grid, side="right"), ti.searchsorted(cut, side="right")
    total = np.r_[0., tv.where(side.notna(), 0).fillna(0).cumsum().to_numpy()]
    signed = np.r_[0., (tv * side).fillna(0).cumsum().to_numpy(dtype=float)]
    denom = total[right] - total[left]
    quote["trade_imbalance"] = np.divide(signed[right] - signed[left], denom,
                                         out=np.full(len(grid), np.nan), where=denom > 0)
    return quote.drop(columns="available_at")


def market_event(contracts, event, paths, cfg, latency):
    start, stop = local_bounds(event.day)
    minutes = cfg["decision_minutes"]
    trade_close = min(event.close_at, event.settlement_at)
    first = max(start, event.open_at).ceil(f"{minutes}min")
    grid = pd.date_range(first, min(stop, trade_close), freq=f"{minutes}min", inclusive="left").as_unit("ns")
    grid = grid[grid < min(stop, trade_close)]
    if grid.empty:
        return None
    candles = read_candles(paths["candles"].get(event.event_ticker, []))
    trades = read(paths["trades"].get(event.event_ticker, []), TRADE)
    horizon_grid = [grid + pd.Timedelta(minutes=h) for h in HORIZONS]
    execution_grid = grid + pd.Timedelta(seconds=latency)
    clock = grid.union(execution_grid)
    for future in horizon_grid:
        clock = clock.union(future)
    names = [p.name for p in paths["candles"].get(event.event_ticker, [])]
    counters = {"candle_rows": len(candles), "trade_rows": len(trades),
                "minute_candle_rows": int(candles.period_minutes.eq(1).sum()), "candle_files": len(names),
                "valid_trade_prices": int(trades.yes_price_dollars.notna().sum()),
                "valid_no_trade_prices": int(trades.no_price_dollars.notna().sum()),
                "taker_side_rows": int(trades.taker_outcome_side.fillna(trades.taker_side).notna().sum())}
    frames, labels, fills = [], [], []
    ordered = contracts.sort_values(["low", "high", "ticker"])
    centers = midpoints(ordered.low.to_numpy(), ordered.high.to_numpy())
    for pos, (r, center) in enumerate(zip(ordered.itertuples(), centers, strict=True)):
        c = candles.loc[candles.ticker.eq(r.ticker)]
        t = trades.loc[trades.ticker.eq(r.ticker)]
        # Trading-window checks use the actual close for eligible ticks and the scheduled close for features.
        c = c.loc[time(c.candle_end_at).between(r.open_time, trade_close, inclusive="left")]
        t = t.loc[time(t.created_time).between(r.open_time, trade_close, inclusive="left")]
        full = snapshots(clock, c, t, cfg).set_index("decision_at")
        base = full.loc[grid].copy()
        base["ticker"] = r.ticker
        base["bucket"] = pos
        base["bucket_center"] = center
        base["bucket_low"] = r.low if np.isfinite(r.low) else np.nan
        base["bucket_high"] = r.high if np.isfinite(r.high) else np.nan
        base["bucket_lower_tail"] = np.isneginf(r.low)
        base["bucket_upper_tail"] = np.isposinf(r.high)
        base["scheduled_close_minutes"] = (event.close_at - grid).total_seconds() / 60
        expected = getattr(r, "expected_expiration_time", pd.NaT)
        base["expected_settlement_minutes"] = ((expected - grid).total_seconds() / 60
                                                if pd.notna(expected) else np.nan)
        target = pd.DataFrame({"win": np.int8(r.official_yes), "ticker": r.ticker}, index=grid)
        for h, future in zip(HORIZONS, horizon_grid, strict=True):
            f = full.loc[future]
            comparable = ((future < trade_close)
                          & (f.execution_source.to_numpy() == base.execution_source.to_numpy())
                          & (f.price_at.array > base.price_at.array))
            target[f"price_{h}"] = np.where(comparable, f.price.to_numpy(), np.nan)
            target[f"markout_{h}"] = target[f"price_{h}"] - base.price.to_numpy()
            # RMS of observed five-minute changes inside the future window.
            changes = base.price.diff().pow(2)
            if h % minutes == 0:
                steps = h // minutes
                target[f"volatility_{h}"] = changes.rolling(steps, min_periods=steps).mean().pow(.5).shift(-steps)
            else:
                target[f"volatility_{h}"] = np.nan
            for field in ("spread", "volume_15"):
                target[f"{field}_{h}"] = np.where(future < trade_close, f[field], np.nan)
        future_fill = full.loc[execution_grid, EXEC].copy()
        future_fill.loc[execution_grid >= trade_close, EXEC[:-1]] = np.nan
        future_fill.loc[execution_grid >= trade_close, "quote_confirmed"] = False
        future_fill["fill_at"] = execution_grid
        future_fill["ticker"] = r.ticker
        future_fill.index = grid
        # Historical inputs always compare to exact decision times on this event clock.
        for window in (5, 15, 30, 60, 120):
            lagged = base.price.reindex(grid - pd.Timedelta(minutes=window)).to_numpy()
            base[f"history_change_{window}"] = base.price - lagged
        base["history_volatility_30"] = base.price.diff().rolling(max(2, 30 // minutes), min_periods=2).std()
        frames.append(base)
        labels.append(target)
        fills.append(future_fill)

    def combine(pieces):
        frame = pd.concat(pieces).rename_axis("decision_at").reset_index()
        return frame.assign(event=event.event_ticker).sort_values(["decision_at", "ticker"]).reset_index(drop=True)

    features, target, tape = map(combine, (frames, labels, fills))
    features = features.sort_values(["decision_at", "bucket"]).reset_index(drop=True)
    for frame in (target, tape):
        frame["bucket"] = frame.ticker.map({ticker: i for i, ticker in enumerate(ordered.ticker)})
        frame.sort_values(["decision_at", "bucket"], inplace=True, ignore_index=True)
    add_market_features(features)
    return features, target, tape, grid, counters


def add_market_features(frame):
    g = frame.groupby("decision_at", sort=False)
    count = g.price.transform("size")
    completeness = g.price.transform("count") / count
    raw = frame.price.clip(.001, .999)
    denom = raw.groupby(frame.decision_at, sort=False).transform("sum")
    frame["distribution_coverage"] = completeness
    frame["market_price_sum"] = g.price.transform("sum", min_count=1)
    # Forecasts use a simplex. Missing quotes are imputed with a uniform prior pseudo-price;
    # the primary forecast comparisons require a complete observed bucket vector.
    fallback = 1 / count
    value = raw.fillna(fallback)
    p = value / value.groupby(frame.decision_at, sort=False).transform("sum")
    frame["market_probability"] = p
    frame["market_relative_price"] = raw - denom / count
    center = frame.bucket_center
    mean = (p * center).groupby(frame.decision_at, sort=False).transform("sum")
    variance = (p * (center - mean) ** 2).groupby(frame.decision_at, sort=False).transform("sum")
    frame["market_mean"] = mean
    frame["market_variance"] = variance
    frame["market_skew"] = (p * (center - mean) ** 3).groupby(
        frame.decision_at, sort=False).transform("sum") / variance.replace(0, np.nan) ** 1.5
    frame["market_entropy"] = -(p * np.log(p)).groupby(frame.decision_at, sort=False).transform("sum")
    local = frame.decision_at.dt.tz_convert(EASTERN)
    frame["hour"] = local.dt.hour + local.dt.minute / 60
    frame["hour_sin"] = np.sin(2 * np.pi * frame.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame.hour / 24)
    frame["day_sin"] = np.sin(2 * np.pi * local.dt.dayofyear / 365.25)
    frame["day_cos"] = np.cos(2 * np.pi * local.dt.dayofyear / 365.25)
    frame["quote_source_flag"] = frame.quote_confirmed.astype("int8")


def build(root, out, settings, days=None):
    cfg = settings["data"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "days").mkdir(exist_ok=True)
    contracts, events, anomalies = settlement_audit(root)
    events.to_parquet(out / "settlement_audit.parquet", index=False)
    anomalies.to_parquet(out / "settlement_anomalies.parquet", index=False)
    paths = {kind: market_paths(root, kind) for kind in ("candles", "trades")}
    weather = WeatherLake(root, cfg)
    listing, coverage = [], []
    within = events.day.between(cfg["start"], cfg["end"]).fillna(False)
    if days is not None:
        if not (out / "events.parquet").exists():
            raise FileNotFoundError("Build the full dataset before refreshing individual market days")
        within &= events.day.isin(days)
    groups = dict(iter(contracts.groupby("event_ticker", sort=False)))
    for event in events.loc[within & events.eligible].sort_values("day").itertuples(index=False):
        key = event.event_ticker
        if all(key not in products for products in paths.values()):
            continue
        part = market_event(groups[key], event, paths, cfg, settings["execution"]["latency_seconds"])
        if part is None:
            continue
        market, targets, execution, grid, counts = part
        if not market.price.notna().any():
            continue
        prefix = out / "days" / event.day
        weather_path = prefix.with_suffix(".weather.parquet")
        prior_weather = pd.read_parquet(weather_path) if days is not None and weather_path.exists() else None
        if prior_weather is not None and pd.DatetimeIndex(prior_weather.decision_at).equals(grid):
            fundamentals = prior_weather
        else:
            fundamentals = weather.features(grid, event.day).rename_axis("decision_at").reset_index()
            fundamentals.to_parquet(weather_path, index=False)
        market["day"] = event.day
        for name, frame in (("market", market), ("targets", targets), ("execution", execution)):
            frame.to_parquet(prefix.with_suffix(f".{name}.parquet"), index=False)
        listing.append({"day": event.day, "event": key, "provider": event.provider, "settled_at": event.settlement_at,
                        "winner": event.winner, "actual": event.actual, "trading_close": event.close_at,
                        "decision_rows": len(grid), "buckets": len(groups[key]), **counts})
        for name, frame, fields in (
            ("fundamental", fundamentals, fundamentals.columns.drop("decision_at")),
            ("market", market, ["price", "midpoint", "bid", "ask", "last_trade", "spread", "volume_15",
                                "open_interest", "trade_imbalance", "depth", "order_book_imbalance"]),
            ("label", targets, ["win", *[f"markout_{h}" for h in HORIZONS]])):
            coverage.extend({"day": event.day, "source": name, "variable": col,
                             "present": int(frame[col].notna().sum()), "rows": len(frame)} for col in fields)
        if len(listing) % 50 == 0:
            print(f"Built {len(listing)} settlement dates through {event.day}", flush=True)
    if not listing:
        raise ValueError("No eligible days with archived prices in the configured window")
    ledger = pd.DataFrame(listing)
    detail = pd.DataFrame(coverage)
    if days is not None:
        old = pd.read_parquet(out / "events.parquet")
        old_coverage = pd.read_parquet(out / "coverage.parquet")
        ledger = pd.concat([old.loc[~old.day.isin(ledger.day)], ledger], ignore_index=True).sort_values("day")
        detail = pd.concat([old_coverage.loc[~old_coverage.day.isin(detail.day)], detail], ignore_index=True)
    ledger.to_parquet(out / "events.parquet", index=False)
    # An absent source on a date is an explicit zero in reporting.
    detail.to_parquet(out / "coverage.parquet", index=False)
    return ledger


def refresh_weather(root, out, settings, after=None):
    """Re-align newly acquired weather without rereading the market archive."""
    out = Path(out)
    events = pd.read_parquet(out / "events.parquet")
    existing = pd.read_parquet(out / "coverage.parquet")
    weather = WeatherLake(root, settings["data"])
    start = after or settings["data"]["start"]
    native = {p.parent.name.removeprefix("month=") for p in
              (Path(root) / "normalized/observations/source=noaa_asos_minute").glob("station=*/month=*/rows.parquet")}
    native_nwp = existing.loc[existing.variable.isin(["nwp_hrrr_run_age", "nwp_gefs_run_age"])
                               & existing.present.gt(0), "day"]
    take = events.day.ge(start) | events.day.str[:7].isin(native) | events.day.isin(native_nwp)
    records = []
    for day in events.loc[take, "day"]:
        prefix = out / "days" / day
        grid = pd.DatetimeIndex(pd.read_parquet(prefix.with_suffix(".weather.parquet"),
                                               columns=["decision_at"]).decision_at).as_unit("ns")
        view = weather.features(grid, day).rename_axis("decision_at").reset_index()
        view.to_parquet(prefix.with_suffix(".weather.parquet"), index=False)
        records.extend({"day": day, "source": "fundamental", "variable": col, "present": int(view[col].notna().sum()),
                        "rows": len(view)} for col in view.columns.drop("decision_at"))
        if len(records) and sum(events.loc[take, "day"].le(day)) % 50 == 0:
            print(f"Refreshed weather through {day}", flush=True)
    existing = existing.loc[~(existing.source.eq("fundamental") & existing.day.isin(events.loc[take, "day"]))]
    pd.concat([existing, pd.DataFrame(records)], ignore_index=True).to_parquet(out / "coverage.parquet", index=False)
