"""Archived point-in-time Kalshi contract price inputs."""

import numpy as np
import pandas as pd

from ..store import utc
from .extended_metrics import KEY
from .market_history import MarketRules, midpoints


def archived_contracts(root):
    """Read the audited settlement calendar and contract boundaries without price data."""
    directory = root / "forecast/kalshi_market_evaluation"
    events = pd.read_parquet(directory / "settlement_event_audit.parquet")
    contracts = pd.read_parquet(directory / "settlement_contract_audit.parquet", columns=[
        "event_ticker", "ticker", "created_time", "open_time", "close_time", "low", "high"])
    for field in ("created_time", "close_time", "open_time"):
        contracts[field] = utc(contracts[field])
    events = events.loc[events.eligible].copy()
    if events.day.duplicated().any():
        raise ValueError("Eligible market target dates must be unique")
    for field in ("open_at", "close_at", "settlement_at", "actual_available_at"):
        events[field] = utc(events[field])
    return events, contracts


def archived_market(root):
    """Read the audited calendar and pre-close price provenance from notebook 15."""
    events, contracts = archived_contracts(root)
    directory = root / "forecast/kalshi_market_evaluation"
    prices = pd.read_parquet(directory / "hourly_contract_prices.parquet", columns=[
        *KEY, "event_ticker", "ticker", "source", "candle_end_at", "trade_at",
        "price_age", "spread", "stale", "raw_probability"])
    return events, contracts, prices


def price_snapshots(frame, events, contracts, prices, support):
    """Use complete listed partitions and time-stamped price sources, with no backfill."""
    listed = contracts.sort_values(["low", "high"]).merge(
        events[["event_ticker", "settlement_at"]], on="event_ticker", validate="many_to_one")
    groups = {}
    for ticker, group in listed.groupby("event_ticker", sort=False):
        low, high = group.low.to_numpy(), group.high.to_numpy()
        membership = (support[:, None] >= low) & (support[:, None] <= high)
        if not (np.isneginf(low[0]) and np.isposinf(high[-1])
                and np.array_equal(low[1:], high[:-1] + 1) and membership.sum(axis=1).min() == 1
                and membership.any(axis=0).all()):
            continue
        created = group.created_time.fillna(group.open_time)
        opens = max(created.max(), group.open_time.max())
        groups[ticker] = (low, high, membership, group.ticker.to_numpy(), midpoints(low, high),
                          opens, min(group.close_time.min(), group.settlement_at.iat[0]))
    audit = frame[KEY].merge(events[["day", "event_ticker", "actual", "winner", "actual_available_at"]],
                             on="day", how="left", validate="many_to_one")
    audit["n_contracts"] = 0
    audit["metadata_available"] = False
    audit["market_window"] = False
    audit["price_count"] = 0
    audit["stale_count"] = 0
    audit["future_price_count"] = 0
    audit["max_price_age"] = np.nan
    audit["raw_sum"] = np.nan
    width = max((len(group[0]) for group in groups.values()), default=0)
    shape = (len(audit), width)
    market = np.zeros(shape, dtype="float32")
    lagged = np.full((*shape, 2), np.nan, dtype="float32")
    winner = np.full(len(audit), -1, dtype=int)
    group_ids = np.full(len(audit), -1, dtype=int)
    listings = []
    prices = prices.copy()
    prices["issue_at"] = utc(prices.issue_at)
    if prices.duplicated([*KEY, "ticker"]).any():
        raise ValueError("Duplicate archived contract price issue keys")
    price_groups = dict(iter(prices.groupby("event_ticker", sort=False)))
    rules = MarketRules()
    for event, rows in audit.groupby("event_ticker", sort=False):
        if event not in groups:
            continue
        low, high, membership, tickers, centers, opens, closes = groups[event]
        k = len(tickers)
        actual = rows.actual.iat[0]
        y = np.flatnonzero(tickers == rows.winner.iat[0])
        if len(y) != 1 or not low[y[0]] <= actual <= high[y[0]]:
            raise ValueError(f"Settlement winner disagrees with official temperature for {event}")
        open_ids = rows.index[rows.issue_at.ge(opens)]
        open_rows = rows.loc[open_ids]
        live_ids = open_rows.index[open_rows.issue_at.lt(closes)]
        audit.loc[rows.index, "n_contracts"] = k
        audit.loc[open_ids, "metadata_available"] = True
        audit.loc[live_ids, "market_window"] = True
        group_ids[open_ids] = len(listings)
        winner[open_ids] = y[0]
        listings.append((membership, low, high, centers, tuple(tickers)))
        if event not in price_groups or not len(live_ids):
            continue
        records = price_groups[event].set_index(["issue_at", "ticker"]).reindex(
            pd.MultiIndex.from_product([rows.loc[live_ids, "issue_at"], tickers]))
        available = utc(records.candle_end_at).where(records.source.eq("midpoint"), utc(records.trade_at))
        issue = records.index.get_level_values("issue_at")
        future = available.gt(issue)
        age = records.price_age
        source_valid = (records.source.eq("midpoint") & age.between(0, rules.quote_max_minutes)
                        | records.source.eq("trade") & age.between(0, rules.trade_max_minutes))
        good = source_valid & available.notna() & ~future & available.ge(opens) & available.lt(closes)
        raw = records.raw_probability.where(good & records.raw_probability.between(0, 1)).to_numpy().reshape(-1, k)
        sums = np.nansum(raw, axis=1)
        counts = np.isfinite(raw).sum(axis=1)
        complete = (counts == k) & (sums > 0)
        audit.loc[live_ids, "price_count"] = counts
        audit.loc[live_ids, "stale_count"] = (good & age.gt(rules.stale_minutes)).to_numpy().reshape(-1, k).sum(axis=1)
        audit.loc[live_ids, "future_price_count"] = future.to_numpy().reshape(-1, k).sum(axis=1)
        audit.loc[live_ids, "max_price_age"] = age.where(good).groupby(level=0).max().to_numpy()
        audit.loc[live_ids, "raw_sum"] = np.where(counts, sums, np.nan)
        market[live_ids[complete], :k] = raw[complete] / sums[complete, None]
        # Exact hourly lags remain missing across missing snapshots and closure.
        history = pd.DataFrame(np.where(complete[:, None], market[live_ids, :k], np.nan),
                               index=pd.DatetimeIndex(rows.loc[live_ids, "issue_at"]))
        for column, hours in enumerate((1, 3)):
            lagged[live_ids, :k, column] = history.reindex(history.index - pd.Timedelta(hours=hours))
    audit["complete"] = market.any(axis=1)
    audit["history_1h_complete"] = audit.complete & (np.isfinite(lagged[:, :, 0]).sum(axis=1) == audit.n_contracts)
    audit["history_3h_complete"] = audit.complete & (np.isfinite(lagged[:, :, 1]).sum(axis=1) == audit.n_contracts)
    if audit.future_price_count.any():
        raise ValueError("The source market archive contains prices timestamped after issuance")
    return audit, listings, group_ids, winner, market, lagged


