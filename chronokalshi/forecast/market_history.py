"""Settlement audit and point-in-time reconstruction for NYC high-temperature markets."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..features import read_files
from ..readiness_markets import bracket
from ..store import utc
from .data import EASTERN

CANDLE = ["ticker", "candle_end_at", "period_minutes", "yes_bid_close", "yes_ask_close",
          "price_close", "volume", "open_interest"]
TRADE = ["ticker", "created_time", "yes_price_dollars", "count_fp"]
FINAL = {"finalized", "settled"}
CENTS = (0.0, 1.0)


@dataclass(frozen=True)
class MarketRules:
    quote_max_minutes: int = 120
    trade_max_minutes: int = 360
    stale_minutes: int = 60
    max_spread: float = .25
    tail_scale: float = 1.0


def settlement_audit(lake):
    """Keep official cash values, trade summaries, and underlying observations separate."""
    root = Path(lake)
    base = root / "normalized/kalshi/markets"
    parts = [read_files([p]) for p in sorted(base.glob("series=*/rows.parquet"))
             if p.parent.name in {"series=KXHIGHNY", "series=HIGHNY"}]
    if not parts:
        raise FileNotFoundError("Run kalshi inventory for KXHIGHNY and HIGHNY to create the market ledger.")
    contracts = pd.concat(parts, ignore_index=True)
    contracts["duplicate_records"] = contracts.groupby("ticker").ticker.transform("size")
    contracts = (contracts.assign(modern_partition=contracts.series_ticker.eq("KXHIGHNY"))
                 .sort_values(["ingested_at", "modern_partition"]).drop_duplicates("ticker", keep="last"))
    contracts["day"] = contracts.contract_day.astype("string")
    for field in ("floor_strike", "cap_strike", "settlement_value_dollars", "expiration_value"):
        source = contracts.get(field + "_numeric", contracts.get(field))
        contracts[field + "_numeric"] = pd.to_numeric(source, errors="coerce")
    bounds = [bracket(row) for row in contracts.itertuples(index=False)]
    contracts[["low", "high", "bounds_source"]] = pd.DataFrame(bounds, index=contracts.index)
    contracts["low"] = contracts.low.astype(float)
    contracts["high"] = contracts.high.astype(float)
    contracts["settlement_value"] = contracts.settlement_value_dollars_numeric
    contracts["official_yes"] = contracts.result.map({"no": 0, "yes": 1})
    contracts["metadata_last_trade"] = pd.to_numeric(contracts.last_price_dollars, errors="coerce")
    contracts["metadata_bid"] = pd.to_numeric(contracts.yes_bid_dollars, errors="coerce")
    contracts["metadata_ask"] = pd.to_numeric(contracts.yes_ask_dollars, errors="coerce")
    contracts["terminal_empty_quote"] = contracts.metadata_bid.eq(0) & contracts.metadata_ask.eq(1)
    rules = contracts.rules_primary.fillna("")
    contracts["provider"] = np.select(
        [rules.str.contains("The Weather Company", case=False),
         rules.str.contains("National Weather Service", case=False)],
        ["The Weather Company", "NWS CLINYC"], default="Unverified rules")
    contracts = contracts.sort_values(["day", "event_ticker", "low", "high", "ticker"])
    cli = read_files(sorted(root.glob("normalized/daily/source=nws_cli/year=*/rows.parquet")),
                     ["day", "max_f", "issued_at", "product_id"])
    cli["issued_at"] = utc(cli.issued_at)
    cli["max_f"] = pd.to_numeric(cli.max_f, errors="coerce")
    cli = cli.loc[cli.max_f.between(-100, 160) & cli.issued_at.ge(utc(cli.day) + pd.Timedelta(hours=29))]
    reports = dict(iter(cli.sort_values(["issued_at", "product_id"]).groupby("day")))
    day_events = contracts.groupby("day").event_ticker.nunique()
    event_rows, anomalies = [], []

    for event, group in contracts.groupby("event_ticker", sort=False, dropna=False):
        day, = group.day.unique() if group.day.nunique(dropna=False) == 1 else (pd.NA,)
        low, high = group.low.to_numpy(), group.high.to_numpy()
        issues = []

        def flag(code, cause, resolution, *, ticker=None, exclude=False, occurrences=1):
            anomalies.append(dict(day=day, event_ticker=event, ticker=ticker, anomaly=code, cause=cause,
                                  resolution=resolution, excludes_event=exclude, occurrences=occurrences))
            if exclude:
                issues.append(code)

        if pd.isna(day) or day_events.get(day, 0) != 1:
            flag("ambiguous_target_date", "Missing date or multiple exchange events share it.",
                 "Exclude the event.", exclude=True)
        valid_bounds = (len(group) >= 2 and (low <= high).all() and np.isneginf(low[0]) and np.isposinf(high[-1])
                        and np.array_equal(low[1:], high[:-1] + 1))
        if not valid_bounds:
            flag("non_partition", "Listed strikes overlap, leave a gap or lack a tail.",
                 "Exclude from mutually exclusive scoring.", exclude=True)
        for row in group.itertuples():
            if row.duplicate_records > 1:
                flag("duplicate_metadata", "Ticker occurred in more than one inventory record.",
                     "Use the most recently ingested record.", ticker=row.ticker)
            if row.terminal_empty_quote:
                flag("metadata_50c_artifact", "Terminal metadata has bid 0 and ask 1.",
                     "Exclude the empty quote. Retain the last trade and official payout separately.",
                     ticker=row.ticker)
            if row.status not in FINAL or pd.isna(row.official_yes):
                flag("invalid_or_unfinalized", f"Exchange status/result {row.status}/{row.result}.",
                     "Exclude the event.", ticker=row.ticker, exclude=True)
            elif row.settlement_value != row.official_yes:
                flag("invalid_cash_payout", "Official cash field is missing or differs from the 0/1 outcome.",
                     "Exclude the event.", ticker=row.ticker, exclude=True)
            if row.bounds_source == "unresolved":
                flag("unresolved_boundaries", "No usable numeric strikes or contract subtitle.",
                     "Exclude the event.", ticker=row.ticker, exclude=True)
            if pd.isna(row.open_time) or pd.isna(row.close_time) or row.open_time >= row.close_time:
                flag("invalid_trading_window", "Open or close timestamp is missing or reversed.",
                     "Exclude the event.", ticker=row.ticker, exclude=True)

        win = group.loc[group.official_yes.eq(1)]
        if len(win) != 1:
            flag("winner_count", f"Official market results name {len(win)} YES winners.",
                 "Exclude the event.", exclude=True)

        settlement_at = group.settlement_ts.min()
        if group.settlement_ts.isna().any() or pd.isna(settlement_at) or settlement_at < group.open_time.max():
            flag("invalid_settlement_time", "At least one settlement timestamp is missing or precedes opening.",
                 "Exclude the event.", exclude=True)
        providers = group.provider.unique()
        provider = providers[0] if len(providers) == 1 else "Unverified rules"
        if provider == "Unverified rules":
            flag("unverified_provider", "Per-contract rule text gives no consistent recognized source.",
                 "Exclude the event.", exclude=True)
        daily_cli = reports.get(day) if pd.notna(day) else None
        asof = daily_cli.loc[daily_cli.issued_at.le(settlement_at)] if daily_cli is not None else None
        asof = asof.iloc[-1] if asof is not None and not asof.empty else None
        latest = daily_cli.iloc[-1] if daily_cli is not None else None
        cli_asof = asof.max_f if asof is not None else np.nan
        cli_final = latest.max_f if latest is not None else np.nan
        values = group.expiration_value_numeric.dropna().unique()
        actual = values[0] if len(values) == 1 else np.nan
        actual_source = "Kalshi official expiration value"
        label_at = settlement_at
        if len(values) > 1:
            flag("conflicting_expiration_values", f"Exchange reported {sorted(values)} for the same event.",
                 "Exclude the event.", exclude=True)
        elif not len(values):
            if provider == "NWS CLINYC" and asof is not None:
                actual, actual_source, label_at = cli_asof, "NWS CLINYC at settlement", asof.issued_at
                flag("missing_expiration_value", "No numerical value in exchange records.",
                     "Use the contract-listed NWS report available by settlement.")
            else:
                flag("missing_official_high", "Neither an exchange value nor a verified rule-source value is available.",
                     "Exclude the event.", exclude=True)
        if np.isfinite(actual) and (not -100 <= actual <= 160 or actual != np.floor(actual)):
            flag("unexpected_underlying_precision", "Recorded value falls outside the integer Fahrenheit partition.",
                 "Exclude from the integer-bucket comparison.", exclude=True)
        if np.isfinite(actual) and len(win) == 1 and not win.low.iat[0] <= actual <= win.high.iat[0]:
            flag("winning_bucket_mismatch", "Rule-source high falls outside the official YES strike.",
                 "Exclude the event.", exclude=True)
        if np.isfinite(actual) and np.isfinite(cli_asof) and actual != cli_asof:
            flag("comparison_nws_disagrees", "As-of NWS high differs from the exchange underlying.",
                 "Preserve both values and split the provider sensitivity. Use the official exchange value.")
        if np.isfinite(cli_asof) and np.isfinite(cli_final) and cli_asof != cli_final:
            flag("nws_revision", "The latest archived CLINYC differs from the report available at settlement.",
                 "Keep both reports and record the issue times.")
        if provider == "NWS CLINYC" and asof is None and np.isfinite(actual):
            flag("nws_report_unavailable_at_settlement", "The local archive has no CLINYC report eligible by settlement.",
                 "Use the exchange value and retain any later NWS report for comparison.")

        event_rows.append(dict(
            day=day, event_ticker=event, provider=provider, actual=actual, actual_source=actual_source,
            cli_asof=cli_asof, cli_final=cli_final, cli_at=asof.issued_at if asof is not None else pd.NaT,
            cli_product=asof.product_id if asof is not None else None,
            cli_final_at=latest.issued_at if latest is not None else pd.NaT, label_at=label_at,
            actual_available_at=settlement_at, settlement_at=settlement_at, close_at=group.close_time.min(),
            open_at=group.open_time.max(), winners=len(win), winner=win.ticker.iat[0] if len(win) == 1 else None,
            contract_count=len(group), eligible=not issues, exclusion=", ".join(dict.fromkeys(issues))))
    return contracts.reset_index(drop=True), pd.DataFrame(event_rows), pd.DataFrame(anomalies)


def hourly_grid(day, open_at, close_at):
    """Keep both fall-back hours as separate UTC keys, labelled by Eastern offset."""
    start = max(open_at, (pd.Timestamp(day) - pd.Timedelta(days=1)).tz_localize(EASTERN).tz_convert("UTC"))
    stop = min(close_at, (pd.Timestamp(day) + pd.Timedelta(days=2)).tz_localize(EASTERN).tz_convert("UTC"))
    if start >= stop:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.date_range(start.ceil("h"), stop, freq="h", inclusive="left").drop(stop, errors="ignore").as_unit("ns")


def details(root, event, kind, columns):
    base = root / "normalized/kalshi" / kind
    paths = sorted(base.glob(f"series=*/event={event}/rows.parquet"))
    return read_files(paths, columns)


def _at(grid, frame, time, columns):
    left = pd.DataFrame({"issue_at": grid})
    if frame.empty:
        return left.assign(**{time: pd.Series(pd.NaT, dtype=grid.dtype)}, **{col: np.nan for col in columns})
    right = frame[[time, *columns]].assign(**{time: frame[time].astype(grid.dtype)})
    return pd.merge_asof(left, right.sort_values(time, kind="stable"),
                         left_on="issue_at", right_on=time, direction="backward")


def contract_history(row, grid, candles, trades, rules):
    """An invalid latest quote invalidates the midpoint, even if an older quote was valid."""
    c = candles.loc[candles.ticker.eq(row.ticker) & candles.period_minutes.isin([1, 60])].copy()
    t = trades.loc[trades.ticker.eq(row.ticker)].copy()
    end = min(row.close_time, row.settlement_ts) if pd.notna(row.settlement_ts) else row.close_time
    c["candle_end_at"] = utc(c.candle_end_at)
    t["created_time"] = utc(t.created_time)
    c = c.loc[c.candle_end_at.between(row.open_time, end, inclusive="left")]
    t = t.loc[t.created_time.between(row.open_time, end, inclusive="left")]
    c = (c.sort_values("period_minutes", ascending=False, kind="stable")
         .drop_duplicates("candle_end_at", keep="last"))
    bid, ask = c.yes_bid_close, c.yes_ask_close
    empty = bid.eq(0) & ask.eq(1)
    unconfirmed_side = bid.eq(0) | ask.eq(1)
    # Archived candles have no size fields that can establish executable liquidity at either endpoint.
    invalid = ~(bid.between(*CENTS) & ask.between(*CENTS) & bid.le(ask)) | unconfirmed_side
    half = c.loc[empty]
    near_close = half.candle_end_at.ge(end - pd.Timedelta(hours=1))
    if pd.notna(row.settlement_ts):
        post = candles.loc[candles.ticker.eq(row.ticker) & candles.candle_end_at.ge(row.settlement_ts)]
    else:
        post = candles.iloc[:0]
    post_empty = post.yes_bid_close.eq(0) & post.yes_ask_close.eq(1)
    raw50 = t.yes_price_dollars.eq(.5)
    diagnostic = dict(empty_quote_rows=len(half), near_close_empty_rows=int(near_close.sum()),
                      postsettlement_empty_rows=int(post_empty.sum()),
                      genuine_50c_trades=int(raw50.sum()), invalid_quote_rows=int(invalid.sum()),
                      one_sided_quote_rows=int((unconfirmed_side & ~empty).sum()),
                      candle_rows=len(c), trade_rows=len(t),
                      last_archived_trade_cents=t.sort_values("created_time").yes_price_dollars.iloc[-1] * 100
                      if not t.empty else np.nan)
    if grid.empty:
        return pd.DataFrame(), diagnostic

    c["spread"] = (ask - bid).where(~invalid)
    c["bid_ask_midpoint"] = ((bid + ask) / 2).where(~invalid)
    q = _at(grid, c, "candle_end_at", ["yes_bid_close", "yes_ask_close", "bid_ask_midpoint", "spread",
                                      "volume", "open_interest", "period_minutes"])
    # Only a positive-volume period has an observed execution. Its end is a conservative availability bound.
    closes = (c.loc[c.price_close.between(*CENTS) & c.volume.gt(0), ["candle_end_at", "price_close", "period_minutes"]]
              .rename(columns={"candle_end_at": "trade_at", "price_close": "last_traded_price",
                               "period_minutes": "trade_time_uncertainty"})
              .assign(trade_source="candle execution close"))
    exact = (t.loc[t.yes_price_dollars.between(*CENTS), ["created_time", "yes_price_dollars"]]
             .rename(columns={"created_time": "trade_at", "yes_price_dollars": "last_traded_price"})
             .assign(trade_source="timestamped trade", trade_time_uncertainty=0))
    executions = pd.concat([closes, exact], ignore_index=True).drop_duplicates("trade_at", keep="last")
    p = _at(grid, executions, "trade_at", ["last_traded_price", "trade_source", "trade_time_uncertainty"])
    out = q.merge(p, on="issue_at", validate="one_to_one")
    out["quote_age"] = (out.issue_at - out.candle_end_at).dt.total_seconds() / 60
    out["trade_age"] = (out.issue_at - out.trade_at).dt.total_seconds() / 60
    out["trade_age_upper_bound"] = out.trade_age + out.trade_time_uncertainty
    out["empty_quote"] = out.yes_bid_close.eq(0) & out.yes_ask_close.eq(1)
    out["unconfirmed_side"] = out.yes_bid_close.eq(0) | out.yes_ask_close.eq(1)
    out["wide"] = out.spread.gt(rules.max_spread)
    use_quote = out.bid_ask_midpoint.notna() & ~out.wide & out.quote_age.le(rules.quote_max_minutes)
    use_trade = out.last_traded_price.notna() & out.trade_age_upper_bound.le(rules.trade_max_minutes)
    out["raw_probability"] = out.bid_ask_midpoint.where(use_quote, out.last_traded_price.where(use_trade))
    out["source"] = np.select([use_quote, use_trade], ["midpoint", "trade"], default="missing")
    out["price_age"] = out.quote_age.where(use_quote, out.trade_age_upper_bound.where(use_trade))
    out["stale"] = out.price_age.gt(rules.stale_minutes)
    return out.assign(ticker=row.ticker, low=row.low, high=row.high), diagnostic


def midpoints(low, high, scale=1.0):
    """Use a virtual tail bucket of the neighboring finite integer bucket's width."""
    outer = np.isinf(low) | np.isinf(high)
    centers = (low + high) / 2
    width = high[~outer] - low[~outer] + 1
    left, right = (width[0], width[-1]) if len(width) else (2., 2.)
    return np.where(np.isneginf(low), high - (scale * left - 1) / 2,
                    np.where(np.isposinf(high), low + (scale * right - 1) / 2, centers))


def build_market(lake, contracts, events, rules, *, first=None, last=None):
    """Return hourly contract prices and distributions, plus full-archive price provenance diagnostics."""
    root = Path(lake)
    groups = dict(iter(contracts.groupby("event_ticker")))
    candle_events = {p.parent.name[6:] for p in (root / "normalized/kalshi/candles").glob("series=*/event=*/rows.parquet")}
    trade_events = {p.parent.name[6:] for p in (root / "normalized/kalshi/trades").glob("series=*/event=*/rows.parquet")}
    snapshots, contract_prices, anomalies = [], [], []
    for event in events.itertuples(index=False):
        if event.event_ticker not in groups:
            continue
        group = groups[event.event_ticker]
        candles = details(root, event.event_ticker, "candles", CANDLE) if event.event_ticker in candle_events else pd.DataFrame(columns=CANDLE)
        trades = details(root, event.event_ticker, "trades", TRADE) if event.event_ticker in trade_events else pd.DataFrame(columns=TRADE)
        in_scope = event.eligible and (first is None or event.day >= first) and (last is None or event.day <= last)
        grid = hourly_grid(event.day, event.open_at, min(event.close_at, event.settlement_at)) if in_scope else pd.DatetimeIndex([], tz="UTC")
        histories = []
        for row in group.itertuples(index=False):
            h, d = contract_history(row, grid, candles, trades, rules)
            if not h.empty:
                histories.append(h)
            for col, message, resolution in (
                ("empty_quote_rows", "Archived candle has 0/1 quotes, implying a mechanical midpoint of 0.50.", "Reject quote and look up the last valid trade."),
                ("near_close_empty_rows", "0/1 candle occurs within one hour before close.", "Reject the midpoint and retain the diagnostic."),
                ("postsettlement_empty_rows", "0/1 candle is dated on or after official settlement.", "Reject all post-settlement prices."),
                ("one_sided_quote_rows", "A 0 bid or 1 ask has no archived size confirming executable liquidity.", "Use the last valid trade where available."),
                ("genuine_50c_trades", "Trade feed records an executed YES at 0.50.", "Keep as a trade candidate under normal availability rules."),
                ("invalid_quote_rows", "Candle has a missing, crossed, out-of-range, or empty quote.", "Reject the quote."),
            ):
                if d[col]:
                    anomalies.append(dict(day=event.day, event_ticker=event.event_ticker, ticker=row.ticker,
                                          anomaly=col, cause=message, resolution=resolution, occurrences=d[col],
                                          excludes_event=False))
            if in_scope and not (d["candle_rows"] or d["trade_rows"]):
                anomalies.append(dict(day=event.day, event_ticker=event.event_ticker, ticker=row.ticker,
                                      anomaly="missing_price_history", cause="No usable pre-close candle or trade rows.",
                                      resolution="Flag incomplete hourly distributions.", occurrences=1, excludes_event=False))
        if not histories:
            continue

        frame = pd.concat(histories, ignore_index=True).assign(day=event.day, event_ticker=event.event_ticker)
        by_issue = frame.groupby("issue_at", sort=False)
        frame["raw_sum"] = by_issue.raw_probability.transform("sum", min_count=1)
        frame["complete"] = by_issue.raw_probability.transform("count").eq(len(group)) & frame.raw_sum.gt(0)
        frame["probability"] = (frame.raw_probability / frame.raw_sum).where(frame.complete)
        # Compute tails once on the ordered event, where neighboring finite widths are meaningful.
        frame["midpoint_f"] = frame.ticker.map(dict(zip(group.ticker, midpoints(group.low.to_numpy(),
                                                                                group.high.to_numpy(), rules.tail_scale))))
        frame["wide_or_empty"] = frame.wide | frame.unconfirmed_side
        frame["trade_fallback"] = frame.source.eq("trade")
        frame["missing"] = frame.raw_probability.isna()
        frame["winning"] = frame.ticker.eq(event.winner)
        frame["terminal_yes_payout"] = frame.ticker.map(group.set_index("ticker").settlement_value)
        contract_prices.append(frame)

        quality = by_issue.agg(complete=("complete", "first"), raw_sum=("raw_sum", "first"),
                               market_age=("price_age", "max"), spread=("spread", "max"),
                               stale_contracts=("stale", "sum"), missing_contracts=("missing", "sum"),
                               trade_fallbacks=("trade_fallback", "sum"), wide_or_empty=("wide_or_empty", "sum"),
                               candle_volume=("volume", lambda s: s.sum(min_count=1)),
                               open_interest=("open_interest", lambda s: s.sum(min_count=1))).reset_index()
        # Partial volume/open-interest is reported with explicit coverage.
        listings = frame.sort_values(["issue_at", "low"])
        payload = listings.groupby("issue_at", sort=False).agg(
            probabilities=("probability", list), quote_coverage=("volume", "count"),
            open_interest_coverage=("open_interest", "count")).reset_index()
        quality = quality.merge(payload, on="issue_at", validate="one_to_one")
        quality["day"] = event.day
        quality["event_ticker"] = event.event_ticker
        snapshots.append(quality)

    if not snapshots:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(anomalies)
    hours = pd.concat(snapshots, ignore_index=True).merge(events, on=["day", "event_ticker"], validate="many_to_one")
    hours["day"] = hours.day.astype("string")
    local = hours.issue_at.dt.tz_convert(EASTERN)
    hours["issue_et"] = local
    hours["offset_et"] = local.dt.strftime("%z")
    hours["local_hour"] = local.dt.hour
    hours["hour"] = (local.dt.tz_localize(None).dt.normalize() - pd.to_datetime(hours.day)).dt.days * 24 + local.dt.hour
    hours["hours_to_close"] = (hours.close_at - hours.issue_at).dt.total_seconds() / 3600
    return hours, pd.concat(contract_prices, ignore_index=True), pd.DataFrame(anomalies)
