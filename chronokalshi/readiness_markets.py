"""Audit exchange observations and reconcile KNYC climate and settlement labels."""

from collections import Counter
import re

import numpy as np
import pandas as pd
from pyarrow import ArrowInvalid

from .features import MINUTE_SOURCES, read_files, weather_day

SERIES = ("KXHIGHNY", "HIGHNY", "KXTEMPNYCH", "KXTEMPNYCHS")


def bracket(row):
    """Return inclusive integer Fahrenheit bounds and their provenance."""
    low, high = row.floor_strike_numeric, row.cap_strike_numeric
    if str(row.strike_type) == "greater" and pd.notna(low):
        return np.floor(low) + 1, np.inf, "api"
    if str(row.strike_type) == "less" and pd.notna(high):
        return -np.inf, np.ceil(high) - 1, "api"
    if str(row.strike_type) == "between" and pd.notna(low) and pd.notna(high):
        return np.ceil(low), np.floor(high), "api"
    text = str(row.yes_sub_title).replace("−", "-").lower()
    nums = [float(x) for x in re.findall(r"(?<!\d)-?\d+(?:\.\d+)?", re.sub(r"(?<=\d)-(?=\d)", " to ", text))]
    if len(nums) == 1 and "or higher" in text:
        return np.ceil(nums[0]), np.inf, "subtitle"
    if len(nums) == 1 and "or lower" in text:
        return -np.inf, np.floor(nums[0]), "subtitle"
    if len(nums) == 2 and ("to" in text or "between" in text or "-" in text):
        return np.ceil(nums[0]), np.floor(nums[1]), "subtitle"
    return np.nan, np.nan, "unresolved"


def market_audit(root):
    base = root / "normalized/kalshi"
    coverage, snapshot_rows, quality = [], [], []
    details = {}
    for series in SERIES:
        markets = read_files((base / "markets" / f"series={series}").glob("rows.parquet"))
        if markets.empty:
            continue
        events = markets.groupby("event_ticker")
        event_times = dict(iter(markets[["event_ticker", "ticker", "open_time", "close_time"]].groupby("event_ticker")))
        counts = Counter()
        counts["contract_open_after_close"] = int(markets.open_time.gt(markets.close_time).sum())
        counts["contract_before_creation"] = int(markets.created_time.gt(markets.close_time).sum())
        counts["missing_contract_day"] = int(markets.contract_day.isna().sum())
        counts["duplicate_contract_ticker"] = int(markets.ticker.duplicated().sum())
        counts["missing_contract_rules"] = int(markets.rules_primary.isna().sum())
        counts["settled_missing_numeric_underlying"] = int((markets.result.isin(["yes", "no"]) & markets.expiration_value_numeric.isna()).sum())
        counts["events_with_conflicting_underlyings"] = int(events.expiration_value_numeric.nunique().gt(1).sum())
        counts["rows"] = len(markets)
        coverage.append(dict(series=series, product="contracts", **counts, events=events.ngroups,
                             first=markets.open_time.min(), last=markets.open_time.max()))
        if series in {"KXHIGHNY", "HIGHNY"}:
            for event, group in events:
                bounds = pd.DataFrame([bracket(row) for row in group.itertuples(index=False)],
                                      index=group.ticker, columns=["low", "high", "source"]).sort_values("low")
                low, high = bounds.low.to_numpy(), bounds.high.to_numpy()
                shape = (not bounds[["low", "high"]].isna().any().any() and (low <= high).all()
                         and low[0] == -np.inf and high[-1] == np.inf
                         and np.array_equal(low[1:], high[:-1] + 1))
                values = group.expiration_value_numeric.dropna().unique()
                outcomes = group.set_index("ticker").result.reindex(bounds.index)
                if shape and len(values) == 1 and outcomes.isin(["yes", "no"]).all():
                    expected_yes = (low <= values[0]) & (values[0] <= high)
                    result_disagrees = bool((expected_yes != outcomes.eq("yes").to_numpy()).any())
                else:
                    result_disagrees = None
                details[series, event] = dict(series=series, event_ticker=event, day=group.contract_day.iloc[0],
                    contract_count=len(group), exhaustive_integer_strikes=shape, result_disagrees=result_disagrees,
                    subtitle_strikes=int(bounds.source.eq("subtitle").sum()))
        for product, time, keys, columns in (
            ("candles", "candle_end_at", ["ticker", "period_minutes", "candle_end_at"],
             ["price_close", "price_previous", "yes_bid_close", "yes_ask_close", "volume", "open_interest"]),
            ("trades", "created_time", ["trade_id"], ["yes_price_dollars", "no_price_dollars", "count_fp"]),
        ):
            event_count = 0
            counts = Counter()
            begins, ends = [], []
            for path in (base / product / f"series={series}").glob("event=*/rows.parquet"):
                try:
                    frame = read_files([path], list(dict.fromkeys([*keys, "ticker", time, *columns])))
                except (ArrowInvalid, OSError):
                    counts["unreadable_partitions"] += 1
                    continue
                event = path.parent.name[6:]
                event_count += 1
                counts["rows"] += len(frame)
                counts["duplicates"] += int(frame.duplicated(keys).sum())
                event_markets = event_times.get(event)
                if event_markets is None:
                    counts["unmapped_ticker"] += len(frame)
                    continue
                timing = frame[["ticker", time]].merge(event_markets, on="ticker", how="left", indicator=True)
                counts["unmapped_ticker"] += int(timing["_merge"].ne("both").sum())
                if product == "trades":
                    counts["trades_outside_open_close"] += int((timing[time].lt(timing.open_time) | timing[time].gt(timing.close_time)).sum())
                begins.append(frame[time].min())
                ends.append(frame[time].max())
                for column in columns:
                    counts["with_" + column] += int(frame[column].notna().sum())
                    values = pd.to_numeric(frame[column], errors="coerce")
                    if column.startswith(("price_", "yes_", "no_")):
                        counts["out_of_range_prices"] += int((values.notna() & ~values.between(0, 1)).sum())
                if product == "candles":
                    counts["trade_backed_close"] += int((frame.price_close.notna() & frame.volume.gt(0)).sum())
                    counts["previous_reference_only"] += int((frame.price_close.isna() & frame.price_previous.notna()).sum())
                terms = details.get((series, event))
                if product == "candles" and terms and terms["exhaustive_integer_strikes"]:
                    quote = frame.loc[frame.yes_bid_close.between(0, 1) & frame.yes_ask_close.between(0, 1)
                                      & frame.yes_bid_close.le(frame.yes_ask_close)
                                      & frame.ticker.isin(event_markets.ticker)].copy()
                    quote = quote.drop_duplicates(keys)
                    by_time = quote.groupby([time, "period_minutes"]).agg(
                        contracts=("ticker", "nunique"), bid_sum=("yes_bid_close", "sum"), ask_sum=("yes_ask_close", "sum"))
                    complete = by_time.loc[by_time.contracts.eq(terms["contract_count"])].copy()
                    consistent = complete.bid_sum.le(1 + 1e-8) & complete.ask_sum.ge(1 - 1e-8)
                    issue = pd.to_datetime(terms["day"], utc=True, errors="coerce") + pd.Timedelta(hours=12)
                    before_issue = complete.index.get_level_values(time) <= issue
                    snapshot_rows.append(dict(series=series, event_ticker=event, day=terms["day"],
                                              complete_quote_times=len(complete), feasible_quote_times=int(consistent.sum()),
                                              feasible_at_or_before_issue=int((consistent & before_issue).sum())))
            coverage.append(dict(series=series, product=product, **counts, events=event_count,
                                 first=pd.Series(begins).min() if begins else pd.NaT,
                                 last=pd.Series(ends).max() if ends else pd.NaT))
        if series in {"KXTEMPNYCH", "KXTEMPNYCHS"}:
            index = read_files((base / "official_index" / f"series={series}").glob("rows.parquet"))
            if not index.empty:
                coverage.append(dict(series=series, product="contract-hour reference", rows=len(index),
                    events=index.event_ticker.nunique(), first=index.event_at.min(), last=index.event_at.max()))
        if series == "KXTEMPNYCHS":
            reconstructed = read_files((root / "derived/index/reconstructed").glob("month=*/rows.parquet"))
            if not index.empty and not reconstructed.empty:
                compare = index[["event_at", "value_f"]].merge(reconstructed[["event_at", "value_f", "members_present"]],
                    on="event_at", how="left", suffixes=("_official", "_research"))
                compare["difference_f"] = compare.value_f_research - compare.value_f_official
                quality.append(compare)
    scopes = pd.DataFrame(details.values())
    if snapshot_rows:
        scopes = scopes.merge(pd.DataFrame(snapshot_rows), on=["series", "event_ticker", "day"], how="left")
    return pd.DataFrame(coverage), scopes, pd.concat(quality, ignore_index=True) if quality else pd.DataFrame()


def daily_reconciliation(root):
    def load(pattern, columns):
        return read_files(sorted(root.glob(pattern)), columns)

    cli = load("normalized/daily/source=nws_cli/year=*/rows.parquet", ["day", "max_f", "issued_at", "product_id"])
    cli = cli.dropna(subset=["max_f", "issued_at"]).sort_values(["issued_at", "product_id"])
    official = cli.groupby("day").agg(cli_first_f=("max_f", "first"), cli_final_f=("max_f", "last"),
        cli_issues=("max_f", "size"), cli_first_issued_at=("issued_at", "first"), cli_final_issued_at=("issued_at", "last"),
        cli_final_product_id=("product_id", "last"))
    ghcn = load("normalized/daily/source=noaa_ghcn_daily/year=*/rows.parquet", ["day", "max_f"])
    sampled = load("derived/targets/sampled_daily/month=*/rows.parquet", ["day", "max_f", "samples"])
    settlements = load("normalized/kalshi/settled_daily_max/series=KXHIGHNY/rows.parquet",
                       ["day", "value_f", "event_ticker", "listed_series_ticker", "settlement_at", "contract_terms_url"])
    as_of = cli.merge(settlements[["day", "settlement_at"]], on="day", how="inner")
    as_of = as_of.loc[as_of.issued_at.le(as_of.settlement_at)].drop_duplicates("day", keep="last").set_index("day")
    official = official.join(as_of[["max_f", "issued_at", "product_id"]].rename(columns={"max_f": "cli_at_settlement_f",
        "issued_at": "cli_at_settlement_issued_at", "product_id": "cli_at_settlement_product_id"}))
    native = []
    paths = [p for source in reversed(MINUTE_SOURCES) for p in sorted(
        root.glob(f"normalized/observations/source={source}/station=KNYC/month=*/rows.parquet"))]
    for month in sorted({path.parent.name for path in paths}):
        frame = read_files((path for path in paths if path.parent.name == month), ["observed_at", "temp_f"])
        frame = frame.dropna().drop_duplicates("observed_at")
        if not frame.empty:
            native.append(frame.groupby(weather_day(pd.DatetimeIndex(frame.observed_at))).temp_f.agg(["max", "count"]))
    daily_native = pd.concat(native).groupby(level=0).agg(native_max_f=("max", "max"), native_minutes=("count", "sum"))
    output = official.join(ghcn.set_index("day").rename(columns={"max_f": "ghcn_max_f"}), how="outer")
    output = output.join(sampled.set_index("day").rename(columns={"max_f": "sampled_max_f", "samples": "sampled_reports"}), how="outer")
    output = output.join(daily_native, how="outer")
    output = output.join(settlements.set_index("day").rename(columns={"value_f": "settlement_f"}), how="outer")
    output.index.name = "day"
    output["native_fraction"] = output.native_minutes / 1440
    output["settlement_minus_cli_f"] = output.settlement_f - output.cli_final_f
    output["settlement_minus_asof_cli_f"] = output.settlement_f - output.cli_at_settlement_f
    output["native_minus_cli_f"] = output.native_max_f - output.cli_final_f
    output["ghcn_minus_cli_f"] = output.ghcn_max_f - output.cli_final_f
    return settlement_timing(root, output.reset_index())


def settlement_timing(root, daily):
    """Attach the climate observation window and the exchange timings separately."""
    output = daily.copy()
    output["climate_start_at"] = pd.to_datetime(output.day, utc=True, errors="coerce") + pd.Timedelta(hours=5)
    output["climate_end_at"] = output.climate_start_at + pd.Timedelta(days=1)
    path = root / "normalized/kalshi/markets/series=KXHIGHNY/rows.parquet"
    if path.exists() and "market_last_close_at" not in output:
        markets = read_files([path], ["event_ticker", "open_time", "close_time"])
        times = markets.groupby("event_ticker").agg(market_first_open_at=("open_time", "min"),
                                                    market_last_close_at=("close_time", "max"))
        output = output.merge(times, on="event_ticker", how="left", validate="many_to_one")
    output["settlement_whole_f_observed"] = output.settlement_f.eq(output.settlement_f.round()).astype("boolean").where(
        output.settlement_f.notna())
    return output
