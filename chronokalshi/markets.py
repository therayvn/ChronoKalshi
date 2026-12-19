"""Historical, public Kalshi market datasets."""

import json
import re

import pandas as pd

from .observations import run_jobs
from .store import read_json, utc

KALSHI = "https://external-api.kalshi.com/trade-api/v2"
SOURCE = "kalshi"
INDEX_SERIES = "KXTEMPNYCHS"
HOURLY_REFERENCE_SERIES = {"KXTEMPNYCH", INDEX_SERIES}
DAILY_SERIES = {"KXHIGHNY", "HIGHNY"}
MARKET_TIMES = [
    "created_time", "open_time", "close_time", "expiration_time", "expected_expiration_time",
    "latest_expiration_time", "settlement_ts", "updated_time", "occurrence_datetime",
]


def api(lake, endpoint, params=None, *, refresh=False, optional=()):
    raw, ingested = lake.fetch(SOURCE, KALSHI + endpoint, params, ext="json",
                               refresh=refresh, optional=optional, validate=read_json)
    return (read_json(raw), ingested) if raw else (None, None)


def pages(lake, endpoint, field, params, *, refresh=False, refresh_first=False):
    seen = set()
    query = params.copy()
    while True:
        payload, timestamp = api(lake, endpoint, query, refresh=refresh or (refresh_first and not seen))
        rows = payload.get(field)
        if not isinstance(rows, list):
            raise ValueError(f"Missing {field} in {endpoint}")
        yield rows, timestamp
        cursor = payload.get("cursor")
        if not cursor:
            return
        if cursor in seen:
            raise ValueError(f"Repeated cursor on {endpoint}")
        seen.add(cursor)
        query["cursor"] = cursor


def market_event_times(event_ticker, series):
    token = event_ticker[len(series)+1:]
    match = re.fullmatch(r"(\d{2}[A-Z]{3}\d{2})(?:(\d{2})(EST|EDT)?)?", token)
    if not match:
        return None, pd.NaT
    day = pd.to_datetime(match[1], format="%y%b%d", errors="coerce")
    if pd.isna(day):
        return None, pd.NaT
    if match[2] is None or int(match[2]) > 23:
        return day.date().isoformat(), pd.NaT
    # Exchange terms default to the earlier occurrence of an ambiguous clock hour.
    event_time = (
        (day + pd.Timedelta(hours=int(match[2])))
        .tz_localize("America/New_York", ambiguous=match[3] != "EST", nonexistent="NaT").tz_convert("UTC")
    )
    return day.date().isoformat(), event_time


def scalarize(rows):
    return pd.DataFrame([
        {k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
         for k, v in row.items()} for row in rows
    ])


def contract_dates(frame):
    frame["listed_series_ticker"] = frame["event_ticker"].str.split("-", n=1).str[0]
    dates = [market_event_times(ticker, listed) for ticker, listed in
             zip(frame["event_ticker"], frame["listed_series_ticker"])]
    frame["contract_day"] = [item[0] for item in dates]
    frame["index_event_at"] = utc([item[1] for item in dates])
    return frame


def _metadata(lake, series, refresh):
    series_payload, fetched = api(lake, f"/series/{series}", refresh=refresh)
    spec = series_payload["series"]
    rules_url = spec.get("contract_terms_url")
    rules_file = None
    if rules_url:
        def pdf_guard(path):
            with path.open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise ValueError("Contract rules response is not a PDF")
        path, _ = lake.fetch("kalshi_terms", rules_url, ext="pdf", optional=(404,),
                             refresh=refresh, validate=pdf_guard)
        if path:
            rules_file = path.relative_to(lake.root).as_posix()
    frame = scalarize([spec]).assign(ingested_at=utc(fetched), rules_file=rules_file)
    lake.write(f"normalized/kalshi/series/series={series}/rows.parquet", frame, ["ticker"])
    return rules_url, rules_file


def inventory(lake, config, series_list=None, *, refresh=False):
    api(lake, "/historical/cutoff", refresh=True)
    api(lake, "/series", {"category": "Climate and Weather"}, refresh=refresh)
    choices = series_list or config["kalshi"]["series"]

    def collect(series):
        rules_url, rules_file = _metadata(lake, series, refresh)
        terms = {series: (rules_url, rules_file)}
        for endpoint, field, id_col, limit in (
            ("/markets", "markets", "ticker", 1000),
            ("/historical/markets", "markets", "ticker", 1000),
            ("/events", "events", "event_ticker", 200),
        ):
            tier = "historical" if endpoint.startswith("/historical") else "current"

            def save_page(rows, fetched):
                frame = scalarize(rows).assign(series_ticker=series, ingested_at=utc(fetched), api_tier=tier)
                frame["listed_series_ticker"] = frame["event_ticker"].str.split("-", n=1).str[0]
                if field == "markets":
                    for column in MARKET_TIMES:
                        frame[column] = utc(frame[column]) if column in frame else pd.NaT
                    contract_dates(frame)
                    for listed in frame["listed_series_ticker"].unique():
                        if listed not in terms:
                            terms[listed] = _metadata(lake, listed, refresh)
                    frame["contract_terms_url"] = frame["listed_series_ticker"].map(lambda listed: terms[listed][0])
                    frame["rules_file"] = frame["listed_series_ticker"].map(lambda listed: terms[listed][1])
                    for column in ("floor_strike", "cap_strike", "settlement_value_dollars",
                                   "expiration_value", "volume_fp", "open_interest_fp",
                                   "yes_bid_dollars", "yes_ask_dollars"):
                        if column in frame:
                            frame[column + "_numeric"] = pd.to_numeric(frame[column], errors="coerce")
                loc = f"normalized/kalshi/{field}/series={series}/rows.parquet"
                lake.write(loc, frame, [id_col])

            for rows, fetched in pages(lake, endpoint, field, {"series_ticker": series, "limit": limit},
                                       refresh=refresh, refresh_first=True):
                if rows:
                    save_page(rows, fetched)
        lake.checkpoint(SOURCE, f"inventory_{series}", series=series)

    return run_jobs(lake, SOURCE, ((series,) for series in choices), collect, 3)


def reindex_contracts(lake):
    """Refresh alias, contract date and settlement time fields from local inventory."""
    terms = {}
    for path in (lake.root / "normalized/kalshi/series").glob("series=*/rows.parquet"):
        row = pd.read_parquet(path).iloc[0]
        terms[row["ticker"]] = (row.get("contract_terms_url"), row.get("rules_file"))
    for path in (lake.root / "normalized/kalshi/markets").glob("series=*/rows.parquet"):
        frame = contract_dates(pd.read_parquet(path))
        for ticker, (url, file) in terms.items():
            matches = frame["listed_series_ticker"].eq(ticker)
            if isinstance(url, str):
                frame.loc[matches, "contract_terms_url"] = url
            if isinstance(file, str):
                frame.loc[matches, "rules_file"] = file
        lake.write(path.relative_to(lake.root), frame, ["ticker"], replace=True)
    settlement_values(lake)


def candle_frame(rows, market, series, fetched, interval):
    if not rows:
        return pd.DataFrame()
    frame = pd.json_normalize(rows, sep="_")
    for name in frame:
        if name.startswith(("price_", "yes_bid_", "yes_ask_", "open_interest", "volume")):
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame["candle_end_at"] = pd.to_datetime(frame["end_period_ts"], unit="s", utc=True)
    frame["period_minutes"] = interval
    frame["ticker"] = market
    frame["series_ticker"] = series
    frame["ingested_at"] = utc(fetched)
    return frame


def ingest_market_details(lake, config, series_list=None, *, start=None, end=None, refresh=False,
                          trades=True, candles=True, interval=1, event_tickers=None):
    settings = config["kalshi"]
    start, end = utc(start or settings["start"]), utc(end or settings["end"])
    cutoff, _ = api(lake, "/historical/cutoff", refresh=True)
    trade_cutoff = utc(cutoff["trades_created_ts"])
    choices = series_list or settings["series"]

    def save(frame, group, kind, keys):
        if frame.empty:
            return
        series, event_ticker = group
        lake.write(f"normalized/kalshi/{kind}/series={series}/event={event_ticker}/rows.parquet", frame, keys)

    def collect(series, event, frame):
        group = (series, event)
        if candles:
            key = f"candles_{event}_{interval}_{start:%Y%m%d}_{end:%Y%m%d}"
            if refresh or not lake.done(SOURCE, key):
                lower = max(start, frame["open_time"].min())
                upper = min(end - pd.Timedelta(seconds=1), frame["close_time"].max())
                tickers = frame["ticker"].tolist()
                rows_count = 0
                for offset in range(0, len(tickers), 10):
                    tickers_batch = tickers[offset:offset+10]
                    per_window = min(4800, 9000 // len(tickers_batch)) * interval
                    cursor = lower
                    while cursor <= upper:
                        stop = min(upper, cursor + pd.Timedelta(minutes=per_window))
                        params = dict(market_tickers=",".join(tickers_batch), start_ts=int(cursor.timestamp()),
                                      end_ts=int(stop.timestamp()), period_interval=interval)
                        response, fetched = api(lake, "/markets/candlesticks", params, refresh=refresh)
                        returned = {item["market_ticker"]: item["candlesticks"] for item in response["markets"]}
                        blocks = []
                        for ticker in tickers_batch:
                            if ticker not in returned:
                                fallback, at = api(
                                    lake, f"/historical/markets/{ticker}/candlesticks",
                                    {k: v for k, v in params.items() if k != "market_tickers"},
                                    refresh=refresh, optional=(404,),
                                )
                                if fallback is None:
                                    raise ValueError(f"No candle response for {ticker}")
                                blocks.append(candle_frame(fallback["candlesticks"], ticker, series, at, interval))
                            else:
                                blocks.append(candle_frame(returned[ticker], ticker, series, fetched, interval))
                        block = pd.concat(blocks, ignore_index=True)
                        save(block, group, "candles", ["ticker", "candle_end_at", "period_minutes"])
                        rows_count += len(block)
                        cursor = stop + pd.Timedelta(seconds=1)
                lake.checkpoint(SOURCE, key, rows=rows_count, series=series, event=event)
        if trades:
            for row in frame.itertuples(index=False):
                if getattr(row, "volume_fp_numeric", None) == 0 and row.close_time < end and row.status in {
                    "settled", "finalized", "determined",
                }:
                    continue
                key = f"trades_{row.ticker}_{start:%Y%m%d}_{end:%Y%m%d}"
                if not refresh and lake.done(SOURCE, key):
                    continue
                lower = max(start, row.open_time)
                upper = min(end - pd.Timedelta(seconds=1), row.close_time)
                count = 0
                for endpoint, low, high in (
                    ("/historical/trades", lower, min(upper, trade_cutoff)),
                    ("/markets/trades", max(lower, trade_cutoff), upper),
                ):
                    if pd.isna(low) or pd.isna(high) or low > high:
                        continue
                    params = dict(ticker=row.ticker, limit=1000, min_ts=int(low.timestamp()), max_ts=int(high.timestamp()))
                    for trade_rows, fetched in pages(lake, endpoint, "trades", params, refresh=refresh):
                        if trade_rows:
                            result = scalarize(trade_rows).assign(series_ticker=series, ingested_at=utc(fetched))
                            result["created_time"] = utc(result["created_time"])
                            result = result.loc[result["created_time"].between(start, end, inclusive="left")].copy()
                            for name in ["count_fp", "yes_price_dollars", "no_price_dollars"]:
                                if name in result:
                                    result[name] = pd.to_numeric(result[name], errors="coerce")
                            save(result, group, "trades", ["trade_id"])
                            count += len(result)
                lake.checkpoint(SOURCE, key, rows=count, series=series, event=event)

    jobs = []
    for series in choices:
        path = lake.root / f"normalized/kalshi/markets/series={series}/rows.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        frame = frame.loc[frame["open_time"].lt(end) & frame["close_time"].ge(start)]
        if event_tickers:
            frame = frame.loc[frame.event_ticker.isin(event_tickers)]
        for event, group in frame.sort_values("close_time", ascending=False).groupby("event_ticker", sort=False):
            jobs.append((series, event, group))
    return run_jobs(lake, SOURCE, jobs, collect, settings["workers"])


def settlement_values(lake):
    """Extract contract-reported underlying values with event-level consensus."""
    for series in sorted(DAILY_SERIES | HOURLY_REFERENCE_SERIES):
        path = lake.root / f"normalized/kalshi/markets/series={series}/rows.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        if "expiration_value_numeric" not in frame:
            continue
        settled = frame.dropna(subset=["expiration_value_numeric"]).copy()
        pieces = []
        for event, group in settled.groupby("event_ticker"):
            values = group["expiration_value_numeric"].unique()
            row = group.iloc[0]
            if len(values) != 1:
                lake.log("inconsistent", source=SOURCE, event=event, underlying_values=values.tolist())
                continue
            pieces.append(dict(
                event_ticker=event, series_ticker=series, day=row["contract_day"],
                listed_series_ticker=row.get("listed_series_ticker", series),
                event_at=row["index_event_at"], value_f=float(values[0]),
                underlying_observed_at=pd.NaT,
                settlement_at=group["settlement_ts"].min(), ingested_at=group["ingested_at"].max(),
                available_market_count=len(group), contract_terms_url=row["contract_terms_url"],
                source="kalshi_contract_expiration_value", rules_primary=row["rules_primary"],
                reference_provider={"KXTEMPNYCH": "contract-listed AccuWeather point",
                                    INDEX_SERIES: "contract-listed NYC Weather Index"}.get(series, "contract-listed climate source"),
            ))
        if pieces:
            table = "official_index" if series in HOURLY_REFERENCE_SERIES else "settled_daily_max"
            lake.write(f"normalized/kalshi/{table}/series={series}/rows.parquet",
                       pd.DataFrame(pieces), ["event_ticker"], replace=True)
