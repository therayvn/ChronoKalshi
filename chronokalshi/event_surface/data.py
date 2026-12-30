"""Minute-clock replay with separate quote, trade, and probability histories."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..conviction.dataset import market_paths
from ..conviction.weather import local_bounds, time
from ..mioe import HORIZONS
from ..mioe.data import maps_for_day, forecast_rows, save, tape_for, valid_quotes
from ..mioe.probability import coherent
from ..temperature import HIGH_COLUMNS

PARTITION = ["bucket", "ticker", "bucket_center", "bucket_low", "bucket_high",
             "bucket_lower_tail", "bucket_upper_tail"]
WEATHER = [HIGH_COLUMNS[0], "wx_KNYC_minute_max_so_far", "wx_KNYC_metar_max_so_far",
           "wx_KNYC_minute_temp_f", "wx_KNYC_metar_temp_f", "wx_KNYC_minute_trend_15",
           "wx_regime_heating", "wx_KNYC_metar_cloud_fraction", "nwp_disagreement"]
NWP = ("ifs", "aifs", "hrrr", "gfs", "rrfs", "gefs")
WEATHER += [f"nwp_{model}_{field}" for model in NWP
            for field in ("remaining_max", "release_age", "run_age", "run_revision", "temp_now")]


def event_clock(event, first):
    _, midnight = local_bounds(event.day)
    stop = min(event.trading_close, event.settled_at, midnight)
    return pd.date_range(first, stop, freq="1min", inclusive="left").as_unit("ns")


def minute_panel(event, dataset, paths, config, forecasts, support):
    day_file = dataset / "days" / event.day
    source = pd.read_parquet(day_file.with_suffix(".market.parquet"),
                             columns=["decision_at", "expected_settlement_minutes", *PARTITION])
    first = source.decision_at.min()
    opening = source.loc[source.decision_at.eq(first)].sort_values("bucket")
    n = len(opening)
    if n != event.buckets or opening.ticker.nunique() != n:
        raise ValueError(f"Invalid temperature partition for {event.day}")
    clock = event_clock(event, first)
    tapes = tape_for(event, opening.ticker, paths, config)
    quotes = [tape.quotes(clock.asi8, np.inf) for tape in tapes.values()]
    prints = [tape.last(clock.asi8, age=config["valuation_quote_age_minutes"])
              for tape in tapes.values()]
    raw_bid, raw_ask, volume, age = np.stack([row[0] for row in quotes], axis=1).transpose(2, 0, 1)
    quote_ns = np.stack([row[1] for row in quotes], axis=1)
    trade, trade_ns = (np.stack(values, axis=1) for values in zip(*prints, strict=True))
    good = valid_quotes(raw_bid, raw_ask)
    fresh = good & (age <= config["valuation_quote_age_minutes"])
    executable = good & (age <= config["execution_quote_age_minutes"])
    bid, ask = (np.where(fresh, side, np.nan) for side in (raw_bid, raw_ask))
    midpoint = (bid + ask) / 2
    reference = np.where(fresh, midpoint, trade)
    reference_ns = np.where(fresh, quote_ns, trade_ns)
    # Station highs are diagnostic readings. Bucket support comes from the contract partition.
    prob, _, compatible = coherent(reference, bid, ask, np.ones(reference.shape, dtype=bool))
    crazy8 = maps_for_day(event, clock, opening, forecasts, support,
                          config["forecast_age_minutes"])["crazy8"]
    expected = opening.expected_settlement_minutes.dropna()
    if expected.nunique() > 1:
        raise ValueError(f"Conflicting scheduled settlement clocks for {event.day}")
    close_left = (event.trading_close - clock).total_seconds().to_numpy() / 60
    elapsed = np.arange(len(clock))
    columns = dict(
        decision_at=clock.repeat(n), **{col: np.tile(opening[col], len(clock)) for col in PARTITION},
        scheduled_close_minutes=np.repeat(close_left, n),
        expected_settlement_minutes=np.repeat(expected.iloc[0] - elapsed if len(expected) else
                                               np.full(len(clock), np.nan), n),
        realized_settlement_minutes=np.repeat((event.settled_at - clock).total_seconds() / 60, n),
        win=np.tile(opening.ticker.eq(event.winner), len(clock)),
        quote_compatible=np.repeat(compatible, n),
    )
    for col, value in dict(raw_bid=raw_bid, raw_ask=raw_ask, quote_age=age, quote_ns=quote_ns,
                           exec_bid=np.where(executable, raw_bid, np.nan),
                           exec_ask=np.where(executable, raw_ask, np.nan),
                           volume_15=volume, trade=trade, trade_ns=trade_ns, midpoint=midpoint,
                           reference=reference, reference_ns=reference_ns, probability=prob,
                           crazy8=crazy8).items():
        columns[col] = value.ravel()
    # The historical archive contains no standing book depth.
    columns["depth"] = np.float32(np.nan)
    frame = pd.DataFrame(columns)
    floats = frame.select_dtypes("float64").columns
    frame[floats] = frame[floats].astype("float32")
    return frame


def weather_at(path, clock):
    columns = ["decision_at", *WEATHER]
    if not path.exists():
        return pd.DataFrame(np.nan, index=clock, columns=WEATHER)
    available = set(pq.read_schema(path).names)
    weather = pd.read_parquet(path, columns=[col for col in columns if col in available])
    weather["decision_at"] = time(weather.decision_at)
    return (weather.set_index("decision_at").sort_index().reindex(clock, method="ffill",
            tolerance=pd.Timedelta(minutes=5)).reindex(columns=WEATHER))


def build(root, dataset, output, settings, events, *, workers=4, rebuild=False):
    (output / "minutes").mkdir(parents=True, exist_ok=True)
    pending = [event for event in events.itertuples(index=False)
               if rebuild or not (output / "minutes" / f"{event.day}.parquet").exists()]
    if not pending:
        return
    paths = {kind: market_paths(root, kind) for kind in ("candles", "trades")}
    forecasts, support = forecast_rows(root)

    def write(event):
        panel = minute_panel(event, dataset, paths, settings["market"], forecasts, support)
        save(panel, output / "minutes" / f"{event.day}.parquet")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(write, pending), 1):
            if i == 1 or i % 100 == 0 or i == len(pending):
                print(f"Built {i}/{len(pending)} minute panels", flush=True)


def forward(values, horizon):
    result = np.full_like(values, np.nan, dtype=float)
    result[:-horizon] = values[horizon:]
    return result


def lagged(values, horizon):
    return forward(values[::-1], horizon)[::-1]


def endpoint_moves(probability, reference, midpoint, stamps, horizon, min_coverage=2/3):
    """Require evidence at both endpoints and record comparable raw changes separately."""
    observed = np.isfinite(reference)
    adequate = observed.mean(axis=1) >= min_coverage
    v = forward(probability, horizon)
    next_stamp = forward(stamps, horizon)
    refreshed = observed & (next_stamp > stamps) & np.isfinite(forward(reference, horizon))
    usable = adequate & (forward(adequate, horizon) == 1) & refreshed.any(axis=1)
    coherent_move = np.where(usable[:, None], v - probability, np.nan)
    # A fresh quote that is unchanged in price still contributes a valid zero.
    midpoint_move = np.where(refreshed, forward(midpoint, horizon) - midpoint, np.nan)
    same_source = np.isfinite(midpoint) == (forward(np.isfinite(midpoint), horizon) == 1)
    raw_move = np.where(refreshed & same_source, forward(reference, horizon) - reference, np.nan)
    return coherent_move, midpoint_move, raw_move


def export_changes(output, days, *, stride=15, min_coverage=2/3, workers=4, rebuild=False):
    """Materialize all exact-horizon labels on the study's decision grid."""
    target = output / "changes"
    target.mkdir(parents=True, exist_ok=True)

    def write(day):
        path = target / f"{day}.parquet"
        if path.exists() and not rebuild:
            return
        columns = ["decision_at", "bucket", "ticker", "probability", "reference", "midpoint",
                   "reference_ns", "crazy8"]
        panel = pd.read_parquet(output / "minutes" / f"{day}.parquet", columns=columns)
        n = panel.bucket.nunique()
        clock = pd.DatetimeIndex(panel.decision_at.iloc[::n])
        selected = clock.minute % stride == 0
        probability, reference, midpoint, stamps, crazy = (
            panel[col].to_numpy().reshape(-1, n) for col in columns[3:])
        p = probability.astype(float)
        p /= p.sum(axis=1, keepdims=True)
        data = {}
        for horizon in HORIZONS:
            changes = endpoint_moves(p, reference, midpoint, stamps, horizon, min_coverage)
            for name, values in zip(("coherent", "quote_mid", "same_source"), changes, strict=True):
                data[f"{name}_{horizon}m"] = values[selected].astype("float32").ravel()
        data["crazy8_revision_30m"] = (crazy - lagged(crazy, 30))[selected].astype("float32").ravel()
        base = panel.loc[np.repeat(selected, n), columns[:3]].reset_index(drop=True)
        save(base.join(pd.DataFrame(data)), path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(write, days):
            pass
