"""Compare Central Park forecasts and replay one HRRR fit at three update cadences."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from xgboost import XGBRegressor

from ..hrrr_native import EXTENDED_CYCLES, GRIB_SOURCE
from ..hrrr_zarr import SOURCE as ZARR_SOURCE
from . import data, full_gnn
from .clock_blend import CRAZY8, SmoothClockBlend, pool_pair
from .crazy8_benchmark import STATIC, read_benchmark
from .distributions import settlement_bins
from .extended_metrics import block_indices, interval
from .full_gnn_nwp import HOUR, Schema, Trajectory, clock_features, partitions
from .full_gnn_report import score
from .ifs_run import observation_delay
from .market_evaluation import MARKET, score_distributions
from .models import apply_residual_samples, fit_residual_samples
from .nwp import extreme

LOG = logging.getLogger(__name__)
KEY = ["day", "issue_at"]
TEMP = "temperature_2m"
CADENCES = (12, 6, 1)
RAW_HRRR = "Raw HRRR"
MODELS = ("Static GNN", "IFS Crazy 8", "IFS Full GNN", "HRRR Crazy 8", "HRRR Full GNN", RAW_HRRR)


class HRRRArchive:
    """Load native deterministic temperature in a run/lead/station grid."""

    def __init__(self, lake, stations, first, last, lag_hours):
        if not np.isfinite(lag_hours) or lag_hours < 0:
            raise ValueError("HRRR publication lag must be finite and nonnegative")
        self.schema = Schema(tuple(stations), ("hrrr",), (TEMP,))
        if stations[0] != "KNYC":
            raise ValueError("KNYC must be the first station, as in the IFS benchmark")
        self.lag = pd.Timedelta(hours=lag_hours)
        self.lag_hours = lag_hours
        parts = []
        keys = ["init_at", "lead_minutes", "station"]
        # An existing Zarr temperature takes precedence over the GRIB backfill.
        for source in (ZARR_SOURCE, GRIB_SOURCE):
            for path in partitions(lake, source, "hrrr", first, last):
                if "temp_f" not in pq.read_schema(path).names:
                    continue
                rows = pd.read_parquet(path, columns=[*keys, "temp_f", "valid_at"], filters=[
                    ("station", "in", list(stations)), ("member", "==", "deterministic"),
                    ("product", "==", "native_forecast"),
                ])
                rows = rows.loc[rows.init_at.between(first, last) & np.isfinite(rows.temp_f)]
                max_lead = np.where(rows.init_at.dt.hour.isin(EXTENDED_CYCLES), 48, 18)
                if (rows.init_at.ne(rows.init_at.dt.floor("h")) | rows.lead_minutes.mod(60).ne(0) |
                    rows.lead_minutes.lt(0) | rows.lead_minutes.gt(max_lead * 60) |
                    rows.valid_at.ne(rows.init_at + pd.to_timedelta(rows.lead_minutes, unit="m"))).any():
                    raise ValueError(f"Invalid native HRRR initialization or lead in {path}")
                parts.append(rows[[*keys, "temp_f"]])
        self.inits = pd.DatetimeIndex([], tz="UTC")
        self.grid = np.empty((0, 49, len(stations)), dtype="float32")
        if parts:
            rows = pd.concat(parts, ignore_index=True).drop_duplicates(keys)
            self.inits = pd.DatetimeIndex(rows.init_at.unique()).sort_values().as_unit("ns")
            self.grid = np.full((len(self.inits), 49, len(stations)), np.nan, dtype="float32")
            self.grid[self.inits.get_indexer(rows.init_at), rows.lead_minutes.to_numpy() // 60,
                      pd.Index(stations).get_indexer(rows.station)] = rows.temp_f

    def select(self, issues, cadence):
        expected = (pd.DatetimeIndex(issues) - self.lag).floor(f"{cadence}h").as_unit("ns")
        return self.inits.get_indexer(expected)

    def values(self, selected, valid):
        values = np.full((*valid.shape, self.grid.shape[-1]), np.nan, dtype="float32")
        known = selected >= 0
        leads = (valid[known] - self.inits.asi8[selected[known], None]) // HOUR.value
        inside = (leads >= 0) & (leads < self.grid.shape[1])
        values[known] = np.where(inside[..., None], self.grid[selected[known, None], leads.clip(0, 48)], np.nan)
        return values


class HRRRProvider:
    source = "NOAA native HRRR"

    def __init__(self, archive, selected):
        self.archive, self.selected, self.schema = archive, selected, archive.schema
        self.bias = f"Estimated publication at initialization + {archive.lag_hours:g} hours."

    def get(self, frame, hours=24):
        times = clock_features(frame, hours)
        selected = self.selected[frame.index]
        known = selected >= 0
        init = np.full(len(frame), np.datetime64("NaT"), dtype="datetime64[ns]")
        init[known] = self.archive.inits.to_numpy(dtype="datetime64[ns]")[selected[known]]
        release = init + self.archive.lag.to_timedelta64()
        age = (frame.issue_at.to_numpy(dtype="datetime64[ns]") - init) / np.timedelta64(1, "h")
        values = self.archive.values(selected, times[0]).transpose(0, 2, 1)
        return Trajectory(values[..., None, None], *times, age[:, None], init[:, None], release[:, None],
                          np.where(known, "estimated", "missing")[:, None])

    def tabular(self, rows):
        selected = self.selected[rows.index]
        issue = pd.DatetimeIndex(rows.issue_at).as_unit("ns").asi8
        start = pd.DatetimeIndex(rows.start_at).as_unit("ns").asi8
        at = issue // HOUR.value * HOUR.value
        current = self.archive.values(selected, at[:, None] - HOUR.value * np.array([0, 3]))
        daily = self.archive.values(selected, start[:, None] + HOUR.value * np.arange(24))[:, :, 0]
        path = self.get(rows)
        future = path.mask[..., 0, 0]
        init = pd.to_datetime(path.initialization_at[:, 0], utc=True)
        native_max = np.where(init.hour.isin(EXTENDED_CYCLES), 48, 18)
        expected = path.lead_hours[..., 0] <= native_max[:, None]
        anchors = extreme(daily, "max", axis=1)
        # Accept the short native horizon, but require all station temperatures within it.
        complete = (future | ~expected[:, None, :]).all(axis=(1, 2)) & expected.any(axis=1)
        covered = complete & np.isfinite(anchors)
        return rows.assign(
            hrrr_init=init, hrrr_release=pd.to_datetime(path.available_at[:, 0], utc=True),
            hrrr_age=path.initialization_age[:, 0], hrrr_anchor=anchors, hrrr_eligible=covered,
            hrrr_forward=future[:, 0].sum(axis=1), hrrr_day_leads=np.isfinite(daily).sum(axis=1),
            hrrr_tendency_3h=current[:, 0, 0] - current[:, 1, 0],
            hrrr_recent_residual=rows.KNYC__temp_f.to_numpy() - current[:, 0, 0],
            **{f"hrrr_temp_{station}": current[:, 0, j] for j, station in enumerate(self.schema.stations)},
        )


def prepare(lake, reference, settings, *, train_start, validation_start, test_start):
    settings = settings | {"validation_start": validation_start, "test_start": test_start}
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, train_start, settings["end"], "max")
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = observation_delay(frame, tuple(geo.station), settings)
    frame = data.add_labels(data.shared_features(frame, geo, edges), data.cli_labels(lake, "max"))
    frame["split"] = data.split_days(frame, settings, train_start)
    frame = frame.loc[frame.actual.notna() & frame.label_at.gt(frame.issue_at)].reset_index(drop=True)
    test = frame.loc[frame.split.eq("test"), [*KEY, "actual", "observation_cutoff_utc"]]
    archived = reference.loc[reference.day.ge(test_start), test.columns]
    matched = archived.merge(test, on=KEY, how="outer", suffixes=("_ifs", "_hrrr"),
                             validate="one_to_one", indicator=True)
    if (matched._merge.ne("both") | matched.actual_ifs.ne(matched.actual_hrrr) |
        matched.observation_cutoff_utc_ifs.ne(matched.observation_cutoff_utc_hrrr)).any():
        raise ValueError("HRRR and frozen IFS benchmark disagree on test keys, outcomes, or observation cutoffs")
    return frame, geo, edges


def probabilities(points, frame, grid, settings, calibration):
    draws = apply_residual_samples(frame, points, settings, calibration)
    mass = np.zeros((len(frame), len(grid)), dtype="float32")
    if draws:
        samples = np.stack(list(draws.values()))
        bins = settlement_bins(samples, settings["outcome_min"], settings["outcome_max"]) - grid[0]
        pmf = np.zeros((len(samples), len(grid)), dtype="float32")
        np.add.at(pmf, (np.arange(len(samples))[:, None], bins), 1)
        mass[list(draws)] = pmf / samples.shape[1]
    return mass


def point_forecast(model, frame, columns, eligible):
    point = np.full(len(frame), np.nan)
    if eligible.any():
        point[eligible] = (model.predict(frame.loc[eligible, columns].astype("float32")) +
                           frame.loc[eligible, "hrrr_anchor"])
    return point


def fit_hrrr(frame, geo, edges, archive, selected, tabular, settings, config, grid):
    # Rotate which cadence supplies each settlement date, with available schedules as fallbacks.
    day = pd.DatetimeIndex(frame.day).as_unit("ns").asi8 // pd.Timedelta(days=1).value
    rotation = (day % len(CADENCES))[:, None]
    order = (rotation + np.arange(len(CADENCES))) % len(CADENCES)
    supported = np.stack([tabular[c].hrrr_eligible for c in CADENCES], axis=1)
    options = np.take_along_axis(supported, order, axis=1)
    cadence = order[np.arange(len(frame)), options.argmax(axis=1)]
    run = np.stack([selected[c] for c in CADENCES], axis=1)[np.arange(len(frame)), cadence]
    train_provider = HRRRProvider(archive, np.where(options.any(axis=1), run, -1))
    fit_data = train_provider.tabular(frame)
    train = (fit_data.split.eq("train") & fit_data.hrrr_eligible).to_numpy()
    validation = (fit_data.split.eq("validation") & fit_data.hrrr_eligible).to_numpy()
    calendar = fit_data.loc[train | validation, ["day", "split"]].assign(
        hrrr_cadence=np.array(CADENCES)[cadence[train | validation]])
    if frame.loc[train, "day"].nunique() < 30 or frame.loc[validation, "day"].nunique() < 14:
        LOG.warning("HRRR fitting needs 30 train and 14 validation dates with eligible native temperature")
        return {}, calendar

    torch.set_num_threads(settings["threads"])
    columns = ["season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme", "previous_cli"]
    columns += [c for c in frame if c.startswith(("spatial__", *(f"{s}__" for s in geo.station)))]
    columns += [c for c in fit_data if c.startswith(("hrrr_temp_", "hrrr_tendency", "hrrr_recent"))]
    columns += ["hrrr_age", "hrrr_anchor", "hrrr_day_leads"]
    tree = XGBRegressor(n_estimators=settings["tree_estimators"], learning_rate=.06, max_depth=4,
                        tree_method="hist", n_jobs=settings["threads"], random_state=settings["seed"])
    tree.fit(fit_data.loc[train, columns].astype("float32"),
             fit_data.loc[train, "actual"] - fit_data.loc[train, "hrrr_anchor"])
    calibration = fit_residual_samples(fit_data, validation, point_forecast(tree, fit_data, columns, validation),
                                      settings)
    fit_inputs = full_gnn.Inputs(frame, train_provider, settings)
    network, features, saved = full_gnn.fit("full_gnn", fit_inputs, geo, edges, train, validation,
                                            np.flatnonzero(validation), settings, None, config)

    result = {}
    for c in CADENCES:
        policy = tabular[c]
        use = (policy.split.eq("test") & policy.hrrr_eligible).to_numpy()
        ids = np.flatnonzero(use)
        point = point_forecast(tree, policy, columns, use)
        xgb = probabilities(point, frame, grid, settings, calibration)
        gnn = np.zeros_like(xgb)
        if len(ids):
            features.inputs.provider = HRRRProvider(archive, selected[c])
            gnn[ids] = full_gnn.predict(network, features, saved, ids, batch_size=config["batch_size"])[2]
        result[c] = (xgb, gnn)
    return result, calendar


def _align(frame, archive, columns):
    return frame[KEY].merge(archive[[*KEY, *columns]], on=KEY, how="left", validate="one_to_one")


def raw_temperature_mass(policy, support, settings):
    """Put the native KNYC settlement-day maximum in its integer settlement bin."""
    eligible = np.flatnonzero(policy.hrrr_eligible)
    high = policy.hrrr_anchor.to_numpy()[eligible]
    bins = settlement_bins(high, settings["outcome_min"], settings["outcome_max"]) - support[0]
    mass = np.zeros((len(policy), len(support)), dtype="float32")
    mass[eligible, bins] = 1.
    return mass


def compare(lake, *, train_start="2026-01-01", validation_start="2026-07-01", test_start="2026-09-01",
            hrrr_lag_hours=3):
    """Return held-out scores, paired comparisons, and native-archive diagnostics."""
    lake = Path(lake)
    benchmark = lake / "forecast/ifs_hres_single_run_max"
    reference, frozen, grid, settings, _ = read_benchmark(lake)
    if not settings["test_start"] <= test_start < settings["end"] or not train_start < validation_start < test_start:
        raise ValueError("Use ordered HRRR training/validation dates and a test start inside the frozen IFS test period")
    frame, geo, edges = prepare(lake, reference, settings, train_start=train_start,
                                validation_start=validation_start, test_start=test_start)
    archive = HRRRArchive(lake, tuple(geo.station), frame.issue_at.min() - pd.Timedelta(hours=12 + hrrr_lag_hours),
                          frame.issue_at.max(), hrrr_lag_hours)
    selected = {c: archive.select(frame.issue_at, c) for c in CADENCES}
    tabular = {c: HRRRProvider(archive, selected[c]).tabular(frame) for c in CADENCES}
    config = {"training_stride": 4, "epochs": 6, "patience": 2, "batch_size": 96}
    result, fit_calendar = fit_hrrr(frame, geo, edges, archive, selected, tabular, settings, config, grid)
    test = frame.loc[frame.split.eq("test")].copy()
    test["slot"] = _align(test, reference, ["slot"]).slot.to_numpy()
    calendar = pd.Index(pd.date_range(test.day.min(), test.day.max()).strftime("%Y-%m-%d"))
    draws = block_indices(calendar, settings)

    ids = pd.MultiIndex.from_frame(reference[KEY]).get_indexer(pd.MultiIndex.from_frame(test[KEY]))
    full = _align(test, pd.read_parquet(benchmark / "predictions/full_gnn.parquet"), ["pmf"])
    full_ifs = np.zeros((len(test), len(grid)), dtype="float32")
    have = full.pmf.notna().to_numpy()
    if have.any():
        masses = np.stack(full.loc[have, "pmf"])
        if (masses.shape[1] != len(grid) or not np.isfinite(masses).all() or (masses < 0).any() or
            not np.allclose(masses.sum(axis=1), 1., atol=2e-6)):
            raise ValueError("Invalid IFS Full GNN settlement probabilities")
        full_ifs[have] = masses
    static = frozen[STATIC][ids]
    ifs = dict(zip(MODELS[:3], (static, frozen[CRAZY8][ids], full_ifs), strict=True))
    provenance = reference.iloc[ids].operational.to_numpy() & reference.iloc[ids].both_components.to_numpy()
    ready = provenance & np.logical_and.reduce([m.any(axis=1) for m in ifs.values()])
    gnn_weight = SmoothClockBlend().gnn_weight(test.slot)
    use = test.index.to_numpy()
    scores, gains = [], []
    diagnostics = []
    metadata = {c: tabular[c].loc[use] for c in CADENCES}
    short = metadata[1].hrrr_init.notna().to_numpy() & ~metadata[1].hrrr_init.dt.hour.isin(EXTENDED_CYCLES).to_numpy()
    for c, policy in metadata.items():
        diagnostics.append(test[[*KEY, "slot"]].assign(
            cadence=c, operational_ifs=ready, genuine_hourly_run=short, hrrr_init=policy.hrrr_init,
            hrrr_release=policy.hrrr_release, hrrr_eligible=policy.hrrr_eligible, age_hours=policy.hrrr_age,
            forward_hours=policy.hrrr_forward, day_leads=policy.hrrr_day_leads,
        ))

    scores.append(_scores(test, ifs, ready, "IFS and Static references", settings, keep_pmf=True))
    probs = {c: {RAW_HRRR: raw_temperature_mass(policy, grid, settings)} for c, policy in metadata.items()}
    for c, (xgb, gnn) in result.items():
        probs[c].update({MODELS[3]: pool_pair(xgb[use], static, gnn_weight), MODELS[4]: gnn[use]})
    available = {c: policy.hrrr_eligible.to_numpy() for c, policy in metadata.items()}
    panels = [("HRRR six-hour cycles", 6, ready & available[6]),
              ("HRRR additional hourly cycles", 1, ready & available[1] & available[6] & short)]
    for name, cadence, mask in panels:
        forecasts = ifs | probs[cadence]
        current = _scores(test, forecasts, mask, name, settings, keep_pmf=True)
        scores.append(current)
        pairs = [(MODELS[0], candidate) for candidate in forecasts if candidate != MODELS[0]]
        if result:
            pairs += [(MODELS[1], MODELS[3]), (MODELS[2], MODELS[4]),
                      (RAW_HRRR, MODELS[3]), (RAW_HRRR, MODELS[4])]
        gains.extend(_gains(current, pairs, calendar, draws, name))

    for slow, fast in [(12, 6), (6, 1), (12, 1)]:
        changed = metadata[fast].hrrr_init.ne(metadata[slow].hrrr_init).to_numpy()
        restrict = short if fast == 1 else np.ones(len(test), dtype=bool)
        mask = available[slow] & available[fast] & changed & restrict
        comparison = f"HRRR {slow}h to {fast}h"
        for name in probs[fast]:
            a, b = (f"{name} ({c}h)" for c in (slow, fast))
            matched = mask & static.any(axis=1) if name == MODELS[3] else mask
            current = _scores(test, {a: probs[slow][name], b: probs[fast][name]}, matched, comparison, settings)
            gains.extend(_gains(current, [(a, b)], calendar, draws, comparison))

    scores = pd.concat(scores, ignore_index=True)
    return scores, pd.DataFrame(gains), pd.concat(diagnostics, ignore_index=True), fit_calendar, grid


def _scores(rows, forecasts, use, cohort, settings, *, keep_pmf=False):
    cols = [*KEY, "actual", "slot"]
    result = []
    for name, mass in forecasts.items():
        mass = mass[use]
        scored = score(rows.loc[use, cols], mass, settings).assign(model=name, cohort=cohort)
        if keep_pmf:
            scored["mass"] = list(mass)
        result.append(scored)
    return pd.concat(result, ignore_index=True)


def _gains(scores, pairs, days, draws, cohort):
    result = []
    for base, candidate in pairs:
        a = scores.loc[scores.model.eq(base)].set_index(KEY)
        b = scores.loc[scores.model.eq(candidate)].set_index(KEY)
        for slot, data in [(None, a), *a.groupby("slot")]:
            reference = data.crps.groupby("day").mean()
            gain = (data.crps - b.loc[data.index, "crps"]).groupby("day").mean()
            mae_gain = (data.absolute_error - b.loc[data.index, "absolute_error"]).groupby("day").mean()
            low, high = interval(gain, days, draws)
            result.append(dict(cohort=cohort, reference=base, candidate=candidate, slot=slot,
                               days=gain.size, issues=len(data), crps_gain=gain.mean(),
                               crps_skill=gain.mean() / reference.mean() if reference.mean() else np.nan,
                               low=low, high=high, mae_gain=mae_gain.mean()))
    return result


def compare_to_kalshi(lake, scores, support):
    """Match exact issue times and grade both forecasts on the listed Kalshi contracts."""
    keys = [*KEY, "slot", "cohort", "model", "outcome_differs"]
    metrics = ["crps", "midpoint_crps", "brier"]
    if scores.empty:
        return pd.DataFrame(columns=keys + metrics)
    archive = Path(lake) / "forecast/kalshi_market_evaluation"
    fields = [*KEY, "event_ticker", "actual", "complete", "eligible", "open_at", "close_at", "settlement_at",
              "winner_index", "tickers", "centers", "crps", "midpoint_crps", "brier"]
    market = pd.read_parquet(archive / "market_distributions.parquet", columns=fields, filters=[
        ("day", ">=", scores.day.min()), ("day", "<=", scores.day.max()),
    ])
    market = market.loc[market.complete & market.eligible & market.issue_at.ge(market.open_at) &
                        market.issue_at.lt(market.close_at) & market.issue_at.lt(market.settlement_at)]
    fields = [*KEY, "actual", "slot", "cohort", "model", "mass"]
    matched = scores[fields].rename(columns={"actual": "weather_actual"}).merge(
        market, on=KEY, validate="many_to_one")
    if matched.empty:
        return pd.DataFrame(columns=keys + metrics)
    matched["support"] = [support] * len(matched)
    matched["outcome_differs"] = matched.actual.ne(matched.weather_actual)
    strikes = pd.read_parquet(archive / "settlement_contract_audit.parquet",
                              columns=["event_ticker", "ticker", "low", "high"],
                              filters=[("event_ticker", "in", matched.event_ticker.unique().tolist())])
    strikes = strikes.set_index(["event_ticker", "ticker"], verify_integrity=True)
    mappings = {}
    for row in matched.drop_duplicates("event_ticker").itertuples(index=False):
        ordered = strikes.loc[row.event_ticker].loc[row.tickers]
        low, high = ordered.low.to_numpy(), ordered.high.to_numpy()
        winner = int(row.winner_index)
        if (not np.isneginf(low[0]) or not np.isposinf(high[-1]) or
            not np.array_equal(low[1:], high[:-1] + 1) or not 0 <= winner < len(low) or
            not low[winner] <= row.actual <= high[winner]):
            raise ValueError(f"Invalid Kalshi settlement strikes or winner for {row.event_ticker}")
        mappings[row.event_ticker] = (high, row.centers, row.tickers, winner)

    weather = matched[keys].join(score_distributions(matched, mappings)[metrics])
    kalshi = matched.drop_duplicates(["cohort", *KEY])[keys + metrics].assign(model=MARKET)
    return pd.concat([weather, kalshi], ignore_index=True)
