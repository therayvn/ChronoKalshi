"""Align cached OOF weather predictions, station state, and historical listings."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from joblib import load
from scipy.special import expit

from ..forecast import remaining_upside_trees as trees
from ..forecast.extended_metrics import KEY
from ..forecast.remaining_upside import calibrate
from ..forecast.remaining_upside_features import tree_columns
from ..forecast.remaining_upside_run import read_pointer
from ..forecast.settlement_prices import archived_market, price_snapshots
from ..forecast.settlement_scores import support
from ..ordinal_valuation.data import BACKBONES, ExpandingBackboneCache, load_snapshot, meta_partitions
from ..ordinal_valuation.hurdle_components import aligned_components
from ..ordinal_valuation.hurdle_joint import HurdleComponents
from ..temperature import HIGH_COLUMNS
from .settlement import Settlement, normalize


BASE = "hrrr_lightgbm_high_hurdle"
XGB = "hrrr_xgboost_high_hurdle"
MARKET = "kalshi"
PHASES = ("head", "calibration", "selection", "test")


def aligned(rows, table):
    if table.duplicated(KEY).any():
        raise ValueError("Duplicate forecast issue")
    return pd.MultiIndex.from_frame(table[KEY]).get_indexer(pd.MultiIndex.from_frame(rows[KEY]))


def archived_ref(lake, family, audit_name, key, snapshot):
    study = read_pointer(lake / "forecast" / family)
    audit = json.loads((study / audit_name).read_text(encoding="utf-8"))
    if not audit.get("snapshot"):
        raise ValueError("Expected cache provenance from the running-high snapshot")
    recorded = audit["snapshot"].replace("\\", "/").rstrip("/").split("/")[-1]
    if recorded != snapshot.name:
        raise ValueError(f"{family} cache belongs to a different checkpoint")
    path = audit[key].replace("\\", "/").split("/")
    return lake.joinpath(*path[path.index("forecast"):])


def features(rows, base, grid):
    physical = ["hour", "minutes_left", "observed_extreme", "KNYC__temp_f", "KNYC__deficit",
                "KNYC__hours_since_peak", "KNYC__temp_change_60", "KNYC__temp_change_180",
                "KNYC__cloud", "KNYC__wind_u", "KNYC__wind_v", "KNYC__wind_kt", "KNYC__pressure_change_180",
                "season_sin", "season_cos", "clear_sky_solar_proxy", "daylight_left",
                "nwp__hrrr__KNYC_remain_shortwave_radiation_mean",
                "nwp__hrrr__KNYC_remain_cloud_cover_mean", "nwp__hrrr__KNYC_remain_temperature_peak_hours",
                "nwp__hrrr__KNYC_remain_rise_from_high", "nwp__nbm__KNYC_remain_rise_from_high",
                HIGH_COLUMNS[4], "warming_history_median", "warming_history_no_exceed"]
    x = rows[physical].copy()
    mean = base @ grid.astype("float32")
    x["fundamental_mean"] = mean
    x["fundamental_upside"] = mean - rows.observed_extreme
    x["fundamental_sd"] = np.sqrt((base * (grid - mean[:, None]) ** 2).sum(axis=1))
    x["fundamental_entropy"] = -(base * np.log(np.maximum(base, 1e-30))).sum(axis=1)
    x["nwp_disagreement"] = abs(rows.raw_hrrr - rows.raw_nbm)
    x["station_dispersion"] = rows.filter(regex=r"^[^_]+__temp_f$").std(axis=1)
    x["observation_age"] = (rows.issue_at - rows[HIGH_COLUMNS[-1]]).dt.total_seconds() / 60
    x["hrrr_revision"] = rows["nwp__hrrr__KNYC_day_high"] - rows["nwp__hrrr__KNYC_previous_day_high"] if (
        "nwp__hrrr__KNYC_day_high" in rows and "nwp__hrrr__KNYC_previous_day_high" in rows) else (
        rows.raw_hrrr - rows.groupby("day").raw_hrrr.shift())
    x["high_transition"] = rows.observed_extreme - rows.groupby("day").observed_extreme.shift()
    return x.astype("float32")


@dataclass
class Contracts:
    listings: list
    group: np.ndarray
    winner: np.ndarray
    quotes: np.ndarray
    lags: np.ndarray
    audit: pd.DataFrame

    def aggregate(self, mass, ids):
        index = self.group[ids]
        output = np.zeros((len(ids), self.quotes.shape[1]))
        for g, locations in pd.Series(np.arange(len(ids))).groupby(index):
            if g < 0:
                continue
            membership = self.listings[g][0]
            output[locations, :membership.shape[1]] = mass[locations] @ membership
        return output

    def lift(self, bucket, ids, *, ratio=.65):
        """Geometric tails and uniform finite buckets for market-only temperature scores."""
        grid = self.listings[0][0].shape[0]
        result = np.zeros((len(ids), grid))
        for g, locations in pd.Series(np.arange(len(ids))).groupby(self.group[ids]):
            if g < 0:
                raise ValueError("Market PMF requires complete listings")
            member = self.listings[g][0]
            weight = member.astype(float)
            weight[member[:, 0], 0] = ratio ** np.arange(member[:, 0].sum())[::-1]
            weight[member[:, -1], -1] = ratio ** np.arange(member[:, -1].sum())
            result[locations] = bucket[locations, :member.shape[1]] @ (weight / weight.sum(axis=0)).T
        return normalize(result)


@dataclass
class Inputs:
    rows: pd.DataFrame
    broad: pd.DataFrame
    weather: pd.DataFrame
    tree_features: list
    settings: dict
    settlement: Settlement
    snapshot: object
    baselines: dict
    quantiles: dict
    branches: dict
    contracts: Contracts


def read_inputs(lake):
    snapshot, broad, settings, _ = load_snapshot(lake, training=True)
    settlement = Settlement(support(settings))
    cache = ExpandingBackboneCache(archived_ref(
        lake, "ordinal_bucket_valuation", "input_audit.json", "backbone_cache", snapshot))
    branch_cache = archived_ref(lake, "ordinal_hurdle_joint", "audit.json", "oof_components", snapshot)
    predictions = {engine: cache.predictions(engine) for engine in BACKBONES}
    key = predictions["lightgbm"][KEY].merge(predictions["xgboost"][KEY], on=KEY, validate="one_to_one")
    index = aligned(broad, key)
    rows = broad.loc[index >= 0].copy().reset_index(drop=True)
    for phase, mask in meta_partitions(rows, settings["test_start"]).items():
        rows.loc[mask, "phase"] = phase
    rows = rows.dropna(subset=["phase"]).reset_index(drop=True)
    test = rows.phase.eq("test").to_numpy()
    baselines, quantiles, branches = {}, {}, {}
    for engine in BACKBONES:
        name = f"hrrr_{engine}_high_hurdle"
        index = aligned(rows, predictions[engine])
        if (index < 0).any():
            raise ValueError("Missing eligible OOF predictions")
        data = predictions[engine].iloc[index]
        baselines[name] = np.stack(data.pmf)
        saved = load(snapshot / "models" / f"{name}.joblib")
        cohort = rows.loc[test]
        components = HurdleComponents.predict(saved, cohort, settings)
        forecast = calibrate(trees.predict(saved, cohort, settings), cohort, saved["calibration"])
        np.testing.assert_allclose(forecast.mass(settings), baselines[name][test], atol=2e-6)
        curve = np.empty((len(rows), len(settings["quantiles"])))
        curve[~test] = np.stack(data.loc[~test, "quantiles"])
        curve[test] = forecast.draws[np.arange(len(cohort))[:, None], (
            forecast.weights.cumsum(axis=1)[:, :, None] < np.array(settings["quantiles"])).sum(axis=1)]
        quantiles[engine] = curve
        low, high = (np.empty_like(baselines[name]) for _ in range(2))
        margin = np.empty(len(rows))
        ids, a, b, m = aligned_components(branch_cache, engine, broad)
        # Some cached OOF rows fall in label-arrival gaps and are not in the study.
        candidates = broad.iloc[ids]
        locations = aligned(rows.loc[~test], candidates)
        if (locations < 0).any():
            raise ValueError("Missing eligible OOF hurdle components")
        low[~test], high[~test], margin[~test] = a[locations], b[locations], m[locations]
        low[test], high[test] = components.mass(settings)
        margin[test] = components.margin
        branches[engine] = (low, high, expit(margin))
    events, contracts, prices = archived_market(lake)
    audit, listings, group, winner, quotes, lags = price_snapshots(rows, events, contracts, prices, settlement.grid)
    available = prices.candle_end_at.where(prices.source.eq("midpoint"), prices.trade_at)
    timely = available.le(prices.issue_at) & ~prices.stale.fillna(True)
    fresh = prices.loc[timely & prices.source.eq("midpoint") & prices.spread.ge(0)]
    spreads = fresh.groupby(KEY).spread.mean().rename("mean_bid_ask_spread").reset_index()
    observed = prices.loc[timely, KEY].assign(latest_price_at=available.loc[timely])
    latest = observed.groupby(KEY).latest_price_at.max().reset_index()
    audit = audit.merge(spreads, how="left", on=KEY, validate="one_to_one")
    audit = audit.merge(latest, how="left", on=KEY, validate="one_to_one")
    mismatch = audit.metadata_available & audit.actual.ne(rows.actual)
    if mismatch.any():
        raise ValueError("Market and official temperature labels disagree")
    return Inputs(rows, broad, features(rows, baselines[BASE], settlement.grid),
                  tree_columns(rows, settings["station_ids"], ("hrrr",)), settings,
                  settlement, snapshot, baselines, quantiles, branches,
                  Contracts(listings, group, winner, quotes, lags, audit))
