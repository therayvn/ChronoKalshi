"""Controlled scenario baselines using a linear forecast and validation-day donors."""

from dataclasses import replace
from datetime import timedelta
from zlib import crc32

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import HORIZONS
from .backtest import scenario_factory
from .evaluation import energy_check
from .models import Forecast
from .research_execution import quote
from .research_features import MARKET_FIELDS
from .scenarios import ScenarioBank


CONTEXT = ("hour", "market_entropy", "market_variance", "wx_regime_heating", "wx_KNYC_temperature")


def fit_dynamics(train):
    fields = [*MARKET_FIELDS, "minutes_to_peak", "running_high"]
    models = []
    for horizon in HORIZONS:
        observed = train[f"markout_{horizon}"].notna()
        model = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), Ridge(alpha=100.))
        target = train.loc[observed, f"markout_{horizon}"]
        models.append(model.fit(train.loc[observed, fields], target) if len(target) >= 30 else None)
    return fields, models


def forecast(frame, probability, dynamics=None):
    means = np.zeros((len(frame), len(HORIZONS)))
    if dynamics is not None:
        fields, models = dynamics
        for i, model in enumerate(models):
            if model is not None:
                means[:, i] = model.predict(frame.loc[:, fields]).clip(-.3, .3)
    return Forecast(probability, means)


def quote_access(frame, tape, row, execution):
    available = quote(execution, tape).cap.reshape(-1, row.buckets) > 0
    times = frame.decision_at.iloc[::row.buckets]
    index = {at: i for i, at in enumerate(times)}
    paths = np.zeros((*available.shape, len(HORIZONS)), dtype=bool)
    for j, horizon in enumerate(HORIZONS):
        forward = np.array([index.get(at + timedelta(minutes=horizon), -1) for at in times])
        use = forward >= 0
        paths[use, :, j] = available[forward[use]]
    return paths


def calibrate(draw, settings, seed):
    width, spread_scale, access_ratio = settings
    center = np.median(draw.price, axis=0, keepdims=True)
    access = draw.access
    if access is not None:
        rng = np.random.default_rng(seed)
        if access_ratio < 1.:
            access = access & (rng.random(access.shape) < access_ratio)
        else:
            probability = access.mean(axis=0, keepdims=True)
            extra = np.minimum((access_ratio - 1.) * probability / np.maximum(1 - probability, 1e-9), 1.)
            access = access | (rng.random(access.shape) < extra)
    return replace(draw, price=(center + width * (draw.price - center)).clip(.001, .999),
                   spread=(draw.spread * spread_scale).clip(.002, 1.), access=access)


def cached_factory(bank, predictions, row, seed, count, calibration=None):
    source = scenario_factory(bank, predictions, row.buckets, seed, count)
    cache = {}
    if source is None:
        return None

    def draw(ix, *args):
        if ix not in cache:
            result = source(ix, *args)
            salt = np.random.SeedSequence([seed, crc32(row.event.encode()), ix])
            cache[ix] = calibrate(result, calibration, salt) if calibration is not None else result
        return cache[ix]

    return draw


def checkpoints(frame, row, source, stride):
    if source is None:
        return
    for ix in range(0, len(frame) // row.buckets, stride):
        current = frame.iloc[ix * row.buckets:(ix + 1) * row.buckets]
        if not current.distribution_coverage.eq(1).all():
            continue
        draw = source(ix, row, current.iloc[0].reindex(CONTEXT).to_numpy(dtype=float), current.price.to_numpy(),
                      current.spread.to_numpy(), current.volume_15.to_numpy(), current.bucket_center.to_numpy(),
                      current.bucket_low.fillna(-np.inf).to_numpy(), current.bucket_high.fillna(np.inf).to_numpy())
        yield ix, current, draw


def diagnostics(frame, tape, row, source, stride, execution, seed):
    access = quote_access(frame, tape, row, execution)
    rng = np.random.default_rng(seed)
    for ix, current, draw in checkpoints(frame, row, source, stride):
        actual = current[[f"price_{h}" for h in HORIZONS]].to_numpy().T
        score = energy_check(draw, actual, current.win.to_numpy().argmax(), rng)
        if score is None:
            continue
        available = current[[f"spread_{h}" for h in HORIZONS]].notna().to_numpy()
        if available.any():
            predicted = np.median(draw.spread, axis=0)
            spreads = current[[f"spread_{h}" for h in HORIZONS]].to_numpy()
            score["spread_mae"] = np.abs(predicted[available] - spreads[available]).mean()
        if draw.access is not None:
            eligible = (current.decision_at.iloc[0] +
                        np.array(HORIZONS) * np.timedelta64(1, "m")) < min(row.trading_close, row.settled_at)
            if eligible.any():
                probabilities = draw.access[:, :, eligible].mean(axis=0)
                score["access_brier"] = ((probabilities - access[ix][:, eligible]) ** 2).mean()
        yield dict(at=current.decision_at.iloc[0], **score)


def fit_banks(donor_days, calibration_days, settlement, dynamics, execution, spec, seed):
    banks = {"conditional": ScenarioBank(), "persistence": ScenarioBank()}
    for row, frame, tape in donor_days:
        probability = settlement.predict(frame)["residual_shrunk"]
        access = quote_access(frame, tape, row, execution)
        for name, bank in banks.items():
            predict = forecast(frame, probability, dynamics if name == "conditional" else None)
            rng = np.random.default_rng(np.random.SeedSequence([seed, crc32(row.event.encode())]))
            bank.add_day(frame, predict, rng, access, stride=spec["scenario_stride"])
    banks = {name: bank.finalize() for name, bank in banks.items()}
    rng = np.random.default_rng(seed)
    coverage = {width: [] for width in spec["scenario_widths"]}
    spread_ratios, forecast_access, realized_access = [], [], []
    for row, frame, tape in calibration_days:
        probability = settlement.predict(frame)["residual_shrunk"]
        prediction = forecast(frame, probability, dynamics)
        source = cached_factory(banks["conditional"], prediction, row, seed, spec["scenarios"])
        access = quote_access(frame, tape, row, execution)
        for ix, current, draw in checkpoints(frame, row, source, spec["scenario_stride"]):
            for width, results in coverage.items():
                actual = current[[f"price_{h}" for h in HORIZONS]].to_numpy().T
                result = energy_check(calibrate(draw, (width, 1., 1.), seed), actual,
                                      current.win.to_numpy().argmax(), rng)
                if result:
                    results.append(result["central_80_coverage"])
            observed = current[[f"spread_{h}" for h in HORIZONS]].to_numpy()
            valid = np.isfinite(observed)
            if valid.any():
                spread_ratios.extend(observed[valid] / np.median(draw.spread, axis=0)[valid])
                if draw.access is not None:
                    forecast_access.extend(draw.access.mean(axis=0)[valid])
                    realized_access.extend(access[ix][valid])
    width = min(coverage, key=lambda w: abs(np.mean(coverage[w]) - .8)) if any(coverage.values()) else 1.
    spread = float(np.clip(np.median(spread_ratios), .5, 2.)) if spread_ratios else 1.
    access = float(np.clip(np.mean(realized_access) / max(np.mean(forecast_access), .01), .5, 2.)) if forecast_access else 1.
    return banks, (width, spread, access)
