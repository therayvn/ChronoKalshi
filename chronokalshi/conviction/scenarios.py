"""Conditional joint replay of validation-day forecast residuals."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import HORIZONS
from .models import Forecast


@dataclass(frozen=True)
class Scenarios:
    price: np.ndarray
    spread: np.ndarray
    liquidity: np.ndarray
    volatility: np.ndarray
    temperature: np.ndarray
    terminal: np.ndarray
    terminal_temperature: np.ndarray
    reference_probability: np.ndarray
    access: np.ndarray | None = None

    @property
    def weights(self):
        return np.full(len(self.terminal), 1 / len(self.terminal))


def tensor(frame, column, count):
    return frame.reindex(columns=[f"{column}_{h}" for h in HORIZONS]).to_numpy(
        dtype=np.float32, na_value=np.nan).reshape(-1, count, len(HORIZONS))


class ScenarioBank:
    """A draw uses one donor timestamp across all buckets, variables, and horizons."""

    def __init__(self):
        self.donors = {}
        self.blocks = {}

    def add_day(self, frame, forecasts: Forecast, rng, access=None, stride=1):
        n = int(frame.bucket.max()) + 1
        state = frame.iloc[::n]
        shape = (-1, n, len(HORIZONS))
        p = forecasts.probability.reshape(-1, n)
        win = frame.win.to_numpy().reshape(-1, n)
        terminal_rank = ((p.cumsum(axis=1) - p) * win).sum(axis=1)
        terminal_rank += rng.random(len(win)) * (p * win).sum(axis=1)
        weather = state.get("wx_KNYC_temperature", pd.Series(np.nan, index=state.index))
        weather = pd.Series(weather.to_numpy(), index=pd.DatetimeIndex(state.decision_at))
        delta_temp = np.column_stack([
            weather.reindex(weather.index + pd.Timedelta(minutes=h)).to_numpy() - weather.to_numpy()
            for h in HORIZONS])
        price_error = tensor(frame, "markout", n) - forecasts.mean.reshape(shape)
        liquidity = tensor(frame, "volume_15", n)
        vol = tensor(frame, "volatility", n)
        if forecasts.liquidity is not None:
            liquidity = np.log1p(liquidity) - np.log1p(forecasts.liquidity.reshape(shape))
        if forecasts.volatility is not None:
            vol = vol - forecasts.volatility.reshape(shape)
        spread = tensor(frame, "spread", n) - frame.spread.to_numpy().reshape(-1, n, 1)
        features = np.column_stack((state.hour, state.market_entropy, state.market_variance))
        take = ((state.distribution_coverage.to_numpy() == 1)
                & (np.isfinite(price_error).mean(axis=(1, 2)) >= .55))
        take &= np.arange(len(state)) % stride == 0
        fields = dict(context=features, price=price_error, spread=spread, liquidity=liquidity,
                      volatility=vol, temperature=delta_temp, rank=terminal_rank, actual=state.actual.to_numpy())
        if access is not None:
            fields["access"] = access
        for key, value in fields.items():
            self.blocks.setdefault(n, {}).setdefault(key, []).append(value[take])

    def finalize(self):
        self.donors = {n: {key: np.concatenate(blocks) for key, blocks in fields.items()}
                       for n, fields in self.blocks.items()}
        self.blocks.clear()
        return self

    def draw(self, market, forecast, context, rng, count):
        price, spread, volume, temp, center, low, high = market
        n = len(price)
        pool = self.donors.get(n)
        donor_actual = np.full(count, np.nan)
        scalar = (count, n, len(HORIZONS))
        access = None
        if pool is None or not len(pool["rank"]):
            rank = rng.random(count)
            # Degenerate fallback is recorded as missing dynamics by caller, never used for timed strategies.
            errors, spread_error = np.zeros(scalar), np.zeros(scalar)
            liquidity_error, vol_error = np.zeros(scalar), np.zeros(scalar)
            temperature = np.full((count, len(HORIZONS)), temp)
        else:
            ctx = pool["context"]
            delta = ctx - context
            delta[:, 0] = (np.abs(delta[:, 0]) + 12) % 24 - 12
            scaled = delta / np.array([3., .4, 8.])
            distance = np.nansum(scaled ** 2, axis=1)
            near = min(128, len(distance))
            selection = np.argpartition(distance, near - 1)[:near]
            draw = rng.choice(selection, count, replace=True)
            rank = pool["rank"][draw]
            donor_actual = pool["actual"][draw]
            errors = np.nan_to_num(pool["price"][draw])
            spread_error = np.nan_to_num(pool["spread"][draw])
            liquidity_error = pool["liquidity"][draw]
            vol_error = pool["volatility"][draw]
            temperature = temp + pool["temperature"][draw]
            if "access" in pool:
                access = pool["access"][draw]
        p = forecast.probability
        bucket = np.searchsorted(np.cumsum(p), rank, side="right").clip(0, n - 1)
        terminal = np.eye(n)[bucket]
        compatible = (donor_actual >= low[bucket]) & (donor_actual <= high[bucket])
        terminal_temp = np.where(compatible, donor_actual, np.rint(center[bucket])).clip(low[bucket], high[bucket])
        predicted = np.clip(price[None, :, None] + forecast.mean[None] + errors, .001, .999)
        future_spread = np.clip(np.nan_to_num(spread, nan=.10)[None, :, None] + spread_error, .002, 1.)
        if forecast.liquidity is not None:
            liquidity = np.expm1(np.clip(np.log1p(forecast.liquidity)[None] + liquidity_error, 0, 15))
        else:
            liquidity = np.where(np.isfinite(liquidity_error), liquidity_error, volume[None, :, None])
        volatility = (forecast.volatility[None] + vol_error if forecast.volatility is not None else vol_error)
        return Scenarios(predicted, future_spread, np.maximum(liquidity, 0), np.maximum(volatility, 0), temperature,
                         terminal, terminal_temp, p, access)
