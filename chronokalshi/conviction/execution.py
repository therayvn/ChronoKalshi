"""Position-dependent execution assumptions shared by optimization and replay."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Execution:
    name: str = "bid_ask"
    fee_rate: float = .07
    slippage: float = .01
    impact: float = .0025
    max_fill: int = 4
    volume_fraction: float = .1
    fallback_half_spread: float = .05
    max_quote_age: float = 2.
    trade_proxy: bool = False
    volume_limit: bool = False

    @classmethod
    def configurations(cls, settings):
        base = cls(**{key: value for key, value in settings.items() if key != "latency_seconds"})
        return {
            "frictionless": replace(base, name="frictionless", fee_rate=0, slippage=0, impact=0),
            "bid_ask": base,
            "liquidity": replace(base, name="liquidity", volume_limit=True),
            "stress": replace(base, name="stress", fee_rate=1.5 * base.fee_rate,
                              slippage=2 * base.slippage, impact=2 * base.impact,
                              volume_limit=True, volume_fraction=.5 * base.volume_fraction),
            "trade_proxy": replace(base, name="trade_proxy", trade_proxy=True),
        }

    def quote(self, bid, ask, price, volume, age):
        if self.name == "frictionless":
            b = a = np.asarray(price, dtype=float)
        else:
            good = np.isfinite(bid) & np.isfinite(ask) & (np.asarray(age) <= self.max_quote_age)
            fallback = self.fallback_half_spread if self.trade_proxy else np.nan
            b = np.where(good, bid, np.maximum(0, np.asarray(price) - fallback))
            a = np.where(good, ask, np.minimum(1, np.asarray(price) + fallback))
        return self.book(b, a, price, volume)

    def scenario_book(self, price, spread, volume):
        spread = 0 if self.name == "frictionless" else spread
        return self.book(np.clip(price - spread / 2, 0, 1), np.clip(price + spread / 2, 0, 1), price, volume)

    def book(self, bid, ask, price, volume):
        valid = np.isfinite(bid) & np.isfinite(ask) & (np.asarray(bid) <= ask)
        cap = np.full(np.shape(bid), self.max_fill, dtype=int)
        if self.volume_limit:
            cap = np.minimum(cap, np.floor(np.nan_to_num(volume, nan=0) * self.volume_fraction).astype(int))
        return Book(np.asarray(bid), np.asarray(ask), np.asarray(price), np.where(valid, cap.clip(min=0), 0), self)


@dataclass(frozen=True)
class Book:
    bid: np.ndarray
    ask: np.ndarray
    mark: np.ndarray
    cap: np.ndarray
    execution: Execution

    def legs(self, current, delta):
        """Signed delta > 0 buys YES or sells NO. Closing precedes opening on a flip."""
        current, delta = np.asarray(current), np.asarray(delta)
        direction = np.sign(delta)
        quantity = np.abs(delta)
        close = np.where(current * delta < 0, np.minimum(np.abs(current), quantity), 0)
        entry = quantity - close
        impact = self.execution.slippage + self.execution.impact * np.maximum(0, quantity - 1)
        buy_yes = np.clip(np.nan_to_num(self.ask, nan=1.) + impact, 0., 1.)
        sell_yes = np.clip(np.nan_to_num(self.bid, nan=0.) - impact, 0., 1.)
        price_out = np.where(direction > 0, 1 - buy_yes, sell_yes)
        price_in = np.where(direction > 0, buy_yes, 1 - sell_yes)
        fee_out = fee(self.execution.fee_rate, close, price_out)
        fee_in = fee(self.execution.fee_rate, entry, price_in)
        return close, entry, price_out, price_in, fee_out, fee_in


def fee(rate, quantity, price):
    return np.maximum(0., np.ceil(100 * rate * quantity * price * (1 - price) - 1e-10) / 100)
