from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from chronokalshi.conviction.backtest import Replay
from chronokalshi.conviction.controller import Order, Reference, Strategy, checkpoint_value
from chronokalshi.conviction.dataset import CANDLE, TRADE, read_candles, snapshots
from chronokalshi.conviction.execution import Execution, fee
from chronokalshi.conviction.portfolio import (
    Limits, State, optimize, payoff, project, terminal_value, weighted_cvar, worst_loss,
)
from chronokalshi.conviction.run import feature_view, splits
from chronokalshi.conviction.models import Forecast
from chronokalshi.conviction.scenarios import ScenarioBank, Scenarios
from chronokalshi.conviction.weather import asof


LIMITS = Limits(4, 6, 3, 4, .25, .1, "cvar")
AT = pd.Timestamp("2026-08-03T12:00Z")


class PointInTimeTests(unittest.TestCase):
    def test_mixed_candle_schemas_preserve_dollars_and_fractional_volume(self):
        raw = pd.DataFrame({"yes_bid_close": [.2, None], "yes_bid_close_dollars": [None, ".21"],
                            "yes_ask_close": [.3, None], "yes_ask_close_dollars": [None, ".29"],
                            "volume": [1, None], "volume_fp": [None, "2.25"]})
        with patch("chronokalshi.conviction.dataset.read", side_effect=lambda paths, fields: raw.reindex(columns=fields)):
            got = read_candles(["legacy", "subpenny"])
        np.testing.assert_allclose(got.yes_bid_close, [.2, .21])
        np.testing.assert_allclose(got.yes_ask_close, [.3, .29])
        np.testing.assert_allclose(got.volume, [1., 2.25])

    def test_delayed_candles_and_no_historical_depth(self):
        cfg = dict(candle_delay_seconds=15, trade_delay_seconds=5, quote_age_minutes=10, trade_age_minutes=30)
        times = pd.DatetimeIndex([AT, AT + pd.Timedelta(seconds=20), AT + pd.Timedelta(minutes=1, seconds=20)])
        c = pd.DataFrame(
            [dict(candle_end_at=AT, period_minutes=1, yes_bid_close=.25, yes_ask_close=.35, volume=8),
             dict(candle_end_at=AT + pd.Timedelta(minutes=1), period_minutes=1, yes_bid_close=0, yes_ask_close=1)],
            columns=CANDLE)
        t = pd.DataFrame(columns=TRADE)
        out = snapshots(times, c, t, cfg)
        self.assertTrue(np.isnan(out.price.iloc[0]))
        self.assertAlmostEqual(out.price.iloc[1], .30)
        self.assertTrue(np.isnan(out.price.iloc[2]))
        self.assertTrue(out.depth.isna().all())
        c.loc[1, ["yes_bid_close", "yes_ask_close"]] = [.65, .75]
        changed = snapshots(times, c, t, cfg)
        pd.testing.assert_frame_equal(out.iloc[:2], changed.iloc[:2])

    def test_observation_asof_and_target_embargo(self):
        early, late = AT, AT + pd.Timedelta(minutes=10)
        observations = pd.DataFrame({"available_at": [late], "temp": [83.]})
        result = asof(pd.DatetimeIndex([early, late]), observations, ["temp"])
        self.assertTrue(np.isnan(result.temp.iloc[0]))
        self.assertEqual(result.temp.iloc[1], 83.)
        fields = pd.DataFrame({"price": [.25], "volume_15": [2], "win": [1], "actual": [80],
                               "price_15": [.99], "volume_15_15": [44], "volatility_5": [.5]})
        self.assertEqual(feature_view(fields).columns.tolist(), ["price", "volume_15"])
        events = pd.DataFrame({"day": ["2026-08-01", "2026-08-02", "2026-08-03", "2026-08-04"],
                               "settled_at": pd.to_datetime(["2026-08-02T12:00Z", "2026-08-03T12:00Z",
                                                             "2026-08-03T20:00Z", "2026-08-05T12:00Z"])})
        cfg = {"data": dict(start="2026-08-01", validation_start="2026-08-03",
                            test_start="2026-08-04", end="2026-08-04")}
        self.assertEqual(splits(events, cfg).split.tolist(), ["train", "purged", "validation", "test"])


class PortfolioTests(unittest.TestCase):
    def test_cross_bucket_net_payoff_and_integer_constraints(self):
        inv = np.array([2, -3, 1])
        np.testing.assert_array_equal(payoff(inv, np.eye(3)), [5, 0, 4])
        self.assertEqual(worst_loss(inv, np.array([.5, .75, 1.])), 2.25)
        execution = Execution(fee_rate=.07, slippage=0., impact=0.)
        book = execution.quote(np.array([.3, .3]), np.array([.4, .4]), np.array([.35, .35]),
                               np.ones(2), np.zeros(2))
        state = State(np.zeros(2, dtype=int), np.zeros(2), .85)
        target = np.array([[2, 0], [4, 0], [-1, 0]])
        pr = project(state, target, book, LIMITS)
        self.assertEqual(pr.valid.tolist(), [True, False, True])
        self.assertAlmostEqual(pr.cash_change[0], -.84)
        order = optimize(state, book, LIMITS, terminal_value(np.eye(2)), np.array([.95, .05]))
        self.assertTrue(np.issubdtype(order.target.dtype, np.integer))
        self.assertTrue(project(state, order.target[None], book, LIMITS).valid[0])
        self.assertTrue(np.any(order.target != 0))
        assert fee(.07, 1, .5) == .02
        self.assertAlmostEqual(weighted_cvar(np.array([4., 5., 6.]), np.full(3, 1 / 3), .5), 17 / 3)

    def test_checkpoint_policy_is_nonanticipative(self):
        n, h = 2, 6
        price = np.full((n, 2, h), .5)
        quote = np.full_like(price, .04)
        scenarios = Scenarios(price, quote, np.full_like(price, 100), np.zeros_like(price),
                              np.full((n, h), 70.), np.eye(2), np.array([69, 70]), np.array([.5, .5]))
        target = np.array([[1, 0]])
        current = State(np.zeros(2, dtype=int), np.zeros(2), 100)
        execution = Execution(slippage=0., impact=0., fee_rate=0.)
        book = execution.scenario_book(price[0, :, 0], quote[0, :, 0], np.full(2, 100))
        cost = project(current, target, book, LIMITS)
        ref = Reference(current.inventory, np.array([.4, .5]))
        stop = checkpoint_value(scenarios, execution, ref, 120, 60, "threshold", 1., .08, .08)
        np.testing.assert_allclose(stop(target, cost), [[-.04, -.04]])

    def test_joint_residuals_and_exclusive_terminal(self):
        bank = ScenarioBank()
        residual = np.array([0., .04])[:, None, None] * np.ones((2, 2, 6))
        bank.donors[2] = dict(context=np.zeros((2, 3)), price=residual, spread=residual,
                             liquidity=residual, volatility=residual, temperature=np.zeros((2, 6)),
                             rank=np.array([.1, .9]), actual=np.array([75., 85.]))
        p = np.array([.5, .5])
        result = bank.draw((np.full(2, .4), np.full(2, .02), np.full(2, 100), 70.,
                            np.array([75., 85.]), np.array([-np.inf, 80.]), np.array([79., np.inf])),
                           Forecast(p, np.zeros((2, 6))), np.zeros(3), np.random.default_rng(0), 32)
        np.testing.assert_array_equal(result.terminal.sum(axis=1), np.ones(32))
        np.testing.assert_allclose(result.price[:, 0, 0], result.price[:, 1, 5])
        np.testing.assert_array_equal(result.terminal_temperature, np.where(result.terminal[:, 0], 75, 85))


class ExecutionTests(unittest.TestCase):
    def test_delayed_fill_quantity_and_official_settlement(self):
        replay = Replay(Strategy("test"), Execution(slippage=0., impact=0., fee_rate=.07,
                                                    max_fill=2, volume_limit=True, volume_fraction=.25),
                        LIMITS, 20., {}, 1)
        row = SimpleNamespace(day="2026-08-03", event="E", winner="A", buckets=2,
                              settled_at=AT + pd.Timedelta(hours=20), trading_close=AT + pd.Timedelta(hours=11))
        from chronokalshi.conviction.backtest import Holding
        import heapq
        replay._settlements[row.event] = row
        replay.holdings[row.event] = Holding(np.array(["A", "B"]), np.array([80., 82.]))
        heapq.heappush(replay.pending_settlement, (row.settled_at, row.event))
        books = replay.execution.quote(np.array([.19, .79]), np.array([.21, .81]), np.array([.2, .8]),
                                       np.array([4, 8]), np.array([0., 0.]))
        fill_time = AT + pd.Timedelta(seconds=60)
        qty = replay.fill(row.event, fill_time, books, Order(np.array([3, -2]), reason="test_entry"), AT)
        self.assertEqual(qty, 3)
        self.assertAlmostEqual(replay.cash, 20 - .21 - .02 - .42 - .03)
        replay.settle(row.settled_at - pd.Timedelta(seconds=1))
        self.assertEqual(len(replay.days), 0)
        days, fills, *_ = replay.finish()
        self.assertEqual(fills.loc[fills.reason.eq("official_settlement"), "cash_change"].sum(), 3)
        self.assertAlmostEqual(days.net_pnl.iloc[0], 2.32)
        self.assertEqual(fills.at[0, "at"], fill_time)


if __name__ == "__main__":
    unittest.main()
