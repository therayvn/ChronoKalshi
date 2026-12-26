"""Regression cases for PIT market valuation and execution evidence."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from chronokalshi.conviction.portfolio import Limits
from chronokalshi.mioe.data import SeriesTape, official_floor
from chronokalshi.mioe.decisions import Decision, Policy
from chronokalshi.mioe.execution import Action, Profile, Replay
from chronokalshi.mioe.models import grouped_softmax
from chronokalshi.mioe.probability import basket_screen, coherent
from chronokalshi.mioe.run import prior_days


class MIOETests(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp("2026-04-02T14:00Z")
        self.event = SimpleNamespace(day="2026-04-02", event="daily", winner="B", provider="NWS CLINYC",
                                     trading_close=self.start + pd.Timedelta(hours=2),
                                     settled_at=self.start + pd.Timedelta(hours=3))
        self.profile = Profile("test", .07, 0., 0, 0., 0., 4, 0., .5, 1., 10)
        self.limits = Limits(12, 30, 15, 4, .15, .1, "cvar")

    def tape(self, bid, ask, printed=None, side=None):
        at = self.start.value
        size = len(printed) if printed is not None else 0
        return SeriesTape(np.array([at]), np.array([bid]), np.array([ask]), np.array([10.]),
                          np.array([at]), np.array([(bid + ask) / 2]),
                          at + np.arange(1, size + 1) * int(30e9),
                          np.asarray(printed if printed is not None else []), np.full(size, 3.),
                          np.asarray(side if side is not None else []))

    def test_quotes_and_simplex_are_separate(self):
        bid = np.array([[.4, .3, np.nan], [.5, .5, .3]])
        ask = np.array([[.5, .4, np.nan], [.6, .6, .4]])
        possible = np.array([[True, True, False], [True, True, True]])
        raw = (bid + ask) / 2
        probability, _, compatible = coherent(raw, bid, ask, possible)
        np.testing.assert_allclose(probability.sum(axis=1), 1.)
        np.testing.assert_array_equal(compatible, [False, False])
        self.assertEqual(probability[0, 2], 0.)
        self.assertTrue(np.isnan(raw[0, 2]))
        np.testing.assert_array_equal(ask[1], [.6, .6, .4])

    def test_compatible_intervals_are_respected(self):
        bid = np.array([[.2, .1, .22]])
        ask = np.array([[.4, .39, .4]])
        p, _, valid = coherent((bid + ask) / 2, bid, ask, np.ones_like(bid, dtype=bool))
        self.assertTrue(valid[0])
        self.assertTrue(((bid <= p) & (p <= ask)).all())

    def test_structural_checks_precede_normalization_and_require_synchrony(self):
        bid = np.array([.20, .25, .30])
        ask = np.array([.21, .26, .31])
        self.assertGreater(basket_screen(bid, ask, np.ones(3), .07)[0], 0.)
        self.assertTrue(np.isnan(basket_screen(bid, ask, np.arange(3), .07)).all())

    def test_floor_and_training_labels_are_point_in_time(self):
        late = self.start + pd.Timedelta(minutes=5)
        official = pd.DataFrame(dict(day=[self.event.day] * 2, provider=[self.event.provider, "other"],
                                     observed_at=[self.start, self.start], available_at=[late, self.start],
                                     lower_bound_f=[60., 99.]))
        actual = official_floor(self.event, pd.DatetimeIndex([self.start, late]).as_unit("ns"), official)
        np.testing.assert_array_equal(actual, [-np.inf, 60.])
        events = pd.DataFrame(dict(day=["2026-03-30", "2026-03-31", "2026-04-01"],
                                   settled_at=[self.start - pd.Timedelta(days=1), late, self.start]))
        self.assertEqual(list(prior_days(events, self.event.day, self.start, 1)), ["2026-03-30"])

    def test_residual_preserves_zero_support_and_event_totals(self):
        prior = np.array([0, .3, .7, .4, .6])
        groups = np.array([0, 3])
        adjusted = grouped_softmax(prior, np.array([9, 5, 0, 2, 1]), groups)
        self.assertEqual(adjusted[0], 0.)
        np.testing.assert_allclose(np.add.reduceat(adjusted, groups), 1.)

    def test_passive_touch_and_wrong_side_cannot_fill(self):
        ticker = self.tape(.3, .4, [.3, .25], [-1, 1])
        replay = Replay("test", self.profile, self.limits, 1000., 2., 42)
        replay.register(self.event, np.array(["A", "B"]))
        action = Action(np.array([1, 0]), passive=True, limit=.3)
        replay.submit(self.start, self.event, action)
        replay.drain(self.event.trading_close, {"A": ticker, "B": self.tape(.5, .6)})
        self.assertEqual(len(replay.fills), 0)
        self.assertEqual(replay.orders[0]["status"], "no_through_print")

    def test_yes_no_cash_and_official_payout(self):
        replay = Replay("test", replace(self.profile, latency_seconds=60), self.limits, 1000., 2., 42)
        replay.register(self.event, np.array(["A", "B"]))
        tape = {"A": self.tape(.3, .4), "B": self.tape(.5, .6)}
        replay.submit(self.start, self.event, Action(np.array([-1, 0])))
        replay.drain(self.start, tape)
        self.assertEqual(replay.cash, 1000.)
        replay.drain(self.event.trading_close, tape)
        self.assertAlmostEqual(replay.cash, 999.28)
        replay.drain(self.event.settled_at, {})
        self.assertAlmostEqual(replay.cash, 1000.28)
        self.assertAlmostEqual(replay.pnl[0]["net_pnl"], .28)

    def test_passively_reducing_no_uses_no_price(self):
        replay = Replay("test", self.profile, self.limits, 1000., 2., 42)
        replay.register(self.event, np.array(["A", "B"]))
        tape = {"A": self.tape(.3, .4, [.25], [-1]), "B": self.tape(.5, .6)}
        replay.submit(self.start, self.event, Action(np.array([-1, 0])))
        replay.drain(self.start, tape)
        replay.submit(self.start, self.event, Action(np.array([1, 0]), passive=True, limit=.7))
        replay.drain(self.event.trading_close, tape)
        self.assertEqual(len(replay.fills), 2)
        self.assertAlmostEqual(replay.fills[-1]["price"], .7)

    def test_fixed_exit_reduces_only_the_committed_quantity(self):
        replay = Replay("test", self.profile, self.limits, 1000., 2., 42)
        replay.register(self.event, np.array(["A", "B"]))
        tapes = {"A": self.tape(.3, .4), "B": self.tape(.5, .6)}
        replay.submit(self.start, self.event, Action(np.array([2, 0])))
        replay.drain(self.start, tapes)
        replay.submit(self.start, self.event, Action(np.array([1, 0]), holding=1))
        replay.drain(self.start + pd.Timedelta(minutes=1), tapes)
        self.assertEqual(replay.inventory[self.event.event].size[0], 2)
        self.assertEqual(replay.fills[-1]["close_qty"], 1)

    def test_mpc_cannot_liquidate_at_a_checkpoint_after_close(self):
        frame = pd.DataFrame(dict(reference=[.35, .65], p_market=[.3, .7], exec_bid=[.3, .6],
                                  exec_ask=[.4, .7], volume_15=[10., 10.]))
        config = {"portfolio": {"mpc_checkpoint_minutes": 60, "capital_penalty": 0.}}
        close = self.start + pd.Timedelta(minutes=59)
        decision = Decision(frame, {}, {}, {}, config, self.start, close, np.random.default_rng(42))
        decision.scenarios["model", 60] = (
            np.array([[.9, .09]]), np.array([[.91, .1]]), np.array([[True, True]]))
        replay = Replay("test", self.profile, self.limits, 1000., 2., 42)
        replay.register(self.event, np.array(["A", "B"]))
        stats = decision.score(replay.state(self.event.event), self.limits, self.profile, np.array([[1, 0]]),
                               np.array([0]), np.array([.3, .7]), Policy("test", transition="model", mpc=True), None)
        self.assertAlmostEqual(stats["net"][0], -.12)


if __name__ == "__main__":
    unittest.main()
