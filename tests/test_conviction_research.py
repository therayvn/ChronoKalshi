from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from chronokalshi.conviction.backtest import Replay
from chronokalshi.conviction.controller import Order, Strategy, choose
from chronokalshi.conviction.execution import Execution
from chronokalshi.conviction.models import Forecast
from chronokalshi.conviction.portfolio import Limits, State
from chronokalshi.conviction.research import common_exit_deadlines, development
from chronokalshi.conviction.research_execution import aligned_tape, audit_fills, opportunities
from chronokalshi.conviction.scenarios import Scenarios


AT = pd.Timestamp("2026-08-03T12:00Z")
LIMITS = Limits(2, 5, 5, 2, .25, .1, "cvar")
EXECUTION = Execution(slippage=0., impact=0., fee_rate=.07)
CONFIG = {"horizon_minutes": 60, "checkpoint_minutes": 15, "continuation_discount": .98,
          "stop_loss": .05, "take_profit": .08}


def event():
    row = SimpleNamespace(day="2026-08-03", event="E", provider="NWS CLINYC", winner="A", buckets=2,
                          settled_at=AT + pd.Timedelta(hours=2), trading_close=AT + pd.Timedelta(minutes=40))
    rows = []
    for minutes in range(0, 40, 5):
        for bucket, ticker in enumerate(("A", "B")):
            mid = (.30 if minutes == 0 else .55) if bucket == 0 else .60
            rows.append(dict(day=row.day, event=row.event, ticker=ticker, win=1 - bucket,
                             decision_at=AT + pd.Timedelta(minutes=minutes), bucket=bucket, bucket_center=70 + bucket,
                             bucket_low=70 + bucket, bucket_high=70 + bucket, bid=mid - .01, ask=mid + .01, price=mid,
                             volume_15=10., quote_age=0., spread=.02, scheduled_close_minutes=40 - minutes,
                             expected_settlement_minutes=120 - minutes, hour_sin=0., hour_cos=1., history_change_5=0.,
                             history_change_30=0., distribution_coverage=1., observation_event=0., run_event=0.,
                             repricing_event=0., minutes_to_peak=60.))
    frame = pd.DataFrame(rows)
    tape = frame[["event", "decision_at", "ticker", "bid", "ask", "price", "volume_15", "quote_age"]].copy()
    tape["fill_at"] = tape.decision_at + pd.Timedelta(minutes=1)
    return row, frame, tape


class ResearchTests(unittest.TestCase):
    def test_exit_after_fill_and_label_matches_ledger(self):
        row, frame, tape = event()
        base, aligned = aligned_tape(frame, tape, row.buckets, stride=2)
        _, delayed = aligned_tape(frame, tape, row.buckets, stride=2, delay_steps=1)
        self.assertEqual((delayed.fill_at - base.decision_at).unique()[0], pd.Timedelta(minutes=6))
        self.assertEqual(common_exit_deadlines(base, delayed, row, 10)[0], AT + pd.Timedelta(minutes=26))
        candidates = opportunities(base, aligned, row, EXECUTION, 10)
        forecast = Forecast(np.full(len(base), .5), np.zeros((len(base), 6)))

        def policy(ix, state, book):
            return Order(np.array([1, 0]), 10, reason="screen_entry") if ix == 0 else Order(state.inventory)

        replay = Replay(Strategy("fixed", mode="fixed", retry_exit=False), EXECUTION, LIMITS, 20., CONFIG, 1)
        replay.replay_day(row, base, aligned, forecast, forecast, None, {}, 10, policy=policy)
        daily, fills, _, _, _ = replay.finish()
        self.assertEqual(fills.at[0, "at"], AT + pd.Timedelta(minutes=1))
        self.assertEqual(fills.at[1, "at"], AT + pd.Timedelta(minutes=21))
        self.assertAlmostEqual(daily.net_pnl.iloc[0], candidates.net.iloc[0])
        ledger = pd.DataFrame([vars(row)])
        self.assertEqual(audit_fills(fills, daily, ledger, 20., EXECUTION)["checked_fills"], 2)
        with self.assertRaises(AssertionError):
            audit_fills(fills.assign(entry_fee=0.), daily, ledger, 20., EXECUTION)

    def test_failed_exit_matches_settlement_label(self):
        row, frame, tape = event()
        tape.loc[tape.decision_at.eq(AT + pd.Timedelta(minutes=20)), ["bid", "ask"]] = np.nan
        base, aligned = aligned_tape(frame, tape, row.buckets, stride=2)
        candidates = opportunities(base, aligned, row, EXECUTION, 10)
        self.assertFalse(candidates.exit_eligible_proxy.iloc[0])
        self.assertAlmostEqual(candidates.net.iloc[0], candidates.settlement_net.iloc[0])
        halted = replace(EXECUTION, max_fill=0)
        self.assertTrue(opportunities(base, aligned, row, halted, 10).net.eq(0).all())

    def test_scenario_count_can_differ_from_bucket_count(self):
        shape = (8, 2, 6)
        price, spread = np.full(shape, .5), np.full(shape, .02)
        terminal = np.tile([1., 0.], (8, 1))
        scenarios = Scenarios(price, spread, np.full(shape, 100.), np.zeros(shape), np.full((8, 6), 70.),
                              terminal, np.full(8, 70.), np.array([.5, .5]))
        state = State(np.zeros(2, dtype=int), np.zeros(2), 20.)
        book = EXECUTION.scenario_book(price[0, :, 0], spread[0, :, 0], np.full(2, 100.))
        order = choose(Strategy("mpc", mode="mpc"), state, book, LIMITS, np.array([.5, .5]), np.array([.5, .5]),
                       scenarios, CONFIG, 0., hours=2., minutes_to_close=90)
        self.assertGreater(order.target[0], 0)

    def test_final_dates_cannot_overlap_original_diagnostics(self):
        cfg = {"data": {"end": "2026-08-04", "decision_minutes": 5}, "execution": {"latency_seconds": 60}}
        with self.assertRaisesRegex(ValueError, "2026-12-17"):
            development("missing", "unused", cfg, 30, "2026-12-17", "2027-01-01")
