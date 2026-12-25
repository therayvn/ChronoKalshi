"""Regression checks for issued settlement partitions and categorical scoring."""

import unittest

import numpy as np
import pandas as pd
import torch

from chronokalshi.forecast import crazy8_pmf as pmf
from chronokalshi.forecast.crazy8_pmf_data import fit_before, price_snapshots
from chronokalshi.forecast.crazy8_pmf_evaluation import contract_reliability, paired_difference


class ProbabilityTests(unittest.TestCase):
    def test_daily_bucket_counts_and_temperature_allocations(self):
        support = np.arange(30, 51)
        first = np.array([37, 39, 41, np.inf])
        second = np.array([36, 42, np.inf])
        listings = [
            (np.eye(len(upper))[np.searchsorted(upper, support)].astype(bool),
             np.r_[-np.inf, upper[:-1] + 1], upper, centers, ())
            for upper, centers in [(first, [36.5, 38.5, 40.5, 42.5]), (second, [33.5, 39.5, 45.5])]
        ]
        ids = np.array([0, 1])
        buckets = pmf.Buckets.for_rows(listings, ids, 4, support)
        market = np.array([[.1, .2, .3, .4], [.2, .5, .3, 0]], dtype="float32")
        for method in ("midpoint", "uniform", "wide_tails"):
            allocated = buckets.market_prior(market, support, ids, method)
            np.testing.assert_allclose(allocated.sum(axis=1), 1)
            np.testing.assert_allclose(buckets.aggregate(allocated, ids), market, atol=1e-7)
        with self.assertRaises(ValueError):
            buckets.allocate(market, np.zeros((2, len(support))), ids)

    def test_lower_bound_and_completion_at_support_endpoint(self):
        support = np.arange(40, 45)
        feasible = pmf.feasible_grid(support, [41.5, 44, np.nan], 0)
        p = pmf.normalize(np.ones((3, 5)), feasible)
        result = pmf.complete_distribution(p, np.array([2, 4, -1]), np.array([.6, .7, np.nan]))
        np.testing.assert_allclose(result, [[0, 0, .6, .2, .2], [0, 0, 0, 0, 1], [.2] * 5], atol=1e-7)

    def test_composite_loss_is_differentiable(self):
        model = pmf.SettlementCalibration()
        mass = torch.tensor([[.1, .6, .3], [.4, .4, .2]])
        possible = torch.tensor([[True, True, True], [False, True, True]])
        predicted = model(mass, possible, torch.tensor([3., 16.]))
        terms = pmf.settlement_losses(predicted, torch.tensor([1, 2]), torch.tensor([[0, 0, 1], [0, 1, 1]]),
                                      torch.tensor([0, 1]), 2)
        terms.mean().backward()
        self.assertTrue(torch.isfinite(model.coefficients.grad).all())
        self.assertEqual(predicted[1, 0].item(), 0.)

    def test_zero_residual_preserves_market_prior(self):
        model = pmf.MarketCorrection(4)
        p = torch.tensor([[.25, .75, 0.], [.1, .2, .7]])
        possible = torch.tensor([[True, True, False], [True, True, True]])
        corrected, delta = model(torch.randn(2, 3, 4), p, possible, .001)
        torch.testing.assert_close(corrected, p)
        self.assertEqual(delta.abs().sum().item(), 0.)

    def test_brier_decomposition_retains_the_binning_remainder(self):
        rows = pd.DataFrame({"model": ["example"] * 3, "day": ["a", "b", "c"], "hour": [4, 4, 4],
                             "p": [[.34, .66, 0.], [.39, .61, 0.], [.1, .1, .8]],
                             "n_contracts": [2, 2, 3], "winner_index": [0, 1, 2]})
        calibration, _, parts = contract_reliability(rows)
        self.assertEqual(int(calibration["count"].sum()), 7)
        identity = parts.reliability - parts.resolution + parts.uncertainty + parts.binning_remainder
        np.testing.assert_allclose(identity, parts.observed_brier)


class TemporalTests(unittest.TestCase):
    def test_metadata_and_market_history_never_enter_early(self):
        issue = pd.date_range("2026-11-06 15:00Z", periods=4, freq="h").as_unit("ns")
        day = "2026-11-06"
        frame = pd.DataFrame({"day": day, "issue_at": issue})
        events = pd.DataFrame({"day": [day], "event_ticker": ["E"], "actual": [45], "winner": ["B"],
                               "actual_available_at": [issue[-1]], "settlement_at": [issue[-1]],
                               "open_at": [issue[0]], "close_at": [issue[-1]]})
        contracts = pd.DataFrame({"event_ticker": ["E", "E"], "ticker": ["A", "B"],
                                  "created_time": [issue[0], issue[1]], "open_time": [issue[0], issue[0]],
                                  "close_time": [issue[-1], issue[-1]],
                                  "low": [-np.inf, 45], "high": [44, np.inf]})
        records = []
        for stamp in issue:
            records.extend(dict(day=day, event_ticker="E", issue_at=stamp, ticker=ticker,
                                source="midpoint" if not (stamp == issue[1] and ticker == "A") else "missing",
                                candle_end_at=stamp, trade_at=pd.NaT, price_age=0, raw_probability=p)
                           for ticker, p in [("A", .25), ("B", .65)])
        prices = pd.DataFrame(records)
        audit, _, groups, _, market, lag = price_snapshots(frame, events, contracts, prices, np.arange(42, 49))
        np.testing.assert_array_equal(audit.complete, [False, False, True, False])
        self.assertEqual(groups[0], -1)
        self.assertFalse(audit.market_window.iat[-1])
        self.assertTrue(np.isnan(lag[2, :, 0]).all())
        np.testing.assert_allclose(market[2], [5 / 18, 13 / 18])
        prices.loc[(prices.issue_at == issue[2]) & prices.ticker.eq("A"), "candle_end_at"] = issue[3]
        with self.assertRaisesRegex(ValueError, "after issuance"):
            price_snapshots(frame, events, contracts, prices, np.arange(42, 49))

    def test_purging_respects_label_availability_and_date_bootstrap(self):
        frame = pd.DataFrame({"day": ["2026-01-02", "2026-01-02", "2026-01-03"],
                              "issue_at": pd.to_datetime(["2026-01-01T21:00Z", "2026-01-02T20:00Z", "2026-01-02T21:00Z"]),
                              "label_at": pd.to_datetime(["2026-01-03T08:00Z"] * 3), "score": [1., 1., 3.]})
        self.assertFalse(fit_before(frame, "2026-01-03").any())
        result = paired_difference(frame, frame.assign(score=0.), "score", draws=100, seed=42)
        self.assertEqual(result["delta"], 2.)
        self.assertEqual(result["n_days"], 2)
        self.assertEqual(result["n_issues"], 3)


if __name__ == "__main__":
    unittest.main()
