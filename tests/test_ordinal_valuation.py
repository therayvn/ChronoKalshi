"""Regression tests for fold provenance, settlement transitions and valuation."""

import unittest

import numpy as np
import pandas as pd

from chronokalshi.ordinal_valuation.calibration import SimplexCalibrator
from chronokalshi.ordinal_valuation.data import expanding_folds, history_before, meta_partitions
from chronokalshi.ordinal_valuation.execution import ExecutionValuationGate, FeeScenario, bucket_sensitivity
from chronokalshi.ordinal_valuation.features import ThresholdFeatureBuilder
from chronokalshi.ordinal_valuation.heads import HeadConfig, OrdinalPricingHead
from chronokalshi.ordinal_valuation.probability import (
    BucketLadder, BucketValuationEngine, MonotonicSurvivalProjection, SettlementOperator, from_survival, survival,
)


class ChronologyTests(unittest.TestCase):
    def test_folds_hold_every_issue_for_each_date_and_purge_late_labels(self):
        days = pd.date_range("2024-01-01", periods=430, tz="UTC").repeat(2)
        rows = pd.DataFrame({"day": days.strftime("%Y-%m-%d"),
                             "issue_at": days + pd.to_timedelta(np.tile([5, 14], 430), unit="h"),
                             "label_at": days + pd.Timedelta(hours=30)})
        rows.loc[rows.day.eq("2024-06-28"), "label_at"] += pd.Timedelta(days=4)
        for train, calibration, evaluation in expanding_folds(rows, "2025-02-01"):
            current = rows.iloc[evaluation]
            self.assertTrue(current.groupby("day").size().eq(2).all())
            for past in (rows.iloc[train], rows.iloc[calibration]):
                self.assertLess(past.day.max(), current.day.min())
                self.assertLess(past.label_at.max(), current.issue_at.min())
            self.assertLess(rows.label_at.iloc[train].max(), rows.issue_at.iloc[calibration].min())
        phases = meta_partitions(rows.iloc[360:].reset_index(drop=True), "2025-02-01")
        self.assertTrue((sum(phases.values()) <= 1).all())
        self.assertFalse(history_before(rows, pd.Timestamp("2024-07-01", tz="UTC"), "2024-07-01")
                         [rows.day.eq("2024-06-28")].any())


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.arange(66, 77)
        self.operator = SettlementOperator(self.grid)
        self.ladder = BucketLadder(np.array([-np.inf, 70, 72]), np.array([69, 71, np.inf]))

    def test_half_degree_rounding_and_contract_cutpoints(self):
        mass = self.operator.from_draws([[30, 69.4999, 69.5, 71.4999, 71.5, 140]])
        expected = [[2 / 6, 2 / 6, 2 / 6]]
        np.testing.assert_allclose(BucketValuationEngine(self.operator).bucket_probabilities(mass, self.ladder), expected)
        mass = self.operator.from_draws([[20., 21.1, 22.2]], celsius=True)
        np.testing.assert_array_equal(self.grid[mass[0] > 0], [68, 70, 72])
        with self.assertRaises(ValueError):
            BucketLadder(np.array([-np.inf, 71]), np.array([69, np.inf])).membership(self.grid)

    def test_celsius_transition_supplies_soft_evidence(self):
        _, lo, hi = self.operator.celsius_evidence(21., 1.)
        self.assertEqual((lo, hi), (69, 70))
        _, refined_lo, refined_hi = self.operator.celsius_evidence(21.1, .1)
        self.assertEqual((refined_lo, refined_hi), (70, 70))
        mass = self.operator.from_draws([[68., 73.]])
        result = SettlementOperator(self.grid, .5).apply(mass, mass, estimated_low=lo, estimated_high=hi)
        np.testing.assert_allclose(result[0, [2, 3, 4, 7]], [.25, .125, .125, .5])
        hard = self.operator.apply(result, mass, confirmed_floor=70.)
        self.assertTrue((hard[0, :4] == 0).all())
        self.assertAlmostEqual(hard.sum(), 1.)

    def test_invalid_ordinal_mass_falls_back_to_feasible_fundamental(self):
        base = self.operator.from_draws([[68., 73.]])
        with self.assertLogs("chronokalshi.ordinal_valuation.probability", level="WARNING"):
            result = self.operator.apply(np.full_like(base, np.nan), base, confirmed_floor=70.)
        np.testing.assert_array_equal(self.grid[result[0] > 0], [73])

    def test_weighted_monotone_projection_and_round_trip(self):
        raw = np.array([[.8, .2, .6, .15]])
        projected = MonotonicSurvivalProjection.transform(raw, weights=[1, 3, 1, 1])
        np.testing.assert_allclose(projected, [[.8, .3, .3, .15]])
        self.assertEqual(MonotonicSurvivalProjection.violations(raw)[1].item(), 1)
        np.testing.assert_allclose(survival(from_survival(projected)), projected)

    def test_neural_parameterizations_are_monotone_on_unseen_ladders(self):
        mass = self.operator.from_draws([[68, 70, 73], [69, 72, 75], [70, 74, 76]] * 4)
        issue = pd.date_range("2026-06-01", periods=len(mass), tz="UTC")
        rows = pd.DataFrame({"issue_at": issue, "observed_extreme": np.arange(len(issue)) % 4 + 67.})
        design = ThresholdFeatureBuilder(self.grid, radius=3).transform(rows, mass)
        labels = design.threshold_targets(np.array([69, 71, 74] * 4), self.grid)
        for kind in ("neural", "monotone_residual"):
            head = OrdinalPricingHead(HeadConfig(kind, epochs=1)).fit(design, labels, np.arange(8))
            curve = head.predict(design, np.arange(8, 12))
            self.assertTrue((np.diff(curve, axis=1) <= 0).all())
            _, buckets = BucketValuationEngine(self.operator).from_curves(curve, mass[8:], self.ladder)
            np.testing.assert_allclose(buckets.sum(axis=1), 1.)

    def test_calibration_rechecks_feasibility_on_the_integer_grid(self):
        probability = self.operator.from_draws([[68, 70, 71, 74], [69, 70, 75, 76]] * 20)
        actual = np.array([70, 75] * 20)
        args = dict(hours=np.arange(40) % 24, fundamental=probability, high_age=np.ones(40))
        for method in ("temperature", "clock_temperature", "conditional", "isotonic", "dirichlet", "shrinkage"):
            fitted = SimplexCalibrator(method, self.grid).fit(probability, actual, days=np.arange(40), **args)
            calibrated = self.operator.apply(fitted.transform(probability, **args), probability, confirmed_floor=70)
            self.assertTrue((calibrated[:, :4] == 0).all())
            np.testing.assert_allclose(calibrated.sum(axis=1), 1.)

    def test_execution_uses_asks_and_requires_depth(self):
        gate = ExecutionValuationGate(FeeScenario(.07, .0175, .01))
        value = gate.value([.7], [.39], [.45], quantity=3, yes_depth=[2], no_depth=[5], downside=[.15])
        np.testing.assert_allclose(value["quote"], [[.45, .61]])
        np.testing.assert_array_equal(value["executable"], [[False, True]])
        self.assertFalse(value["pass_gate"].any())
        self.assertFalse(gate.value([.7], [.39], [.45], maker=True)["executable"].any())
        self.assertEqual(gate.portfolio([.7, .3], [1, 1], [0, 0])["payout_sd"], 0.)
        mass = self.operator.from_draws([[69, 70, 73]])
        impact = bucket_sensitivity(BucketValuationEngine(self.operator), mass, self.ladder)
        self.assertTrue((impact["max_change"] > 0).any())
        for p in impact["scenarios"].values():
            np.testing.assert_allclose(p.sum(axis=1), 1.)


if __name__ == "__main__":
    unittest.main()
