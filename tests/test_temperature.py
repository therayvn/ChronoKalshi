"""Regression coverage for KNYC report quantization and as-of settlement floors."""

import unittest

import numpy as np
import pandas as pd

from chronokalshi.forecast.remaining_upside import Forecast, integrate_high_uncertainty, reconstruct, targets
from chronokalshi.temperature import HIGH_COLUMNS, asos_fahrenheit, running_high


class KNYCRunningHighTests(unittest.TestCase):
    def test_inverse_celsius_cells_use_the_station_fahrenheit_grid(self):
        nominal, lower, upper = asos_fahrenheit([21, 27, -1, 0], 1.)
        np.testing.assert_allclose(nominal, [69.8, 80.6, 30.2, 32.])
        np.testing.assert_equal(lower, [69, 80, 30, 32])
        np.testing.assert_equal(upper, [70, 81, 31, 32])
        np.testing.assert_equal(asos_fahrenheit([21.1, 26.7, -.6], .1)[0], [70, 80, 31])
        self.assertTrue(np.isnan(asos_fahrenheit(0, 1., negative_zero=True)[1]))

    def test_finer_duplicate_only_replaces_coarse_report_after_its_receipt(self):
        at = pd.Timestamp("2026-07-01 05:00", tz="UTC")
        observed = at + pd.Timedelta(hours=12)
        minute = pd.Timedelta(minutes=1)
        reports = pd.DataFrame({
            "observed_at": [observed - minute, observed, observed, at + pd.Timedelta(days=1)],
            "available_at": [observed - minute, observed, observed + minute, at + pd.Timedelta(days=1)],
            "temp_f": np.array([68., 70., 69., 85.], dtype=np.float32), "source": "iem_metar",
            "metar": ["KNYC 20/11 RMK T02000110", "KNYC 21/11", "KNYC 21/11 RMK T02060110", "KNYC 29/11"],
        })
        cohort = pd.DataFrame({"day": ["2026-07-01"] * 3 + ["2026-07-02"],
                               "issue_at": [observed, observed + minute, at + pd.Timedelta(days=1),
                                            at + pd.Timedelta(days=1)]})
        high = running_high(reports, cohort)
        np.testing.assert_allclose(high[HIGH_COLUMNS[0]], [69.8, 69., 69., 84.2])
        np.testing.assert_allclose(high[HIGH_COLUMNS[1]], [69., 69., 69., 84.])
        np.testing.assert_allclose(high[HIGH_COLUMNS[2]], [70., 69., 69., 85.])
        self.assertEqual(high[HIGH_COLUMNS[3]].iloc[:2].tolist(), ["metar_1c", "metar_0.1c"])

    def test_native_spike_is_averaged_and_waits_for_all_constituent_receipts(self):
        times = pd.date_range("2026-07-01 17:00", periods=5, freq="min", tz="UTC")
        late = times[-1] + pd.Timedelta(minutes=2)
        reports = pd.DataFrame({"observed_at": times, "available_at": [late, *times[1:]],
                                "temp_f": [80, 80, 81, 82, 80], "source": "iem_minute"})
        cohort = pd.DataFrame({"day": "2026-07-01", "issue_at": [times[-1], late]})
        result = running_high(reports, cohort)
        np.testing.assert_equal(result[HIGH_COLUMNS[0]].to_numpy(), [np.nan, 81.])
        np.testing.assert_equal(result[HIGH_COLUMNS[4]].to_numpy(), [np.nan, 0.])

    def test_negative_upside_keeps_the_feasible_lower_integer(self):
        rows = pd.DataFrame({"observed_extreme": [69.8], "actual": [69.],
                             HIGH_COLUMNS[1]: [69.], HIGH_COLUMNS[2]: [70.]})
        np.testing.assert_allclose(targets(rows, "high"), [-.8])
        estimate = reconstruct([[-1., 1.]], rows, "high")
        np.testing.assert_allclose(estimate, [[69., 70.8]])
        np.testing.assert_allclose(integrate_high_uncertainty(estimate, rows), [[69., 70.8, 70., 70.8]])

    def test_hurdle_uncertainty_preserves_weight_and_both_feasible_floor_outcomes(self):
        rows = pd.DataFrame({HIGH_COLUMNS[1]: [69.], HIGH_COLUMNS[2]: [70.]})
        base = Forecast.hurdle(np.array([[71.]]), np.array([69.]), np.array([.2]))
        mixed = base.integrate_bounds(rows)
        np.testing.assert_allclose(mixed.weights.sum(axis=1), 1.)
        np.testing.assert_allclose(mixed.mass({"outcome_min": 69, "outcome_max": 71}),
                                   [[0., .4, .4, .2, 0.]])
        self.assertTrue((np.diff(mixed.draws, axis=1) >= 0).all())

    def test_legacy_hurdle_keeps_a_fractional_report_floor(self):
        from chronokalshi.forecast.remaining_upside_trees import predict

        class Center:
            def predict(self, x):
                return np.full(len(x), np.log(.1))

        class Event:
            def predict_proba(self, x):
                return np.tile([.8, .2], (len(x), 1))

        rows = pd.DataFrame({"observed_extreme": [69.8], HIGH_COLUMNS[1]: [69.8]})
        checkpoint = dict(engine="xgboost", objective="high", method="zero_inflated", sources=(),
                          columns=[], variant="legacy", center=Center(), event=Event(), log_sd=.15)
        forecast = predict(checkpoint, rows, {"quantiles": [.5], "samples": 5})
        self.assertTrue((forecast.draws >= 69.8).all())
        np.testing.assert_allclose(forecast.mass({"outcome_min": 68, "outcome_max": 72}).sum(axis=1), 1.)
