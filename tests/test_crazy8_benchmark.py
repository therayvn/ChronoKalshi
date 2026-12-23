import unittest

import numpy as np
import pandas as pd

from chronokalshi.forecast.crazy8_benchmark import CRAZY8, civil_bounds, paired, raw_high, score
from chronokalshi.forecast.crazy8_history import missing_windows


class Crazy8BenchmarkTest(unittest.TestCase):
    def test_dst_days_and_strict_valid_time_with_missing_leads(self):
        starts, ends = civil_bounds(["2026-03-08", "2026-11-01"])
        self.assertEqual(list((ends - starts).total_seconds() / 3600), [23, 25])
        times = pd.date_range(starts[0], periods=3, freq="h")
        adjusted, full = raw_high(times[1], times, np.array([np.nan, 80., 60.]), 65.)
        self.assertEqual(adjusted, 65.)
        self.assertTrue(np.isnan(full))
        adjusted, _ = raw_high(times[0], times, np.array([77., np.nan, 70.]), 65.)
        self.assertTrue(np.isnan(adjusted))
        self.assertEqual(raw_high(times[-1], times, np.array([60., 70., 80.]), 65.), (65., 80.))

    def test_score_uses_integer_points_and_paired_dates(self):
        rows = pd.DataFrame(dict(day=["2026-01-01"] * 3 + ["2026-01-02", "2026-01-03"], actual=[2] * 5))
        grid = np.arange(-1, 7)
        mass = np.eye(len(grid))[[3, 3, 3, 1, 3]]
        scores = score(rows, {CRAZY8: mass}, grid, {"raw": np.array([1.5, 2., 2., 4., np.nan])})
        np.testing.assert_allclose(scores["raw"].crps, scores["raw"].absolute, equal_nan=True)
        np.testing.assert_allclose(scores[CRAZY8].crps, scores[CRAZY8].rps)
        result = paired(scores[CRAZY8], scores["raw"], rows, rows.index, {}, intervals=False)
        self.assertEqual((result["days"], result["issues"]), (2, 4))
        self.assertEqual(result["reference_crps"], 1.)
        self.assertEqual(result["crazy_crps"], 1.)
        self.assertEqual(result["skill"], 0.)

    def test_cache_requests_only_dates_with_missing_hours(self):
        hours = pd.date_range("2026-01-01", periods=96, freq="h", tz="UTC")
        cached = hours.delete([0, 1, 32, 75])
        dates = [(a.day, b.day) for a, b in missing_windows(hours, cached)]
        self.assertEqual(dates, [(1, 2), (4, 4)])
        self.assertEqual(list(missing_windows(hours, hours)), [])


if __name__ == "__main__":
    unittest.main()
