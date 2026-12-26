import unittest

import numpy as np
import pandas as pd

from chronokalshi.event_surface.data import endpoint_moves
from chronokalshi.event_surface.evaluation import holm, walk_forward
from chronokalshi.event_surface.models import dynamic_correlation, rolling
from chronokalshi.event_surface.sample import outer, terminal_cov


class EventSurfaceTests(unittest.TestCase):
    def test_positive_short_horizon_covariance_obeys_total_covariance(self):
        p = np.array([.2, .2, .6])
        news = np.array([[.05, .05, -.1], [-.05, -.05, .1]])
        covariance = outer(news).mean(axis=0)
        self.assertGreater(covariance[0, 1], 0)
        self.assertLess(terminal_cov(p)[0, 1], 0)
        np.testing.assert_allclose(terminal_cov(p) - terminal_cov(p + news).mean(axis=0), covariance)

    def test_minute_endpoint_preserves_zero_but_excludes_switches_and_stale_marks(self):
        p = np.tile([.3, .3, .4], (3, 1))
        p[2] = [.29, .33, .38]
        reference = p.copy()
        midpoint = p.copy()
        midpoint[1, 1] = np.nan
        stamps = np.array([[1, 1, 1], [2, 2, 1], [3, 3, 1]])
        coherent, quote, raw = endpoint_moves(p, reference, midpoint, stamps, 1)
        np.testing.assert_allclose(coherent[0], 0.)
        np.testing.assert_allclose(coherent[1], p[2] - p[1])
        self.assertEqual(raw[0, 0], 0.)
        self.assertTrue(np.isnan(raw[:2, 1:]).all())
        self.assertTrue(np.isnan(quote[:2, 1:]).all())
        self.assertTrue(np.isnan(coherent[-1]).all())

    def test_covariance_estimators_are_psd_with_incomplete_history(self):
        base = np.array([[.1, -.02], [-.02, .07]])
        history = np.array([[[np.nan, .02], [-.1, .2]], [[np.nan, np.nan], [.2, np.nan]]])
        for model in (rolling, dynamic_correlation):
            matrix = model(history, base)
            self.assertTrue(np.isfinite(matrix).all())
            self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(), -1e-12)

    def test_walk_forward_embargo_excludes_full_days(self):
        days = pd.Series(["2026-08-01", "2026-08-02", "2026-08-03", "2026-08-03", "2026-08-04"])
        train, test, dates = next(walk_forward(days, "2026-08-03", "2026-08-04"))
        self.assertEqual(dates[0], "2026-08-01")
        self.assertEqual(train.tolist(), [True, False, False, False, False])
        self.assertEqual(test.tolist(), [False, False, True, True, True])

    def test_holm_preserves_missing_and_adjusts_ranked_tests(self):
        np.testing.assert_allclose(holm([.03, np.nan, .01, .5]), [.06, np.nan, .03, .5])


if __name__ == "__main__":
    unittest.main()
