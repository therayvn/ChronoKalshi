import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from chronokalshi.forecast.blending import fit_pool, frozen_pool
from chronokalshi.forecast.data import schedule
from chronokalshi.forecast.evaluate import _payload
from chronokalshi.forecast.extended import raw_final_outcomes
from chronokalshi.forecast.extended_metrics import block_indices, clock_slot
from chronokalshi.forecast.models import Prediction
from chronokalshi.forecast.stitched import load


class ExtendedForecastContracts(unittest.TestCase):
    def test_frozen_blend_blends_probability_mass_without_resampling(self):
        manifest = dict(selected="ensemble_dynamic", constituents={"A": "a", "B": "b"},
                        disagreement_threshold_f=1., parameters={
                            "equal": {"all": [.5, .5]}, "static": {"all": [.25, .75]},
                            "issuance": {}, "regime": {},
                            "dynamic": {"('Overnight', 'windy', 'low')": [.8, .2]},
                        })
        a = np.array([.17, .83, 0.])
        b = np.array([0., .22, .78])
        pool, weights = frozen_pool(manifest, {"a": a, "b": b}, forecast_stage="Midday", available_regime="clear")
        np.testing.assert_allclose(pool, a * .25 + b * .75)
        self.assertEqual(weights, {"a": .25, "b": .75})
        pool, weights = frozen_pool(manifest, {"a": a, "b": b}, forecast_stage="Overnight", available_regime="windy")
        np.testing.assert_allclose(pool, a * .8 + b * .2)
        self.assertEqual(weights, {"a": .8, "b": .2})
        pool, weights = frozen_pool(manifest, {"b": b}, forecast_stage="Midday", available_regime="clear")
        np.testing.assert_allclose(pool, b)
        self.assertEqual(weights, {"a": 0., "b": 1.})

    def test_crps_optimization_minimizes_the_mixture_loss(self):
        cdf = np.array([[[1.], [0.]], [[1.], [0.]], [[1.], [0.]]])
        truth = np.array([[True], [True], [False]])
        weights = fit_pool(cdf, truth, ["day1", "day1", "day2"], np.array([.9, .1]), 0.)
        np.testing.assert_allclose(weights, [.5, .5], atol=1e-8)

    def test_archive_uses_exact_blend_when_samples_are_an_approximation(self):
        prediction = Prediction("blend", "ensemble", "exact_linear_pool", {0: np.array([0., 1.])},
                                np.array([True]), probability_mass={0: np.array([0., .27, .73, 0.])})
        payload, score = _payload(prediction, [0], np.array([.5]), 0, 1, np.array([1.]), np.array([True]),
                                  np.array([.5]), settlement_crps=True)
        np.testing.assert_allclose(payload[0]["pmf_probabilities"], [.27, .73])
        self.assertAlmostEqual(payload[0]["mean"], .73)
        self.assertAlmostEqual(score[0]["crps"], .27**2)

    def test_initialized_remaining_window_forecasts_the_final_daily_maximum(self):
        start = pd.Timestamp("2026-07-01 05:00", tz="UTC")
        frame = pd.DataFrame(dict(day=["2026-07-01"] * 2, start_at=[start, start],
                                  issue_at=[start + pd.Timedelta(hours=16)] * 2,
                                  observed_extreme=[80., np.nan]))
        model = Prediction("raw_gfs", "raw_nwp", "point", {0: np.array([70.]), 1: np.array([70.])},
                           np.ones(2, dtype=bool), trajectories={
                               i: (["deterministic"], np.array([[75., 70.]])) for i in range(2)
                           })
        blended, full = raw_final_outcomes(frame, [model], np.zeros(2, dtype=bool), {"target": "max"})
        self.assertEqual(blended.samples[0].item(), 80.)
        self.assertEqual(blended.samples[1].item(), 75.)
        self.assertEqual(full.samples[0].item(), 75.)

    def test_local_clock_and_calendar_block_resampling(self):
        cohort = schedule("2025-10-31", "2025-11-05", 60)
        slot = clock_slot(cohort)
        self.assertTrue(slot.loc[cohort.clock_et.eq("10:00") & cohort.local_day_offset.eq(-1)].eq(-14).all())
        self.assertTrue(slot.loc[cohort.minutes_left.eq(0)].eq(25).all())
        days = pd.Index(cohort.day.unique())
        idx = block_indices(days, {"seed": 1, "bootstrap_block_days": 3, "bootstrap_repeats": 8})
        self.assertTrue((np.diff(idx[:, :3], axis=1) == 1).all())
        self.assertTrue((idx < len(days)).all())

    def test_stitched_weather_uses_only_released_native_grid_points(self):
        root = Path("lake")
        path = root / "normalized/nwp/source=open_meteo_history/model=ifs025/month=2026-07/rows.parquet"
        times = pd.date_range("2026-07-01 09:00", periods=8, freq="h", tz="UTC")
        rows = pd.DataFrame(dict(
            station="KNYC", provider_model="ecmwf_ifs025", valid_at=times,
            init_at=pd.Series(pd.NaT, index=range(len(times)), dtype="datetime64[ns, UTC]"),
            units_json='{"temp_f":"degF"}', temp_f=[71., 99., 90., 75., 120., 88., 100., 107.]))
        issue = pd.Timestamp("2026-07-01 14:00", tz="UTC")
        slot = pd.DataFrame(dict(issue_at=[issue], start_at=[issue.normalize() + pd.Timedelta(hours=5)],
                                 KNYC__temp_f=[74.]))
        with patch.object(Path, "glob", return_value=[path]), patch.object(pd, "read_parquet", return_value=rows):
            features, loaded = load(root, slot, ["KNYC"], dict(stitched_lag_hours=3, nwp_models={"ifs025": 180},
                                                               target="max"))
        self.assertEqual(features.nwp__ifs025_temp_f.iat[0], 71.)
        self.assertEqual(features.nwp__past_day_extreme.iat[0], 71.)
        self.assertEqual(loaded.coverage.observed_native_hours.iat[0], 1)


if __name__ == "__main__":
    unittest.main()
