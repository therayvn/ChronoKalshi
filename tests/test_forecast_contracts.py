"""Regressions for forecast-time eligibility and common settlement distributions."""

import unittest

import numpy as np
import pandas as pd

from chronokalshi.forecast.data import running_extremes, schedule, split_days
from chronokalshi.forecast.distributions import Distribution, constrain, quantile_samples
from chronokalshi.forecast.evaluate import _payload, _reference_skill
from chronokalshi.forecast.models import Prediction, raw_predictions
from chronokalshi.forecast.nwp import select


class ForecastContracts(unittest.TestCase):
    def test_climate_day_and_schedule_keep_both_fall_back_hours(self):
        frame = schedule("2024-11-03", "2024-11-04", 60)
        self.assertEqual(frame.clock_et.iat[0], "10:00")
        self.assertEqual(frame.loc[frame.clock_et.eq("01:00") & frame.local_day_offset.eq(0), "offset_et"].tolist(),
                         ["-0400", "-0500"])
        self.assertFalse(frame.checkpoint.duplicated().any())
        self.assertEqual(frame.iloc[-1].checkpoint, "endpoint")
        self.assertEqual(frame.iloc[-1].minutes_left, 0)
        summer = schedule("2024-07-01", "2024-07-02", 15)
        self.assertEqual(summer.iloc[-1].clock_et, "01:00")
        self.assertEqual(summer.iloc[-1].local_day_offset, 1)
        self.assertEqual(summer.end_at.iat[0] - summer.start_at.iat[0], pd.Timedelta(days=1))

    def test_running_extreme_respects_receipt_and_target_window(self):
        frame = schedule("2024-07-01", "2024-07-02", 60)
        steam = frame.start_at.iat[0]
        reports = pd.DataFrame({
            "observed_at": [steam - pd.Timedelta(minutes=1), steam, steam + pd.Timedelta(minutes=40), frame.end_at.iat[0]],
            "available_at": [steam, steam, steam + pd.Timedelta(minutes=70), frame.end_at.iat[0]],
            "record_id": ["a", "b", "c", "d"], "priority": [1] * 4, "temp_f": [99., 71., 80., 100.],
        })
        maximum = running_extremes(reports, frame, "max")
        minimum = running_extremes(reports, frame, "min")
        self.assertTrue(np.isnan(maximum[0]))
        self.assertEqual(maximum[frame.issue_at.eq(steam + pd.Timedelta(hours=1))].item(), 71.)
        self.assertEqual(maximum[-1], 80.)
        self.assertEqual(minimum[-1], 71.)

    def test_splits_purge_overlapping_target_windows(self):
        frame = schedule("2024-07-01", "2024-07-10", 60)
        frame["label_at"] = frame.end_at + pd.Timedelta(hours=2)
        split = split_days(frame, dict(validation_start="2024-07-05", test_start="2024-07-08"), "2024-07-01")
        self.assertEqual(set(split[frame.day.eq("2024-07-04")]), {"excluded"})
        self.assertEqual(set(split[frame.day.eq("2024-07-07")]), {"excluded"})
        self.assertEqual(set(split[frame.day.eq("2024-07-08")]), {"test"})

    def test_members_are_extremized_independently_before_pooling(self):
        frame = schedule("2024-07-01", "2024-07-02", 60)
        frame["observed_extreme"] = 65.
        valid = pd.date_range(frame.start_at.iat[0], periods=24, freq="h")
        init = frame.issue_at.iat[0]
        forecasts = pd.concat([pd.DataFrame(dict(model="gefs", source="native", station="KNYC",
            init_at=init, valid_at=valid, member=member,
            temp_f=np.where(np.arange(24) == spike, peak, 64.)))
            for member, spike, peak in [("a", 10, 88.), ("b", 13, 92.)]], ignore_index=True)
        # A warmer run initialized after issuance cannot alter that forecast.
        forecasts = pd.concat([forecasts, forecasts.assign(init_at=init + pd.Timedelta(hours=2), temp_f=115.)])
        forecasts = forecasts.reindex(columns=["model", "source", "station", "init_at", "valid_at", "member", "temp_f",
            "dewpoint_f", "cloud_cover", "wind_speed_10m", "wind_direction_10m", "shortwave_radiation",
            "boundary_layer_height", "snow_depth", "precipitation", "temperature_850hPa"])
        settings = dict(trajectory_minutes=60, max_run_age_hours=36, stitch_order=["hrrr"], target="max")
        products = select(frame, forecasts, ["KNYC"], settings, "max")
        results = {p.name: p for p in raw_predictions(frame, products, settings, np.ones(len(frame), dtype=bool))}
        np.testing.assert_array_equal(results["raw_gefs"].samples[0], [88., 92.])
        self.assertEqual(products["gefs"]["provenance"][0][0][1], init)
        self.assertEqual(results["raw_gefs_observed"].samples[len(frame) - 1].item(), 65.)
        self.assertNotIn(len(frame) - 1, results["raw_gefs"].samples)

    def test_vectorized_archiving_preserves_distribution_contract(self):
        samples = np.array([-70., 68.4, 70., 70., 144.])
        levels = np.array([.1, .5, .9])
        dist = Distribution(samples, -50, 130)
        outcomes, mass = dist.pmf()
        self.assertEqual(outcomes.tolist(), [-51, 68, 70, 131])
        self.assertAlmostEqual(mass.sum(), 1.)
        prediction = Prediction("test", "example", "empirical", {0: samples}, np.array([True]))
        records, scores = _payload(prediction, [0], levels, -50, 130, np.array([70.]), np.array([True]), np.array([.7]))
        np.testing.assert_allclose(records[0]["pmf_probabilities"], mass)
        for key, value in dist.scores(70., levels, .7).items():
            self.assertAlmostEqual(scores[0][key], value)
        drawn = quantile_samples([[90, 70, 80]], levels, 101)
        self.assertTrue((np.diff(drawn[0]) >= 0).all())
        self.assertGreaterEqual(constrain(drawn, [78], "max", 2).min(), 76)
        self.assertLessEqual(constrain(drawn, [78], "min", 2).max(), 80)

    def test_multilabel_regimes_keep_one_reference_score_per_issue(self):
        stamp = pd.Timestamp("2024-07-01T22:00:00Z")
        rows = pd.DataFrame([("raw_ifs", "cloud", 2.), ("raw_ifs", "rain", 2.),
                             ("model", "cloud", 1.), ("model", "rain", .5)],
                            columns=["model", "regime", "crps"]).assign(day="2024-07-02", issue_at=stamp)
        skill = _reference_skill(rows, ["model", "regime"], "raw_ifs", "ifs")
        result = skill.loc[skill.model.eq("model")].set_index("regime")
        self.assertAlmostEqual(result.at["cloud", "crps_skill_ifs"], .5)
        self.assertAlmostEqual(result.at["rain", "crps_skill_ifs"], .75)
        self.assertEqual(result.reference_n_ifs.tolist(), [1, 1])


if __name__ == "__main__":
    unittest.main()
