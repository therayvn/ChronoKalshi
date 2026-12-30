"""Regression checks for the new target, causality and settlement lower bound."""

import unittest

import numpy as np
import pandas as pd

from chronokalshi.forecast.data import forecast_station_reports, running_extremes, station_grid
from chronokalshi.forecast.remaining_upside import (
    Forecast, calibrate, fit_calibration, reconstruct, settlement_bucket_probabilities, targets,
)
from chronokalshi.forecast.remaining_upside_evaluation import paired_rows
from chronokalshi.forecast.remaining_upside_features import historical_warming, station_high
from chronokalshi.forecast.remaining_upside_run import partitions
from chronokalshi.forecast.remaining_upside_trees import fit_point_spread



class RemainingUpsideTests(unittest.TestCase):
    def test_station_feeds_respect_release_times_in_state_and_running_high(self):
        observed = pd.Timestamp("2026-07-04 17:00", tz="UTC")
        ticks = pd.date_range(observed, periods=7, freq="min")
        records = pd.DataFrame({
            "station": ["KNYC", "KNYC", "KNYC", "KNYC", "KLGA", "KLGA"],
            "source": ["iem_metar", "iem_minute", "noaa_asos_minute", "noaa_ghcnh", "iem_minute", "iem_minute"],
            "observed_at": [observed] * 5 + [ticks[1]],
            "received_at": [pd.NaT] * 5 + [ticks[5]],
            "record_id": range(6),
            "temp_f": [72., 100., 101., 102., 73., 76.],
        })
        settings = {"station_feed_delay_minutes": 2}
        cohort = pd.DataFrame({"day": "2026-07-04", "issue_at": ticks, "observation_cutoff_utc": ticks})
        center = forecast_station_reports(records, "KNYC", settings)
        airport = forecast_station_reports(records, "KLGA", settings)
        for reports, expected in ((center, [np.nan, np.nan, 72., 72., 72., 72., 72.]),
                                  (airport, [np.nan, np.nan, 73., 73., 73., 76., 76.])):
            np.testing.assert_allclose(station_grid(reports, ticks, 75, 5).temp_f, expected)
            np.testing.assert_allclose(running_extremes(reports, cohort, "max"), expected)
            np.testing.assert_allclose(station_high(reports, cohort)[0], expected)

    def test_listed_buckets_keep_tail_probability_and_partition_the_grid(self):
        mass = np.array([[.1, .2, .3, .4], [.4, .1, .2, .3]])
        buckets = settlement_bucket_probabilities(mass, [72, 73, 74, 75], [-np.inf, 74], [73, np.inf])
        np.testing.assert_allclose(buckets, [[.3, .7], [.5, .5]])
        with self.assertRaises(ValueError):
            settlement_bucket_probabilities(mass, [72, 73, 74, 75], [-np.inf, 75], [73, np.inf])
    def test_targets_and_reconstruction_distinguish_latest_from_running_high(self):
        rows = pd.DataFrame({"KNYC__temp_f": [51., 56.], "observed_extreme": [54.2, 58.8], "actual": [59., 58.]})
        np.testing.assert_allclose(targets(rows, "latest"), [8., 2.])
        np.testing.assert_allclose(targets(rows, "high"), [4.8, -.8])
        for objective in ("latest", "high"):
            draws = reconstruct([[-1., 2.], [-3., 6.]], rows, objective)
            assert (draws >= rows.observed_extreme.to_numpy()[:, None]).all()
            assert np.isclose(draws[0, 0], 54.2)
            mass = Forecast.uniform(draws).mass({"outcome_min": 0, "outcome_max": 100})
            assert (mass.argmax(axis=1) >= np.floor(rows.observed_extreme + .5) + 1).all()


    def test_calibration_preserves_atom_and_disallows_new_support(self):
        rows = pd.DataFrame({"observed_extreme": [73.5, 74.], "actual": [74., 76.],
                             "stage": "intraday", "minutes_left": 40, "day": ["2025-07-01", "2025-07-02"]})
        conditional = np.array([[75., 76.], [75., 77.]])
        baseline = Forecast.hurdle(conditional, rows.observed_extreme.to_numpy(), np.array([.3, .8]))
        np.testing.assert_allclose(baseline.exceed(rows.observed_extreme), [.3, .8])
        fitted = fit_calibration(baseline, rows, 19)
        calibrated = calibrate(baseline, rows, fitted)
        np.testing.assert_allclose(calibrated.weights.sum(axis=1), 1.)
        np.testing.assert_array_equal(calibrated.draws, baseline.draws)
        assert (calibrated.weights[:, 0] > 0).all()


    def test_station_peak_waits_for_publication_and_uses_target_day(self):
        rows = pd.DataFrame({"day": ["2026-07-04"] * 3,
                             "observation_cutoff_utc": pd.to_datetime(
                                 ["2026-07-04 06:00", "2026-07-04 07:00", "2026-07-04 08:00"], utc=True)})
        reports = pd.DataFrame({"temp_f": [45., 50., 62.], "priority": 0, "record_id": range(3),
                                "observed_at": pd.to_datetime(
                                    ["2026-07-04 04:00", "2026-07-04 05:30", "2026-07-04 06:30"], utc=True),
                                "available_at": pd.to_datetime(
                                    ["2026-07-04 04:00", "2026-07-04 05:30", "2026-07-04 07:15"], utc=True)})
        high, age = station_high(reports, rows)
        np.testing.assert_allclose(high, [50., 50., 62.])
        np.testing.assert_allclose(age, [.5, 1.5, 1.5])


    def test_historical_warming_groups_by_time_to_cli_close(self):
        days = pd.date_range("2026-10-22", periods=11, tz="UTC")
        rows = pd.DataFrame({"day": days.strftime("%Y-%m-%d"), "issue_at": days + pd.Timedelta(hours=6),
                             "label_at": days + pd.Timedelta(hours=29, minutes=30), "hour": [2.] * 10 + [1.],
                             "minutes_left": 1380, "observed_extreme": 68., "actual": 70.,
                             "season": "SON", "regime": "other"})
        np.testing.assert_allclose(historical_warming(rows).iloc[-1], [2., 2., 0.])
        rows.loc[10, "minutes_left"] = 1440
        self.assertTrue(historical_warming(rows).iloc[-1].isna().all())

    def test_validation_partitions_exclude_results_published_after_calibration_starts(self):
        dates = pd.date_range("2025-01-01", periods=7, tz="UTC")
        rows = pd.DataFrame({"issue_at": dates, "day": dates.strftime("%Y-%m-%d"),
                             "label_at": dates + pd.Timedelta(days=1),
                             "split": ["train"] + ["validation"] * 4 + ["test"] * 2})
        train, select, calibrate_ids, test = partitions(rows)
        assert train.tolist() == [0]
        assert select.tolist() == [1]
        assert calibrate_ids.tolist() == [3, 4]
        assert test.tolist() == [5, 6]


    def test_point_spread_accepts_filtered_validation_dataframe(self):
        class Point:
            def predict(self, x):
                return np.array([4., 5.])

        rows = pd.DataFrame({"actual": [59., 61.], "observed_extreme": [54., 55.], "minutes_left": [180, 240],
                             "stage": "intraday", "day": ["2025-07-01", "2025-07-02"]}, index=[99, 104])
        checkpoint = dict(center=Point(), objective="high", sources=("ifs",))
        fit_point_spread(checkpoint, rows, rows, {"samples": 11})
        np.testing.assert_allclose(checkpoint["spread"][0], 1.)


    def test_pairwise_comparison_does_not_score_unshared_issues(self):
        times = pd.date_range("2025-01-01", periods=3, tz="UTC")
        left = pd.DataFrame(dict(day=times.strftime("%Y-%m-%d"), issue_at=times, crps=[4., 9., 2.]))
        right = left.iloc[[0, 2]].assign(crps=[1., 1.])
        days = pd.Index(left.day)
        result, = paired_rows(left, right, days, np.ones((3, 3)), None)
        assert result["forecasts"] == 2
        assert result["improvement"] == 2.


    def test_retrospective_includes_ifs_edge_window(self):
        from chronokalshi.forecast.consolidated_evaluation import comparisons

        issue = pd.Timestamp("2025-12-01 18:00", tz="UTC")
        row = dict(day="2025-12-01", issue_at=issue, hour=13, configuration="IFS", objective="high",
                   calibrated=True, upside_regime="zero", rounding_regime="exact", afternoon_regime="other",
                   bucket_boundary="Adjacent", bucket_brier=.5, bucket_log_loss=1., exceedance_brier=.2)
        active = row | dict(model="active", role="primary", method="hurdle", variant="corrected",
                            architecture="xgboost", crps=.5)
        archived = row | dict(model="archived", role="retired", method="frozen", variant="legacy",
                              architecture="static_gnn", crps=1.)
        settings = dict(seed=19, bootstrap_block_days=7, bootstrap_repeats=10)
        result = comparisons(pd.DataFrame([active, archived]), settings, retrospective=True)
        window = result.loc[result.group.eq("historical_ifs_edge")].iloc[0]
        self.assertEqual(window.issues, 1)
        self.assertEqual(window.crps_improvement, .5)
