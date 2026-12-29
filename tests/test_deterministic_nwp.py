"""Point-in-time regression checks for deterministic NWP replay."""

import tomllib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from chronokalshi.forecast.deterministic_evaluation import matched_test_mask, raw_forecasts
from chronokalshi.forecast.deterministic_features import conditional_history
from chronokalshi.forecast.deterministic_nwp import Runs
from chronokalshi.forecast.deterministic_run import DEFAULT_CONFIG, configuration, matched_coverage


class DeterministicNWPTests(unittest.TestCase):
    def test_delayed_older_cycle_never_replaces_current_run(self):
        runs = Runs("test", pd.DataFrame({
            "init_at": pd.to_datetime(["2026-06-01 00:00Z", "2026-06-01 01:00Z", "2026-06-01 02:00Z"]),
            "available_at": pd.to_datetime(["2026-06-01 03:00Z", "2026-06-01 05:00Z", "2026-06-01 04:00Z"]),
            "basis": ["recorded"] * 3, "file": ["unused"] * 3, "offset": [0, 6, 12], "length": [6] * 3,
        }), ["KNYC"], ["temperature_2m"], 8)
        issues = pd.to_datetime(["2026-06-01 02:59Z", "2026-06-01 04:00Z", "2026-06-01 05:00Z",
                                 "2026-06-01 10:00Z"])
        np.testing.assert_array_equal(runs.select(issues), [-1, 2, 2, -1])
        np.testing.assert_array_equal(runs.select(issues, previous=True), [-1, 0, 1, -1])

    def test_nbm_roll_falls_back_to_a_released_cycle_covering_the_cli_day(self):
        init = pd.to_datetime(["2026-11-01 01:00Z", "2026-11-01 02:00Z",
                               "2026-11-01 03:00Z", "2026-11-01 04:00Z"])
        released = pd.to_datetime(["2026-11-01 01:30Z", "2026-11-01 02:30Z",
                                   "2026-11-01 05:15Z", "2026-11-01 04:30Z"])
        run_index = pd.DataFrame({"init_at": init, "available_at": released, "basis": "recorded",
                                  "file": "fixture", "offset": np.arange(4) * 6, "length": 6})
        grid = np.full((4, 6, 1, 1), 10.)
        grid[:, 0] = np.nan
        runs = Runs("nbm", run_index, ["KNYC"], ["temperature_2m"], 25)
        rows = pd.DataFrame({"issue_at": pd.Timestamp("2026-11-01 05:00Z"),
                             "start_at": pd.to_datetime(["2026-10-31 05:00Z", "2026-11-01 05:00Z"]),
                             "end_at": pd.to_datetime(["2026-11-01 05:00Z", "2026-11-02 05:00Z"])})
        with patch("chronokalshi.forecast.deterministic_nwp.mapped_array", return_value=grid.reshape(-1, 1, 1)):
            current, previous = runs.select_target_runs(rows)
            np.testing.assert_array_equal(current, [1, 3])
            np.testing.assert_array_equal(previous, [0, 1])

    def test_conditional_errors_wait_for_publication(self):
        day = pd.date_range("2026-06-01", periods=8, tz="UTC")
        frame = pd.DataFrame({"day": day.strftime("%Y-%m-%d"), "issue_at": day + pd.Timedelta(hours=1),
                              "label_at": day + pd.Timedelta(hours=25), "actual": 80.0, "raw_nbm": 82.0,
                              "stage": "overnight", "season": "JJA", "regime": "other"})
        history = conditional_history(frame, "nbm")
        self.assertTrue(np.isnan(history[5]).all())
        np.testing.assert_allclose(history[6:], [[2., 2., 5.], [2., 2., 6.]])

    def test_default_validation_and_test_calendar_matches_ifs(self):
        _, settings = configuration(DEFAULT_CONFIG)
        reference = tomllib.loads(DEFAULT_CONFIG.with_name("ifs_forecast.toml").read_text())["experiment"]
        for key in ("validation_start", "test_start", "end"):
            self.assertEqual(settings[key], reference[key])

    def test_every_model_uses_the_shared_validation_and_test_issues(self):
        day = pd.date_range("2025-11-28", periods=8).strftime("%Y-%m-%d")
        frame = pd.DataFrame({
            "day": day, "split": ["train", "validation", "validation", *["test"] * 5],
            "actual": [80.] * 7 + [np.nan], "ifs_available": True, "hrrr_available": True,
            "nbm_available": [True, True, False, True, False, True, True, True],
        })
        frozen_ids = np.array([2, 3, 4, 6, 7])
        test = matched_test_mask(frame, frozen_ids)
        settings = dict(minimum_training_days=1, minimum_validation_days=1, minimum_test_days=2)
        (train, validation, test), ready, coverage = matched_coverage(frame, settings, test)
        self.assertTrue(ready)
        np.testing.assert_array_equal(np.flatnonzero(train), [0])
        np.testing.assert_array_equal(np.flatnonzero(validation), [1])
        np.testing.assert_array_equal(np.flatnonzero(test), [3, 6])
        self.assertTrue(coverage.loc[coverage.split.eq("test"), "issues"].eq(2).all())

    def test_partial_complete_day_controls_do_not_change_matched_support(self):
        frame = pd.DataFrame({
            "raw_ifs": [70., 72.], "raw_hrrr": [71., 74.], "raw_nbm": [70., 73.],
            "complete_ifs": [np.nan, np.nan], "complete_hrrr": [72., 75.], "complete_nbm": [71., np.nan],
        })
        matched = np.array([0, 1])
        forecasts = dict(raw_forecasts(frame, matched, {"outcome_min": 40, "outcome_max": 100}))
        self.assertEqual(set(forecasts), {"raw_ifs", "raw_hrrr", "raw_nbm", "raw_consensus", "complete_hrrr"})
        for _, ids, _, _ in forecasts.values():
            np.testing.assert_array_equal(ids, matched)


if __name__ == "__main__":
    unittest.main()
