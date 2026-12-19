import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from chronokalshi.explore import indicative_distribution, observed_panel
from chronokalshi.features import analysis_targets, causal_samples, weather_day
from chronokalshi.markets import market_event_times
from chronokalshi.nwp import indexed_ranges, open_meteo_frame
from chronokalshi.store import Lake, months, utc


class DataContracts(unittest.TestCase):
    def test_partial_month_windows(self):
        actual = [(str(a.date()), str(b.date())) for a, b in months("2024-01-30", "2024-03-02")]
        self.assertEqual(actual, [
            ("2024-01-30", "2024-02-01"), ("2024-02-01", "2024-03-01"), ("2024-03-01", "2024-03-02"),
        ])

    def test_upsert_adds_variables_for_same_native_forecast(self):
        directory = Path.cwd() / "data" / f"test-{uuid4().hex}"
        lake = Lake(directory)
        self.addCleanup(directory.rmdir)
        self.addCleanup((directory / "rows.parquet.lock").unlink, missing_ok=True)
        self.addCleanup((directory / "rows.parquet").unlink, missing_ok=True)
        lake.write("rows.parquet", pd.DataFrame({"key": [1], "temp_f": [70]}), ["key"], coalesce=True)
        lake.write("rows.parquet", pd.DataFrame({"key": [1], "pressure": [1000]}), ["key"], coalesce=True)
        result = pd.read_parquet(lake.root / "rows.parquet")
        self.assertEqual(result.iloc[0].to_dict(), {"key": 1, "temp_f": 70, "pressure": 1000})

    def test_receipt_time_and_late_out_of_order_measurements(self):
        times = pd.date_range("2024-07-01", periods=8, freq="min", tz="UTC")
        exact = pd.DataFrame({
            "temp_f": [70, 71, 72],
            "temp_f_available_at": [times[0], times[5], times[3] + pd.Timedelta(seconds=30)],
        }, index=pd.DatetimeIndex(times[:3], name="timestamp"))
        sample, measured = causal_samples(exact, "temp_f", times)
        self.assertEqual(sample.dropna().tolist(), [70, 72])
        self.assertTrue(pd.isna(sample.iloc[3]))
        self.assertEqual(measured.iloc[4], times[2])
        self.assertTrue(pd.isna(sample.iloc[5]))

    def test_exact_horizon_uses_only_native_timestamps(self):
        times = utc(["2024-07-01T00:00Z", "2024-07-01T00:06Z", "2024-07-01T00:10Z"])
        series = pd.DataFrame({"temp_f": [65, 66, 67]}, index=times)
        result = analysis_targets(series, times[0], times[1], [5, 10])
        self.assertTrue(pd.isna(result.loc[0, "change_5m_f"]))
        self.assertEqual(result.loc[0, "change_10m_f"], 2)

    def test_exploration_accepts_temperature_only_reads(self):
        start, end = utc("2024-07-01"), utc("2024-07-01T03:00Z")
        reports = pd.DataFrame({
            "station": ["KNYC"], "source": ["iem_metar"], "record_id": ["report"],
            "observed_at": utc(["2024-07-01T00:51Z"]), "temp_f": [70.0],
        })
        result = observed_panel(reports, ["KNYC"], start, end, 60)
        self.assertEqual(result["KNYC"].dropna().tolist(), [70.0])
        self.assertTrue(pd.isna(result.iloc[0]["KNYC"]))

    def test_weather_day_and_index_dst(self):
        times = utc(["2024-07-01T04:59Z", "2024-07-01T05:00Z"])
        self.assertEqual(weather_day(times).tolist(), ["2024-06-30", "2024-07-01"])
        _, fall_back = market_event_times("KXTEMPNYCHS-26NOV0101", "KXTEMPNYCHS")
        self.assertEqual(fall_back, utc("2026-11-01T05:00Z"))
        _, explicit_est = market_event_times("KXTEMPNYCHS-26NOV0101EST", "KXTEMPNYCHS")
        self.assertEqual(explicit_est, utc("2026-11-01T06:00Z"))

    def test_stitched_forecast_has_no_claimed_init(self):
        point = pd.DataFrame({"station": ["KNYC"]})
        response = dict(latitude=40.78, longitude=-73.97, hourly_units={"time": "iso8601", "temperature_2m": "degC"},
                        hourly={"time": ["2024-07-01T04:00"], "temperature_2m": [20]})
        output = open_meteo_frame(response, point, "archive", "hrrr", "gfs_hrrr", "2024-08-01")
        self.assertTrue(output.init_at.isna().all())
        self.assertTrue(output.lead_minutes.isna().all())
        self.assertAlmostEqual(output.temp_f.iloc[0], 68)

    def test_grib_ranges_match_message_boundaries(self):
        lines = [
            "1:0:d=2024010100:TMP:2 m above ground:1 hour fcst:",
            "2:934:d=2024010100:RH:2 m above ground:1 hour fcst:",
            "3:2000:d=2024010100:OTHER:surface:1 hour fcst:",
        ]
        self.assertEqual(indexed_ranges(lines, {"temperature_2m"})["temperature_2m"][:2], (0, 933))

    def test_compatible_quotes_generate_normalized_distribution(self):
        markets = pd.DataFrame({"ticker": ["A", "B", "C"], "strike_type": "greater",
                                "floor_strike_numeric": [65, 70, 75]})
        quotes = pd.DataFrame({"ticker": ["A", "B", "C"], "yes_bid_close": [.8, .4, .1],
                               "yes_ask_close": [.9, .5, .2]})
        output = indicative_distribution(quotes, markets)
        np.testing.assert_allclose(output.probability, [.15, .40, .30, .15])
        quotes.loc[2, "yes_bid_close"] = .6
        self.assertTrue(indicative_distribution(quotes, markets).empty)


if __name__ == "__main__":
    unittest.main()
