import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from chronokalshi.explore import indicative_distribution, observed_panel
from chronokalshi.features import analysis_targets, causal_report_samples, causal_samples, station_reports, weather_day
from chronokalshi.asos_native import native_page
from chronokalshi.hrrr_native import backfill
from chronokalshi.markets import market_event_times
from chronokalshi.nwp import indexed_ranges, open_meteo_frame
from chronokalshi.store import Lake, months, utc
from chronokalshi.verification import issue_schedule, native_temperature_state


class DataContracts(unittest.TestCase):
    def test_verification_clock_and_climate_day_across_fall_dst(self):
        result = issue_schedule("2024-11-02", "2024-11-04")
        saturday, sunday = [group for _, group in result.groupby("day")]
        self.assertEqual(sunday.issue_at.iloc[0], utc("2024-11-03T01:00Z"))
        self.assertEqual(sunday.issue_at.iloc[1], utc("2024-11-03T13:00Z"))
        self.assertEqual(saturday.issue_at.iloc[-1], utc("2024-11-03T04:55Z"))
        self.assertEqual(saturday.local_day_offset.iloc[-1], 1)
        self.assertEqual(sunday.issue_at.iloc[-1], utc("2024-11-04T04:55Z"))
        self.assertEqual(sunday.local_day_offset.iloc[-1], 0)
        self.assertTrue(sunday.issue_at.iloc[1:].diff().dropna().eq(pd.Timedelta(minutes=5)).all())
        self.assertEqual(sunday.loc[sunday.score_hourly, "checkpoint_et"].iloc[:3].tolist(), ["21:00", "08:00", "09:00"])
        self.assertFalse(result.duplicated(["day", "issue_at"]).any())
        self.assertTrue(result.issue_at.duplicated().any())

    def test_verification_rejects_future_and_stale_temperature_reports(self):
        grid = utc(["2024-07-01T12:00Z", "2024-07-01T12:05Z", "2024-07-01T12:10Z"])
        reports = pd.DataFrame({"station": "KNYC", "source": "iem_minute", "record_id": "sample",
            "observed_at": utc(["2024-07-01T11:54Z", "2024-07-01T11:59Z", "2024-07-01T12:03Z", "2024-07-01T12:12Z"]),
            "received_at": utc(["2024-07-01T11:54Z", "2024-07-01T12:02Z", "2024-07-01T12:04Z", None]),
            "temp_f": [69, 70, 71, 72]})
        state = native_temperature_state(station_reports(reports, "KNYC"), grid)
        self.assertTrue(state.isna().iloc[0])
        self.assertEqual(state.iloc[1], 71)
        self.assertTrue(state.isna().iloc[2])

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

    def test_late_priority_report_cannot_hide_an_available_same_time_report(self):
        grid = pd.date_range("2024-07-01", periods=4, freq="min", tz="UTC")
        data = pd.DataFrame({"station": "KNYC", "source": ["iem_metar", "iem_minute"], "record_id": ["metar", "native"],
                             "observed_at": [grid[0], grid[0]], "received_at": [grid[0], grid[2]], "temp_f": [70, 71]})
        result = causal_report_samples(station_reports(data, "KNYC"), "temp_f", grid)
        self.assertEqual(result.temp_f.dropna().tolist(), [70, 71])
        self.assertEqual(result.source.dropna().tolist(), ["iem_metar", "iem_minute"])

    def test_direct_noaa_uses_local_standard_time_even_in_july(self):
        directory = Path.cwd() / "data" / f"test-{uuid4().hex}"
        directory.mkdir()
        path = directory / "sample.dat"
        self.addCleanup(directory.rmdir)
        self.addCleanup(path.unlink)
        path.write_text("94728KNYC NYC2024070100000500   NP          0.00                      29.768  29.768  29.773   70   54          \n", encoding="ascii")
        result = native_page(path, "KNYC", 2)
        self.assertEqual(result["valid(UTC)"].iloc[0], utc("2024-07-01T05:00Z"))
        self.assertEqual(result.tmpf.iloc[0], "70")
        self.assertEqual(result.dwpf.iloc[0], "54")

    def test_nwp_partial_updates_preserve_unit_metadata(self):
        directory = Path.cwd() / "data" / f"test-{uuid4().hex}"
        lake = Lake(directory)
        self.addCleanup(directory.rmdir)
        self.addCleanup((directory / "rows.parquet.lock").unlink, missing_ok=True)
        self.addCleanup((directory / "rows.parquet").unlink, missing_ok=True)
        lake.write("rows.parquet", pd.DataFrame({"key": [1], "temperature": [288], "units": ['{"temperature":"K"}']}), ["key"],
                   coalesce=True, merge_json=["units"])
        lake.write("rows.parquet", pd.DataFrame({"key": [1], "pressure": [1000], "units": ['{"pressure":"hPa"}']}), ["key"],
                   coalesce=True, merge_json=["units"])
        result = pd.read_parquet(directory / "rows.parquet").iloc[0]
        self.assertEqual(result.units, '{"pressure": "hPa", "temperature": "K"}')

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

    def test_native_hrrr_selects_hourly_precipitation_and_run_snowfall(self):
        lines = [
            "1:0:d=2026121600:APCP:surface:0-1 day acc fcst:",
            "2:900:d=2026121600:APCP:surface:23-24 hour acc fcst:",
            "3:1200:d=2026121600:ASNOW:surface:0-1 day acc fcst:",
        ]
        selected = indexed_ranges(lines, {"precipitation", "snowfall_run_accumulation"}, hrrr_lead=24)
        self.assertEqual(selected["precipitation"], (900, 1199, "23-24 hour acc fcst"))
        self.assertEqual(selected["snowfall_run_accumulation"], (1200, None, "0-1 day acc fcst"))

    def test_native_hrrr_fills_exact_gaps_and_resumes_from_parquet(self):
        import shutil

        root = Path("tests") / f"hrrr-{uuid4().hex}"
        lake = Lake(root)
        self.addCleanup(shutil.rmtree, root)
        points = pd.DataFrame({"station": ["KNYC", "KLGA"], "latitude": [40.78, 40.78],
                               "longitude": [-73.97, -73.88]})
        lake.write("metadata/stations.parquet", points, ["station"])

        def rows(init, lead, fields, source):
            return pd.DataFrame({field: [275., 276.] for field in fields}).assign(
                station=points.station, init_at=init, valid_at=init + pd.Timedelta(hours=lead),
                lead_minutes=lead * 60, run_key=init.isoformat(), member="deterministic",
                product="native_forecast", source=source,
            )

        def zarr(init, *_args, **_kwargs):
            if init.hour == 0:
                return rows(init, 1, ["temperature_2m"], "noaa_hrrr_zarr")
            return pd.DataFrame()

        calls = {}

        def grib(_lake, _points, init, lead, fields, _cache):
            calls[init.hour, lead] = fields
            return rows(init, lead, fields, "noaa_hrrr_grib")

        options = dict(start="2026-12-16", end="2026-12-17", cycles=[0, 23], leads=[1, 48],
                       field_names=["temperature_2m", "dew_point_2m"], workers=1)
        with patch("chronokalshi.hrrr_native.hrrr_zarr.forecast_points", side_effect=zarr) as zarr_read, patch(
                "chronokalshi.hrrr_native.noaa_points", side_effect=grib):
            self.assertEqual(backfill(lake, list(points.station), **options), 0)
            self.assertEqual(calls, {
                (0, 1): {"dew_point_2m"},
                (0, 48): {"temperature_2m", "dew_point_2m"},
                (23, 1): {"temperature_2m", "dew_point_2m"},
            })
            calls.clear()
            zarr_read.reset_mock()
            self.assertEqual(backfill(lake, list(points.station), **options), 0)
            zarr_read.assert_not_called()
            self.assertEqual(calls, {})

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
