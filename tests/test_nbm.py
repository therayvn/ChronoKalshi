import unittest
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np
import pandas as pd

from chronokalshi.forecast.data import schedule
from chronokalshi.nbm.archive import Budget, Object, load, paths
from chronokalshi.nbm.bulletins import parse
from chronokalshi.nbm.cog import RangeCache, RangeFile, forecast_window
from chronokalshi.nbm.cross_models import compare
from chronokalshi.nbm.datasets import audit_tables, partition, read_prepared
from chronokalshi.nbm.distributions import (apply_observed_high, integer_crps, integer_mass, market_buckets,
                                           window_relation)
from chronokalshi.nbm.features import eligible_runs, graph_tensor, observations_asof, selected_features
from chronokalshi.nbm.grib import batches, index_messages
from chronokalshi.nbm.schema import AWS, as_utc, provenance

POINTS = pd.DataFrame({"station": ["KNYC"], "latitude": [40.78], "longitude": [-73.97]})
INIT = as_utc("2024-12-15 00:00")
OLD_CARD = [
    " KNYC   NBM V3.2 NBH GUIDANCE    5/18/2020  2300 UTC ",
    " UTC  00 01 02",
    " TMP  57  5 61",
    " P01 100  8   ",
    " CIG 170140150",
]
PROB_CARD = [
    " KNYC    NBM V4.2 NBP GUIDANCE   12/15/2024  0000 UTC",
    " UTC    00  12| 00  12",
    " FHR    24  36| 48  60",
    " ",
    " TXNMN  41  38| 52  49",
    " TXNSD   3   2|  1   1",
    " TXNP1  36  36| 49  46",
    " TXNP9  44  40| 55  51",
    " KTEB    NBM V4.2 NBP GUIDANCE   12/15/2024  0000 UTC",
]


class NBMTest(unittest.TestCase):
    def test_hourly_rollover_and_fixed_width(self):
        init = as_utc("2020-05-18 23:00")
        rows = parse(OLD_CARD, POINTS, init, "NBH", AWS + "/text", "2020-05-19T00:06:00Z")
        self.assertEqual(rows.loc[rows.native_field.eq("TMP"), "lead_minutes"].tolist(), [60, 120, 180])
        self.assertEqual(rows.loc[rows.native_field.eq("CIG"), "value"].tolist(), [170, 140, 150])
        self.assertEqual(rows.loc[rows.native_field.eq("P01"), "value"].tolist(), [100, 8])
        self.assertTrue(rows.available_at.eq(as_utc("2020-05-19T00:06:00Z")).all())
        self.assertEqual(set(rows.model_version), {"3.2"})

    def test_native_extrema_after_blank_in_card(self):
        rows = parse(PROB_CARD, POINTS, INIT, "NBP", AWS + "/bulletin", "2024-12-15T01:00Z")
        maximum = rows.loc[rows.variable.eq("maximum_temperature_2m") & rows["quantile"].eq(.1)].iloc[0]
        self.assertEqual(maximum.valid_at, as_utc("2024-12-16T00:00Z"))
        self.assertEqual(maximum.window_start, as_utc("2024-12-15T12:00Z"))
        self.assertEqual(maximum.window_end, as_utc("2024-12-16T06:00Z"))
        self.assertEqual(maximum.value, 36)
        self.assertIn("stddev", set(rows.statistic))
        with self.assertRaisesRegex(ValueError, "does not match"):
            parse(PROB_CARD, POINTS, INIT + pd.Timedelta(hours=1), "NBP", AWS + "/bulletin")

    def test_legacy_nbs_extrema_and_solar_encoding(self):
        rows = parse([
            " KNYC    NBM V3.2 NBS GUIDANCE    5/18/2020  0000 UTC",
            " FHR  06 09 12 15 18 21 24",
            " X/N        53          69",
            " SOL   0  0280670820490110",
        ], POINTS, as_utc("2020-05-18"), "NBS", AWS + "/bulletin")
        self.assertEqual(rows.loc[rows.variable.eq("maximum_temperature_2m"), "value"].iat[0], 69)
        self.assertEqual(rows.loc[rows.variable.eq("shortwave_radiation"), "value"].max(), 820)

    def test_release_clock_and_late_arrival(self):
        init = as_utc("2024-12-15T00:00Z")
        old, late = [provenance(init, "qmd", AWS + "/file", stamp)
                     for stamp in ("2024-12-15T07:15:00Z", "2024-12-16T01:00Z")]
        newer = provenance(init + pd.Timedelta(hours=6), "qmd", AWS + "/newer", "2024-12-15T10:00Z")
        frame = pd.DataFrame([old, late, newer])
        self.assertEqual(eligible_runs(frame, as_utc("2024-12-15T07:00Z"), 48), [])
        runs = eligible_runs(frame, as_utc("2024-12-15T11:00Z"), 48)
        self.assertEqual([len(block) for block in runs], [1, 1])
        self.assertEqual(runs[0].init_at.iat[0], newer["init_at"])
        fallback = provenance(init, "qmd", AWS + "/file")
        self.assertGreaterEqual(fallback["available_at"] - init, pd.Timedelta(hours=12))

    def test_grib_preserves_full_percentile_and_window_identity(self):
        index = ("1:0:d=2024121500:APCP:surface:24-30 hour acc fcst:10% level\n"
                 "2:10:d=2024121500:TMP:2 m above ground:12-30 hour max fcst:1% level\n"
                 "3:30:d=2024121500:TMP:2 m above ground:12-30 hour max fcst:99% level\n"
                 "4:50:d=2024121500:TMP:2 m above ground:12-30 hour StdDev fcst:\n"
                 "5:60:d=2024121500:TMP:2 m above ground:12-30 hour max fcst:prob >299")
        picked = list(index_messages(index, 80, INIT, 30, "qmd", "extremes"))
        self.assertEqual([item.statistic for item in picked], ["quantile", "quantile", "stddev", "probability"])
        self.assertEqual([item.quantile for item in picked[:2]], [.01, .99])
        self.assertEqual((picked[-1].threshold, picked[-1].comparison, picked[-1].last), (299, ">", 79))
        self.assertTrue(all(item.window_start == INIT + pd.Timedelta(hours=12) for item in picked))
        self.assertEqual(len(list(batches(picked))), 1)
        self.assertEqual(len(list(batches(picked, limit=30))), 3)

    def test_market_rounding_floor_and_dst(self):
        support = np.arange(54, 66)
        mass = integer_mass([.1, .5, .9], [56.5, 59.5, 62.5], support)
        self.assertAlmostEqual(mass.sum(), 1)
        self.assertEqual(mass[support < 57].sum(), 0)
        constrained = apply_observed_high(mass, 61.5, support)
        np.testing.assert_allclose(market_buckets(
            constrained, [-np.inf, 61, 62, 63], [60, 61, 62, np.inf], support).sum(), 1)
        self.assertEqual(constrained[support < 62].sum(), 0)
        self.assertAlmostEqual(integer_crps(np.array([0, 1, 0]), 5, np.array([0, 1, 2])), 4)
        with self.assertRaises(ValueError):
            integer_mass([.1, .9], [60, 50], support)
        spring = schedule("2026-03-08", "2026-03-09", 60)
        self.assertEqual(spring.start_at.iat[0].hour, 5)
        self.assertEqual(spring.end_at.iat[0] - spring.start_at.iat[0], pd.Timedelta(days=1))
        self.assertEqual(window_relation(as_utc("2026-03-08T12:00Z"), as_utc("2026-03-09T06:00Z"),
                                         spring.start_at.iat[0], spring.end_at.iat[0]), "partial_overlap")

    def test_future_observations_and_issue_audit(self):
        times = [as_utc("2024-12-15T06:30Z"), as_utc("2024-12-15T07:30Z")]
        obs = pd.DataFrame({"observed_at": times, "available_at": times[::-1], "temp_f": [40, 51]})
        cohort = schedule("2024-12-15", "2024-12-16", 60)
        first, last, issue = cohort.start_at.iat[0], cohort.end_at.iat[0], as_utc("2024-12-15T07:00Z")
        self.assertTrue(observations_asof(obs, first, last, issue).empty)
        rows = parse(PROB_CARD, POINTS, INIT, "NBP", AWS + "/bulletin", "2024-12-15T01:00Z")
        tables = selected_features(cohort, rows, obs)
        self.assertFalse(tables["distributions"].empty)
        self.assertGreaterEqual(tables["distributions"].issue_at.min(), as_utc("2024-12-15T01:00Z"))
        audit = {k: tables.get(k, pd.DataFrame()) for k in (
            "issue_features", "station_features", "trajectories", "distributions", "raw_distributions",
            "cross_model_features", "cross_model_trajectories", "market_buckets")}
        audit_tables(audit)
        audit["raw_distributions"] = audit["raw_distributions"].assign(available_at=as_utc("2024-12-31"))
        with self.assertRaisesRegex(ValueError, "Future available_at"):
            audit_tables(audit)

    def test_chronological_split_requires_label_before_next_boundary(self):
        rows = schedule("2026-08-30", "2026-09-03", 60)
        rows["label_at"] = rows.end_at + pd.Timedelta(hours=1)
        split = partition(rows, dict(training_start="2020-05-18", validation_start="2026-09-01", test_start="2026-10-01"))
        self.assertEqual(set(split[rows.day.eq("2026-08-31")]), {"excluded"})
        self.assertEqual(set(split[rows.day.eq("2026-08-30")]), {"train"})
        self.assertEqual(set(split[rows.day.eq("2026-09-01")]), {"validation"})

    def test_overlapping_builds_use_newer_input_snapshot(self):
        root = Path(__file__).resolve().parent / f"nbm_test_{uuid4().hex}"
        try:
            for name, days, stamp in [
                    ("2026-09-02_2026-09-03.parquet", ["2026-09-02"], "2026-09-07T12:00Z"),
                    ("2026-09-01_2026-09-03.parquet", ["2026-09-01", "2026-09-02"], "2026-09-07T11:00Z")]:
                for table in ("schedule", "samples"):
                    path = root / "nbm/prepared" / table / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(dict(day=days, input_snapshot_at=as_utc(stamp))).to_parquet(path)
            result = read_prepared(root, "samples", "2026-09-01", "2026-09-03").sort_values("day")
            self.assertEqual(result.day.tolist(), ["2026-09-01", "2026-09-02"])
            self.assertEqual(result.input_snapshot_at.dt.hour.tolist(), [11, 12])
        finally:
            if root.exists() and root.resolve().parent == Path(__file__).resolve().parent:
                rmtree(root)

    def test_compressed_points_round_trip(self):
        forecast = parse(PROB_CARD, POINTS, INIT, "NBP", AWS + "/bulletin", "2024-12-15T01:00Z")
        root = Path(__file__).resolve().parent / f"nbm_test_{uuid4().hex}"
        try:
            path, _ = paths(root, INIT, "NBP", "aws")
            path.parent.mkdir(parents=True)
            forecast.to_parquet(path, compression="zstd", index=False)
            reloaded = load(root, INIT, INIT + pd.Timedelta(hours=1), products=["NBP"], stations=["KNYC"])
        finally:
            if root.exists() and root.resolve().parent == Path(__file__).resolve().parent:
                rmtree(root)
        pd.testing.assert_frame_equal(forecast, reloaded)

    def test_graph_tensor_keeps_missing_nodes_and_leads(self):
        cycle = as_utc("2020-05-18T23:00Z")
        issue = as_utc("2020-05-19T00:00Z")
        rows = parse(OLD_CARD, POINTS, cycle, "NBH", AWS + "/text", "2020-05-18T23:59Z")
        rows = rows.assign(issue_at=issue, day="2020-05-18")
        issues = rows[["day", "issue_at"]].drop_duplicates()
        values, mask = graph_tensor(rows, issues, ["KTEB", "KNYC"], leads=[0, 1, 4], variables=["temperature_2m"])
        self.assertEqual(values.shape, (1, 2, 3, 1))
        self.assertEqual(values[0, 1, 0, 0], 57)
        self.assertEqual(values[0, 1, 1, 0], 5)
        self.assertFalse(mask[0, 0].any())
        self.assertFalse(mask[0, 1, 2, 0])

    def test_cross_model_uses_latest_released_matching_forecast(self):
        cycle = as_utc("2020-05-18T23:00Z")
        issue = as_utc("2020-05-19T00:00Z")
        rows = parse(OLD_CARD, POINTS, cycle, "NBH", AWS + "/text", "2020-05-18T23:59Z")
        nbm = rows.assign(issue_at=issue, day="2020-05-18")
        models = pd.DataFrame(dict(
            station=["KNYC"] * 3, model=["hrrr"] * 3, init_at=[cycle, cycle, issue],
            valid_at=[issue, issue + pd.Timedelta(hours=1), issue],
            available_at=[issue, issue, issue + pd.Timedelta(minutes=30)], value=[55., 6., 100.],
            temperature_std_f=[np.nan] * 3, availability_basis=["reported"] * 3))
        models["valid_at"] = models.valid_at.astype("datetime64[us, UTC]")
        models["value"] = models.value.astype("Float64")
        _, detail = compare(nbm, models)
        self.assertEqual(detail.value_comparison.tolist(), [55, 6])
        self.assertEqual(detail.difference_f.tolist(), [2, -1])
        self.assertTrue(detail.comparison_init_at.eq(cycle).all())

    def test_cog_range_reads_reuse_cache_and_obey_budget(self):
        class Client:
            def range(self, obj, first, last):
                return b"x" * (last - first + 1)

        obj = Object(INIT, "cog_core", "example", 80000, None, None)
        budget = Budget(16384)
        cache = RangeCache(Client(), obj, budget)
        f = RangeFile(cache)
        f.seek(120)
        self.assertEqual(f.read(3), b"xxx")
        self.assertEqual(RangeFile(cache).read(3), b"xxx")
        self.assertEqual(budget.used, 16384)
        f.seek(18000)
        with self.assertRaises(OSError):
            f.read(1)
        self.assertTrue(cache.deferred)

    def test_cog_deterministic_and_qmd_windows_use_distinct_reporting_slots(self):
        stamp = as_utc("2020-05-08T12:00Z")
        self.assertEqual(forecast_window("mint", stamp, 18),
                         forecast_window("mint18p50", stamp + pd.Timedelta(hours=6), 18))
        self.assertEqual(forecast_window("mint", stamp, 18),
                         (as_utc("2020-05-08T00:00Z"), as_utc("2020-05-08T18:00Z")))


if __name__ == "__main__":
    unittest.main()
