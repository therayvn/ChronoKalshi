import io
import unittest
from contextlib import contextmanager
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np
import pandas as pd

from chronokalshi.nbm.archive import Budget, Object, as_of, load, paths
from chronokalshi.nbm.grib import Decoder, extract, initialize_eccodes
from chronokalshi.nbm.nbh_ranges import CardSearch
from chronokalshi.nbm.nwp import publish_month, read_temperatures
from chronokalshi.nbm.schema import AWS, as_utc, provenance, records
from chronokalshi.nbm.storage import Storage, StorageFull, compact_month, write_points
from chronokalshi.forecast.crazy8_benchmark import NBH_PIT, single_run_highs
from chronokalshi.forecast.full_gnn_nwp import Schema, SingleRuns


class NBMIngestionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests") / f"nbm_ingest_{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(rmtree, self.root)
        self.storage = Storage(self.root)
        self.init = as_utc("2024-12-15T00:00Z")

    def points(self, init, available, value):
        url = AWS + f"/{init:%Y%m%d%H}/file"
        return records([dict(provenance(init, "core", url, available), station="KNYC", grid_rank=0,
                             station_latitude=40.78, station_longitude=-73.97, lead_minutes=60,
                             valid_at=init + pd.Timedelta(hours=1), value=value, native_value=value,
                             native_field="TMP", statistic="deterministic", variable="temperature_2m", unit="degF")])

    def write(self, init, frame):
        path, _ = paths(self.root, init, "core", "aws")
        self.storage.commit({path: lambda stage: write_points(stage, frame)}, forecast=True)
        return path

    def test_compaction_and_overlay_preserve_availability_and_grid_metadata(self):
        newer = self.init + pd.Timedelta(hours=1)
        first = self.write(self.init, self.points(self.init, "2024-12-15T01:30Z", 42))
        self.write(newer, self.points(newer, "2024-12-15T03:00Z", 50))
        compact_month(self.storage, "core", self.init)
        self.assertFalse(first.exists())
        self.assertEqual(load(self.root, self.init, newer, products=["core"]).station_latitude.iat[0], 40.78)
        self.assertEqual(as_of(self.root, "2024-12-15T02:00Z", products=["core"]).value.tolist(), [42])
        self.assertEqual(as_of(self.root, "2024-12-15T03:00Z", products=["core"]).value.tolist(), [50])
        self.assertTrue(as_of(self.root, "2024-12-15T02:00Z", products=["core"], init=newer).empty)
        self.write(self.init, self.points(self.init, "2024-12-15T01:30Z", 43))
        self.assertEqual(load(self.root, self.init, newer, products=["core"], stations=["KNYC"]).value.tolist(), [43])
        self.assertTrue(load(self.root, self.init, newer, products=["core"], stations=["KLGA"]).empty)
        compact_month(self.storage, "core", self.init, minimum=1)
        self.assertEqual(as_of(self.root, "2024-12-15T02:00Z", products=["core"]).value.tolist(), [43])

    def test_storage_rejects_forecast_and_checkpoint_together(self):
        storage = Storage(self.root, limit=120, reserve=20)
        point = self.root / "normalized/nbm/points.bin"
        manifest = self.root / "nbm/manifest.bin"
        with self.assertRaises(StorageFull):
            storage.commit({point: lambda p: p.write_bytes(b"a" * 70),
                            manifest: lambda p: p.write_bytes(b"b" * 30)}, forecast=True)
        self.assertFalse(point.exists())
        self.assertFalse(manifest.exists())
        self.assertFalse(list(self.root.rglob("*.nbm-stage")))
        storage.commit({point: lambda p: p.write_bytes(b"a" * 70)}, forecast=True)
        storage.commit({manifest: lambda p: p.write_bytes(b"b" * 40)})
        with self.assertRaises(StorageFull):
            storage.commit({manifest: lambda p: p.write_bytes(b"b" * 50)})
        self.assertEqual(storage.usage(), 110)

    def test_unindexed_grib_stream_selects_native_temperature(self):
        codes = initialize_eccodes()
        handle = codes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            for key, value in {"shortName": "2t", "dataDate": 20241215, "dataTime": 0, "forecastTime": 1}.items():
                codes.codes_set(handle, key, value)
            codes.codes_set_values(handle, np.full(codes.codes_get(handle, "numberOfPoints"), 280.0))
            payload = codes.codes_get_message(handle)
        finally:
            codes.codes_release(handle)

        class Client:
            @contextmanager
            def stream(self, obj):
                yield io.BytesIO(payload)

        url = AWS + "/unindexed"
        obj = Object(self.init, "core", url, len(payload), None, None, 1, True)
        decoder = Decoder(pd.DataFrame({"station": ["test"], "latitude": [45.0], "longitude": [15.0]}))
        metrics = {}
        frame, size = extract(Client(), obj, provenance(self.init, "core", url), decoder, "temperature",
                              download=True, budget=Budget(len(payload)), telemetry=metrics)
        self.assertEqual(size, len(payload))
        self.assertEqual(metrics["transfer"], "full_stream")
        self.assertEqual(metrics["payload_bytes"], len(payload))
        self.assertEqual(frame.variable.tolist(), ["temperature_2m"])
        self.assertAlmostEqual(frame.value.iat[0], 44.33)

    def test_nbh_range_requires_the_following_card_header(self):
        cards = [f" {code} NBM V4.2 NBH GUIDANCE 12/15/2024 0000 UTC\n UTC  01\n TMP  50\n"
                 for code in ("KFRG", "KNYC", "KTEB")]
        payload = "".join(cards).encode("ascii")

        class Client:
            def range(self, obj, first, last):
                return payload[first:last + 1]

        obj = Object(self.init, "NBH", AWS + "/bulletin", len(payload), None, None)
        metrics = {"payload_bytes": 0}
        card = CardSearch().read(Client(), obj, {"KNYC"}, Budget(len(payload)), metrics)
        self.assertTrue(card[0].startswith(b" KNYC "))
        self.assertEqual(len(card), 3)
        self.assertEqual(metrics["payload_bytes"], len(payload))

    def test_nbh_publication_feeds_nwp_and_crazy8_without_a_lag_override(self):
        at = self.init + pd.Timedelta(minutes=55)
        native = self.points(self.init, at.isoformat(), 50).assign(product="NBH")
        target, _ = paths(self.root, self.init, "NBH", "aws")
        self.storage.commit({target: lambda stage: write_points(stage, native)})
        self.assertEqual(publish_month(self.storage, self.init), 1)
        raw = read_temperatures(self.root, self.init, self.init)
        self.assertEqual(raw.available_at.tolist(), [at])
        issues = pd.DataFrame({"issue_at": [at - pd.Timedelta(minutes=1), at],
                               "start_at": self.init, "end_at": self.init + pd.Timedelta(hours=2),
                               "observed_extreme": 45})
        provider = SingleRuns(self.root, Schema(("KNYC",), ("nbh",), ("temperature_2m",)))
        np.testing.assert_allclose(provider.get(issues, hours=1).values[:, 0, 0, 0, 0], [np.nan, 10], equal_nan=True)
        np.testing.assert_allclose(single_run_highs(self.root, issues)[NBH_PIT], [np.nan, 50], equal_nan=True)


if __name__ == "__main__":
    unittest.main()
