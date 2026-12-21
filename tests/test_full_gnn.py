import shutil
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from chronokalshi.forecast.full_gnn import FullGNN, FutureEncoder, _summary, settlement_mass
from chronokalshi.forecast.full_gnn_nwp import HistoricalForecast, Schema, SingleRuns, clock_features


class FullGNNContracts(unittest.TestCase):
    def setUp(self):
        self.lake = Path(__file__).resolve().parent / f"full_gnn_test_{uuid4().hex}"
        self.lake.mkdir()
        self.addCleanup(shutil.rmtree, self.lake)
        self.schema = Schema(("KNYC", "KLGA"), ("gfs", "ifs"), ("temperature_2m",))
        self.start = pd.Timestamp("2026-03-08T05:00Z")

    def frame(self, *timestamps):
        return pd.DataFrame(dict(issue_at=pd.to_datetime(list(timestamps), utc=True), start_at=self.start,
                                 end_at=self.start + pd.Timedelta(days=1)))

    def write(self, source, model, valid, init, values, available=None, stations=None):
        if init is None:
            init = pd.Series([pd.NaT] * len(valid), dtype="datetime64[ns, UTC]")
        groups = pd.DataFrame(dict(valid_at=pd.to_datetime(valid, utc=True), init_at=init,
                                   station=stations or ["KNYC"] * len(valid), temperature_2m=values,
                                   units_json='{"temperature_2m":"\u00b0C"}'))
        if available is not None:
            groups["available_at"] = pd.to_datetime(available, utc=True)
        output = self.lake / "normalized/nwp" / f"source={source}" / f"model={model}" / "month=2026-03"
        output.mkdir(parents=True)
        groups.to_parquet(output / "rows.parquet", index=False)

    def test_historical_rolls_past_settlement_and_preserves_axes(self):
        frame = self.frame("2026-03-09T03:00Z")
        valid = ["2026-03-09T04:00Z", "2026-03-09T04:00Z", "2026-03-09T05:00Z"]
        self.write("open_meteo_history", "gfs", valid, None, [18., 20., 22.], stations=["KLGA", "KNYC", "KNYC"])
        self.write("open_meteo_history", "ifs", valid[:1], None, [25.])
        clock = frame.issue_at.iat[0]
        provider = HistoricalForecast(self.lake, self.lake / "cache", self.schema, clock, clock)
        path = provider.get(frame)
        self.assertEqual(path.values.shape, (1, 2, 24, 2, 1))
        np.testing.assert_array_equal(path.values[0, 0, 0, :, 0], [20, 25])
        self.assertEqual(path.values[0, 1, 0, 0, 0], 18)
        self.assertFalse(path.mask[0, 1, 0, 1, 0])
        np.testing.assert_array_equal(path.settlement_day[0, :3], [True, False, False])
        self.assertEqual(path.values[0, 0, 1, 0, 0], 22)
        self.assertTrue(np.isnan(path.initialization_age).all())

    def test_dst_and_subhour_issuance(self):
        frame = self.frame("2026-03-08T05:30Z")
        _, hours, local, _ = clock_features(frame, 3)
        np.testing.assert_allclose(hours[0], [.5, 1.5, 2.5])
        np.testing.assert_array_equal(local[0], [1, 3, 4])

    def test_single_run_respects_release_and_does_not_fill_with_older_cycle(self):
        frame = self.frame("2026-03-08T11:00Z", "2026-03-08T12:00Z")
        self.write("open_meteo_single", "gfs", ["2026-03-08T12:00Z", "2026-03-08T13:00Z", "2026-03-08T13:00Z"],
                   pd.to_datetime(["2026-03-08T00:00Z", "2026-03-08T00:00Z", "2026-03-08T06:00Z"], utc=True),
                   [10, 11, 21], ["2026-03-08T04:00Z", "2026-03-08T04:00Z", "2026-03-08T12:00Z"])
        self.write("open_meteo_single", "ifs", ["2026-03-08T13:00Z"],
                   pd.to_datetime(["2026-03-08T06:00Z"], utc=True), [99.0])
        source = SingleRuns(self.lake, self.schema)
        paths = source.get(frame, 2)
        np.testing.assert_allclose(paths.values[:, 0, :, 0, 0], [[10, 11], [21, np.nan]], equal_nan=True)
        np.testing.assert_array_equal(paths.initialization_age[:, 0], [11, 6])
        self.assertTrue(np.isnan(paths.values[:, :, :, 1]).all())
        source = SingleRuns(self.lake, self.schema, publication_lags={"ifs": 5.5})
        self.assertEqual(source.get(frame, 2).values[1, 0, 0, 1, 0], 99.)

    def test_graph_dimensions_pooling_and_observation_free_variant(self):
        static, edges = np.zeros((2, 6)), np.zeros((2, 10))
        history, aux, path = torch.zeros(2, 24, 2, 22), torch.zeros(2, 5), torch.randn(2, 2, 24, 7)
        model = FullGNN(static, edges, 11, 7, "trajectory", True)
        q, trace = model(history, aux, path, trace=True)
        self.assertEqual(model.nodes.in_features, 54)
        self.assertEqual(model.head[0].in_features, 53)
        self.assertEqual(q.shape, (2, 11))
        self.assertIsInstance(model.future, FutureEncoder)
        self.assertEqual([layer.dilation[0] for layer in model.future.layers], [1, 2, 4, 8])
        torch.testing.assert_close(trace["temporal"].sum(-1), torch.ones((2, 2)))
        torch.testing.assert_close(trace["attention"].sum(-1), torch.ones(2))
        removed = model(history, aux, path, active=torch.tensor([[True, False], [True, False]]), trace=True)[1]
        torch.testing.assert_close(removed["attention"], torch.tensor([[1., 0.], [1., 0.]]))
        no_observed = FullGNN(static, edges, 11, 7, "trajectory", False)
        torch.testing.assert_close(no_observed(None, aux, path), no_observed(history + 10, aux, path))

    def test_summary_distinguishes_missing_from_zero_and_pmf_preserves_constraint(self):
        path = np.full((1, 2, 24, 2, 1), np.nan, dtype="float32")
        path[0, 0, :, 0, 0] = 0
        values = _summary(path, np.ones((1, 24), dtype=bool), self.schema)
        self.assertTrue(np.isnan(values[0, 1]).all())
        self.assertTrue(np.isfinite(values[0, 0]).any())
        q = np.array([[77, 65, 70.]])
        cfg = dict(quantiles=[.1, .5, .9], samples=101, target="max", outcome_min=-50,
                   outcome_max=130, measurement_slack_f=2)
        draws, mass = settlement_mass(q, [75.], cfg)
        self.assertGreaterEqual(draws.min(), 73.)
        self.assertTrue((np.diff(draws[0]) >= 0).all())
        np.testing.assert_allclose(mass.sum(1), 1)


if __name__ == "__main__":
    unittest.main()

