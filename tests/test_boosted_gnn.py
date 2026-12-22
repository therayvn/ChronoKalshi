import unittest

import numpy as np
import pandas as pd
import torch

from chronokalshi.forecast.boosted_gnn import history_features, make_forecast
from chronokalshi.forecast.neural import TemporalModel


class BoostedGNNContracts(unittest.TestCase):
    def test_anchor_error_requires_published_label_and_earlier_target_date(self):
        anchors = pd.DataFrame({
            "day": ["2026-10-16", "2026-10-17", "2026-10-18"],
            "label_at": pd.to_datetime(["2026-10-17T06:00Z", "2026-10-18T06:00Z", "2026-10-19T06:00Z"]),
            "error": [2., 8., 100.],
        })
        frame = pd.DataFrame({
            "day": ["2026-10-18"] * 3,
            "issue_at": pd.to_datetime(["2026-10-18T05:00Z", "2026-10-18T06:00Z", "2026-10-19T07:00Z"]),
        })
        history = history_features(frame, anchors)
        np.testing.assert_equal(history.historical_gnn_count.to_numpy(), [1, 2, 2])
        np.testing.assert_allclose(history.historical_gnn_error, [2., 8., 8.])
        np.testing.assert_allclose(history.historical_gnn_bias, [2., 5., 5.])

    def test_correction_rearranges_quantiles_and_applies_observed_floor(self):
        settings = dict(target="max", measurement_slack_f=2., quantiles=[.05, .5, .95],
                        outcome_min=-50, outcome_max=130, samples=101)
        frame = pd.DataFrame({"observed_extreme": [76., np.nan]})
        base = np.array([[75., 77., 80.], [60., 62., 64.]])
        delta = np.array([[15., -12., -8.], [0., -4., -10.]])
        forecast = make_forecast(frame, base, delta, [.5, 0.], settings)
        np.testing.assert_allclose(forecast.quantiles, [[74., 76., 82.5], [60., 62., 64.]])
        np.testing.assert_allclose(forecast.pmf.sum(axis=1), 1.)
        self.assertTrue((forecast.pmf >= 0.).all())
        self.assertEqual(forecast.pmf[0, :125].sum(), 0.)

    def test_static_trace_preserves_prediction_and_exposes_weighted_pool(self):
        model = TemporalModel(fields=2, stations=3, static=np.zeros((3, 1)),
                              edges=np.zeros((3, 2)), levels=3, graph="static")
        history, aux = torch.randn(2, 4, 3, 2), torch.zeros(2, 5)
        future, state = torch.empty(2, 3, 0), torch.ones(2, 3, 4)
        with torch.inference_mode():
            quantiles, attention = model(history, aux, future, state)
            traced, details = model(history, aux, future, state, trace=True)
            decoded = model.head[-1](details["decoder"])
        torch.testing.assert_close(traced, quantiles)
        torch.testing.assert_close(details["attention"], attention)
        torch.testing.assert_close(details["node_embedding"][:, 0], details["center_embedding"])
        torch.testing.assert_close(details["messages"].sum(dim=1), details["spatial_embedding"])
        torch.testing.assert_close(decoded, quantiles)


if __name__ == "__main__":
    unittest.main()
