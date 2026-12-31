"""Check differentiable settlement scoring and chronological model selection."""

import unittest

import numpy as np
import pandas as pd
import torch

from chronokalshi.ordinal_valuation.joint_backbone import WeatherDistribution, cdf_losses
from chronokalshi.ordinal_valuation.joint_study import choose_objectives, split_dates


class JointBackboneTests(unittest.TestCase):
    def test_bucket_loss_changes_at_the_cut_and_crps_changes_inside_a_bucket(self):
        pmf = torch.eye(4)[:3]
        cdf = pmf.cumsum(dim=1).requires_grad_()
        threshold = torch.tensor([[0., 1., 1.]] * 3)
        cuts = torch.tensor([[1, 3]] * 3)
        actual_bucket = torch.tensor([[1., 0.]] * 3)
        crps, brier = cdf_losses(cdf, threshold, cuts, actual_bucket)
        torch.testing.assert_close(crps, torch.tensor([1., 0., 1.]))
        torch.testing.assert_close(brier, torch.tensor([0., 0., 2.]))
        (.6 * crps + .4 * brier).mean().backward()
        self.assertTrue(torch.isfinite(cdf.grad).all())

    def test_backbone_produces_a_simplex_and_both_losses_update_weather_weights(self):
        torch.manual_seed(3)
        grid = np.arange(65, 79)
        model = WeatherDistribution(4, grid).eval()
        x = torch.randn(3, 4)
        physical = torch.tensor([[69., 73., 69., 70.], [68., 74., np.nan, np.nan], [71., 73., 71., 71.]])
        cdf = model(x, physical)
        probability = torch.diff(cdf, dim=1, prepend=torch.zeros_like(cdf[:, :1]))
        self.assertGreaterEqual(float(probability.detach().min()), -1e-7)
        torch.testing.assert_close(probability.sum(dim=1), torch.ones(3))
        y = torch.as_tensor(np.array([71, 70, 74])[:, None] <= grid[None, :-1], dtype=torch.float32)
        cuts = torch.tensor([[5, 9, 13], [6, 11, 13], [4, 8, 13]])
        truth = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
        for loss in cdf_losses(cdf, y, cuts, truth):
            gradient, = torch.autograd.grad(loss.mean(), model.net[0].weight, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_late_publication_purges_the_whole_date(self):
        days = pd.date_range("2025-01-01", periods=306, tz="UTC").repeat(2)
        rows = pd.DataFrame({"day": days.strftime("%Y-%m-%d"),
                             "issue_at": days + pd.to_timedelta(np.tile([5, 14], 306), unit="h"),
                             "label_at": days + pd.Timedelta(hours=30)})
        late_day = rows.day.iloc[2 * 253]
        rows.loc[2 * 253, "label_at"] += pd.Timedelta(days=6)
        listed = np.ones(len(rows), dtype=bool)
        test_start = rows.day.iloc[2 * 300]
        indices = split_dates(rows, listed, test_start, 45)
        train, validation, refit, test = (rows.iloc[indices[key]] for key in ("fit", "validation", "refit", "test"))
        self.assertTrue(train.day.ne(late_day).all())
        self.assertLess(train.label_at.max(), validation.issue_at.min())
        self.assertLess(refit.label_at.max(), test.issue_at.min())
        self.assertTrue(all(sample.groupby("day").size().eq(2).all() for sample in (train, validation, refit, test)))

    def test_only_validation_joint_models_can_win_the_crps_screen(self):
        validation = pd.DataFrame({"model": ["direct_crps", "joint_20", "joint_40", "direct_bucket_brier"],
                                   "crps": [1., 1.006, 1.04, .95], "bucket_brier": [.5, .49, .45, .4]})
        choice = choose_objectives(validation).set_index("tolerance").selected
        self.assertEqual(choice.loc[0.], "direct_crps")
        self.assertEqual(choice.loc[.01], "joint_20")


if __name__ == "__main__":
    unittest.main()
