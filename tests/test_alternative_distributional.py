import unittest

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from sklearn.tree import DecisionTreeRegressor

from chronokalshi.alternative_distributional.densities import SmallDensity, parametric_cdf, rational_quadratic
from chronokalshi.alternative_distributional.empirical import (ErrorPool, LeafPool, QuantileForest, effective_size,
                                                               hour_pool, preprocessor)
from chronokalshi.alternative_distributional.evaluation import bootstrap, holm, pareto
from chronokalshi.alternative_distributional.inputs import Contracts
from chronokalshi.alternative_distributional.market import Correction, offset_probabilities
from chronokalshi.alternative_distributional.settlement import Settlement, bucket_membership, hurdle
from chronokalshi.alternative_distributional.trajectories import PathLibrary, path_scores
from chronokalshi.temperature import HIGH_COLUMNS, asos_fahrenheit


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.settlement = Settlement(np.arange(30, 46))

    def test_fahrenheit_grid_half_open_and_tails(self):
        mass = self.settlement.from_draws([[-100, 35.49, 35.5, 200]], [1, 2, 3, 4])
        np.testing.assert_allclose(mass[0, [0, 5, 6, -1]], [.1, .2, .3, .4])
        cdf = self.settlement.from_cdf(ndtr((self.settlement.edges - 35) / 2))
        self.assertAlmostEqual(cdf.sum(), 1)
        self.assertGreater(cdf[0], 0)
        self.assertGreater(cdf[-1], 0)

    def test_asos_ambiguity_and_explicit_floor(self):
        _, low, high = asos_fahrenheit([2.0], 1.)
        self.assertEqual((low[0], high[0]), (35, 36))
        rows = pd.DataFrame({HIGH_COLUMNS[1]: low, HIGH_COLUMNS[2]: high})
        mass = self.settlement.from_draws([[33]])
        out = self.settlement.evidence(mass, rows, weight=.8)
        np.testing.assert_allclose(out[0, [3, 5, 6]], [.2, .4, .4])
        masked = self.settlement.evidence(mass, rows, weight=0., confirmed_floor=[36])
        self.assertEqual(masked[0, :6].sum(), 0)
        self.assertEqual(masked[0, 6], 1.)

    def test_actual_contract_partition_and_market_roundtrip(self):
        lower, upper = [-np.inf, 34, 38], [33, 37, np.inf]
        member = bucket_membership(self.settlement.grid, lower, upper)
        quotes = np.array([[0., .2, .8]])
        contracts = Contracts([(member, lower, upper)], np.array([0]), np.array([1]), quotes, None, None)
        pmf = contracts.lift(quotes, np.array([0]))
        np.testing.assert_allclose(contracts.aggregate(pmf, np.array([0])), quotes)
        with self.assertRaises(ValueError):
            bucket_membership(self.settlement.grid, lower, [34, 37, np.inf])

    def test_reconstruction_families_with_ties_and_overflow(self):
        for method in ("linear", "cubic", "cdf", "gaussian", "empirical_tails", "discrete"):
            with self.subTest(method=method):
                mass = self.settlement.quantile_reconstruction(
                    [[31., 35., 35., 42.], [33., 33., 33., 33.]],
                    [.05, .25, .75, .95], method, (np.array([-2., -1.]), np.array([1., 3.])))
                np.testing.assert_allclose(mass.sum(axis=1), 1.)
                self.assertTrue(np.all(mass >= 0))

    def test_hurdle_keeps_branch_mass_and_market_masks_impossibilities(self):
        low, high = [self.settlement.from_draws([[value]]) for value in (35, 37)]
        mass = hurdle(low, high, [.3])
        np.testing.assert_allclose(mass[0, [5, 7]], [.7, .3])
        p = offset_probabilities(np.array([[0., 1., 0.]]), np.array([[100., 0., 1.]]),
                                 np.array([[False, True, True]]))
        self.assertEqual(p[0, 0], 0)
        self.assertGreater(p[0, 2], 0)
        self.assertAlmostEqual(p.sum(), 1.)
        with self.assertRaises(ValueError):
            hurdle(low, low, [1.3])
        with self.assertRaises(ValueError):
            self.settlement.from_draws([[35., 35.]], [-1., 2.])


class FamiliesTests(unittest.TestCase):
    def test_unavailable_fit_fields_cannot_enter_after_training(self):
        fit = preprocessor().fit(pd.DataFrame({"present": [0., 1., 2.], "new_product": [np.nan] * 3}))
        np.testing.assert_allclose(fit.transform(pd.DataFrame({"present": [1000.], "new_product": [580.]})), [[8., 0.]])

    def test_parametric_and_positive_upside_cells(self):
        grid = Settlement(np.arange(-10, 75))
        for name in ("gaussian", "student", "gamma", "lognormal", "negative_binomial",
                     "truncated_student", "skewnormal", "skewstudent"):
            with self.subTest(distribution=name):
                p = np.array([[[.8, .4, .5]]])
                mass = grid.from_cdf(parametric_cdf(name, p, grid.edges))
                self.assertAlmostEqual(mass.sum(), 1.)
                if name in ("gamma", "lognormal", "negative_binomial", "truncated_student"):
                    self.assertEqual(mass[:, grid.grid < 1].sum(), 0.)

    def test_mixture_and_flow_monotonicity(self):
        s = Settlement(np.arange(-30, 31))
        grid = torch.tensor(np.broadcast_to(s.edges, (2, len(s.edges))).copy(), dtype=torch.float32)
        x = torch.zeros((2, 4))
        for kind in ("gaussian_mixture", "student_mixture", "flow"):
            for positive in (False, True):
                model = SmallDensity(4, kind, positive=positive)
                with torch.no_grad():
                    result, _ = model(x, grid)
                cdf = result.numpy().astype(float)
                self.assertGreaterEqual(np.diff(cdf).min(), -1e-7)
                self.assertAlmostEqual(cdf[0, -1], 1., places=3)
                if positive:
                    self.assertEqual(cdf[:, s.edges <= .5].sum(), 0.)
        identity = rational_quadratic(torch.tensor([[-6., -4., 2., 8.]]), torch.ones(1, 5) * 2,
                                      torch.ones(1, 5) * 2, torch.ones(1, 6))
        torch.testing.assert_close(identity, torch.tensor([[-6., -4., 2., 8.]]))

    def test_empirical_analog_and_qrf(self):
        dates = pd.date_range("2024-01-01", periods=140)
        rows = pd.DataFrame({"hour": np.arange(140) % 3, "day": dates})
        x = pd.DataFrame({"temperature": np.arange(140) / 10, "wind": [np.nan] * 140})
        target = np.arange(140) % 5 + 2
        model = ErrorPool.fit(x, target, rows)
        s = Settlement(np.arange(-1, 10))
        query = rows.iloc[:4].assign(day=pd.date_range("2025-01-01", periods=4))
        for kind in ("hour", "seasonal", "rolling", "knn"):
            mass, size = model.amount(x.iloc[:4], query, np.zeros(4), s, method=kind, bandwidth=.25)
            np.testing.assert_allclose(mass.sum(axis=1), 1.)
            self.assertTrue((size > 1).all())
        with self.assertRaises(ValueError):
            hour_pool(np.array([1]), dates[-1:].to_numpy(), [1], dates[:1].to_numpy(), "hour")
        self.assertEqual(effective_size(np.ones(4)), 4.)
        qrf = QuantileForest.fit(x, target, s.grid)
        mass = qrf.predict(x.iloc[:4])
        np.testing.assert_allclose(mass.sum(axis=1), 1.)
        self.assertTrue((mass[:, s.grid < 2] == 0).all())

    def test_simulation_keeps_vector_dependence_and_verifies_margins(self):
        tail = np.column_stack([np.arange(40).astype(float)] * 3)
        lib = PathLibrary(tail, np.zeros((40, 1)), np.full(40, 3), np.repeat("warm", 40), np.zeros(40),
                          np.zeros(40), None, None)
        draws = lib.residual_draws(np.array([0.]), 3, "warm", 0., "resample", np.random.default_rng(19), 100)
        np.testing.assert_allclose(draws[:, 0], draws[:, 2])
        for kind in ("copula_hour", "copula_shrink", "copula_regime", "state_space"):
            result = lib.residual_draws(np.array([0.]), 3, "warm", 0., kind, np.random.default_rng(19), 100)
            self.assertEqual(result.shape, (100, 3))
            self.assertTrue(np.isfinite(result).all())
        truth = np.arange(3)
        scores = path_scores(np.tile(truth, (100, 1)), truth, truth, 2, 0)
        np.testing.assert_allclose(list(scores.values())[:4], 0.)

    def test_shared_leaves_weight_analog_outcomes(self):
        x = pd.DataFrame({"temperature": np.linspace(-2, 2, 40)})
        error = np.where(x.temperature > 0, 3, -2)
        model = DecisionTreeRegressor(max_depth=1).fit(x, error)
        pool = LeafPool.fit(model, x, error)
        s = Settlement(np.arange(-8, 9))
        samples = x.iloc[[0, -1]]
        mass, size = pool.predict(samples, np.zeros(2), s, neighbors=10)
        np.testing.assert_array_equal(s.grid[mass.argmax(axis=1)], [-2, 3])
        np.testing.assert_allclose(size, [10, 10])

    def test_market_linear_correction_learns_offset(self):
        x = np.tile(np.array([[[-1.], [1.], [0.]]]), (80, 1, 1))
        q = np.tile([.5, .5, 0.], (80, 1))
        valid = np.tile([True, True, False], (80, 1))
        model = Correction.fit(x, q, valid, np.ones(len(x), int), "linear")
        updated = model.predict(x, q, valid)
        self.assertTrue((updated[:, 1] > q[:, 1]).all())
        self.assertTrue((updated[:, 2] == 0.).all())

    def test_pareto_bootstrap_and_multiplicity(self):
        frame = pd.DataFrame({"crps": [1., 2., 1.], "bucket_brier": [.5, .6, .7]})
        np.testing.assert_array_equal(pareto(frame), [True, False, False])
        days = pd.date_range("2025-01-01", periods=40)
        base = pd.DataFrame({"day": days.date, "issue_at": days, "crps": .9})
        delta = bootstrap(base.assign(crps=.8), base, metric="crps")
        self.assertAlmostEqual(delta["upper"], -.1)
        np.testing.assert_allclose(holm([.01, .04, .03]), [.03, .06, .06])


if __name__ == "__main__":
    unittest.main()
