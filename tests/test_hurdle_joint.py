"""Verify the settlement objective used to fit incumbent hurdle occurrence trees."""

import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from chronokalshi.ordinal_valuation.hurdle_joint import (
    HurdleComponents, QuadraticMixLoss, fit_occurrence, occurrence_objective,
)
from chronokalshi.ordinal_valuation.hurdle_joint_study import select


class HurdleObjectiveTests(unittest.TestCase):
    def test_quadratic_is_the_exact_score_of_the_hurdle_mixture(self):
        low = np.array([[1., 0., 0.], [.6, .4, 0.]])
        high = np.array([[0., .25, .75], [0., .2, .8]])
        truth = np.array([[0., 1., 0.], [1., 0., 0.]])
        probability = np.array([.3, .8])
        for a, b, c in ((low, high, truth), tuple(x.cumsum(axis=1)[:, :-1] for x in (low, high, truth))):
            mix = (1 - probability[:, None]) * a + probability[:, None] * b
            terms = QuadraticMixLoss.from_vectors(a, b, c)
            np.testing.assert_allclose(terms.value(probability), np.square(mix - c).sum(axis=1))

    def test_custom_gradient_matches_the_normalized_joint_loss(self):
        low = np.array([[1., 0., 0.], [.6, .4, 0.]])
        high = np.array([[0., .25, .75], [0., .2, .8]])
        truth = np.array([[0., 1., 0.], [1., 0., 0.]])
        bucket = QuadraticMixLoss.from_vectors(low, high, truth)
        temperature = QuadraticMixLoss.from_vectors(*(x.cumsum(axis=1)[:, :-1] for x in (low, high, truth)))
        margin, update = np.array([-.3, .7]), np.array([.05, -.20])
        weight = np.array([.7, 1.3])
        objective, scales, _ = occurrence_objective(margin, np.array([1., 0.]), weight,
                                                     (temperature, bucket), .35)

        def loss(correction):
            p = expit(margin + correction)
            return weight * (.65 * temperature.value(p) / scales[0] + .35 * bucket.value(p) / scales[1]
                             + .5 * objective.penalty * correction**2)

        delta = 1e-5
        derivative = (loss(update + delta) - loss(update - delta)) / (2 * delta)
        gradient, hessian = objective(update)
        np.testing.assert_allclose(gradient, derivative, atol=1e-9)
        self.assertTrue((hessian > 0).all())

    def test_zero_bucket_leverage_preserves_the_original_occurrence_weight(self):
        low = np.array([[1., 0.], [.4, .6]])
        high = np.array([[0., 1.], [.4, .6]])
        terms = QuadraticMixLoss.from_vectors(low, high, np.array([[0., 1.], [1., 0.]]))
        np.testing.assert_allclose(terms.optimal_probability([.2, .6]), [1., .6])
        hurdle = HurdleComponents(np.array([[70., 71.]]), np.array([[1., 0.]]), np.array([[0., 1.]]),
                                  np.zeros(1))
        np.testing.assert_allclose(hurdle.forecast().weights, [[.5, .5]])

    def test_both_native_boosters_fit_the_scoring_rule_using_weather_features(self):
        n = 600
        rows = pd.DataFrame({"temp_gain": np.r_[np.zeros(n // 2), np.ones(n // 2)]})
        event = rows.temp_gain.to_numpy()
        low = np.tile([1., 0.], (n, 1))
        high = 1 - low
        terms = QuadraticMixLoss.from_vectors(low, high, np.column_stack([1 - event, event]))
        zero = np.zeros(n)
        objective, scales, prior = occurrence_objective(zero, event, np.ones(n), (terms, terms), .5)
        for engine in ("lightgbm", "xgboost"):
            fitted = fit_occurrence(engine, rows, ["temp_gain"], objective, offset=True,
                                    scales=scales, prior=prior, settings={"threads": 2, "seed": 19})
            pmf = expit(fitted.predict(rows, zero))
            self.assertLess(terms.value(pmf).mean(), .1)
            self.assertLess(pmf[0], pmf[-1])

    def test_validation_screen_compares_joint_scores_to_the_native_forecast(self):
        scores = pd.DataFrame({"engine": "lightgbm", "model": ["base", "candidate", "bucket_only", "unsafe"],
                               "variant": ["native", "continue_joint_20", "continue_bucket", "replace_joint_20"],
                               "crps": [1., 1.006, .95, 1.05], "bucket_brier": [.5, .49, .4, .45]})
        choices = select(scores).set_index("tolerance").selected
        self.assertEqual(choices.loc[0.], "base")
        self.assertEqual(choices.loc[.01], "candidate")


if __name__ == "__main__":
    unittest.main()
