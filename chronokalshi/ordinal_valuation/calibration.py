"""Chronological calibration on the common integer settlement simplex."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from .features import clock_groups
from .probability import DistributionBlender, from_survival, survival


def log_mass(mass):
    return np.log(np.clip(mass, 1e-12, 1))


def temperature(mass, inverse_temp):
    scaled = softmax(log_mass(mass) * inverse_temp, axis=1) * (mass > 0)
    return scaled / scaled.sum(axis=1, keepdims=True)


def blend_weight(fundamental, ordinal, target, score=None):
    if score is not None:
        result = minimize_scalar(lambda weight: score((1 - weight) * fundamental + weight * ordinal),
                                 bounds=(0., 1.), method="bounded")
        return float(min((0., float(result.x), 1.), key=lambda w: score((1 - w) * fundamental + w * ordinal)))
    diff = survival(ordinal) - survival(fundamental)
    error = target - survival(fundamental)
    denom = np.square(diff).sum()
    return float(np.clip((error * diff).sum() / denom, 0, 1)) if denom else 0.


class SimplexCalibrator:
    """Fit on a separate past calibration cohort, then reapply the settlement feasibility checks."""

    def __init__(self, method, grid):
        self.method = method
        self.grid = np.asarray(grid)

    def _groups(self, mass, hours, high_age):
        clock = clock_groups(hours)
        if self.method != "conditional":
            return clock
        center = mass @ self.grid
        sd = np.sqrt((mass * (self.grid - center[:, None])**2).sum(axis=1))
        return np.array(["/".join((c, "wide" if wide else "narrow", "recent" if recent else "older"))
                         for c, wide, recent in zip(clock, sd > self.sd_split, np.asarray(high_age) <= 1., strict=True)])

    def fit(self, mass, actual, *, hours, days, fundamental, high_age, score=None):
        actual = np.asarray(actual)
        idx = actual.astype(int) - self.grid[0]
        target = actual[:, None] >= self.grid[None, 1:]
        self.fit_days = len(np.unique(days))
        if self.method == "identity":
            return self
        if self.method in ("temperature", "clock_temperature", "conditional"):
            def fit_temp(sample, parent=1., penalty=.002):
                local, observed = mass[sample], idx[sample]
                def loss(scale):
                    p = temperature(local, scale)
                    return -log_mass(p[np.arange(len(local)), observed]).mean() + penalty * np.log(scale / parent)**2
                return float(minimize_scalar(loss, bounds=(.3, 3.5), method="bounded").x)

            self.pooled = fit_temp(slice(None))
            self.temps = {}
            if self.method != "temperature":
                center = mass @ self.grid
                self.sd_split = float(np.median(np.sqrt((mass * (self.grid - center[:, None])**2).sum(axis=1))))
                groups = self._groups(mass, hours, high_age)
                for group in np.unique(groups):
                    selected = group == groups
                    if len(np.unique(np.asarray(days)[selected])) >= 18 and selected.sum() >= 60:
                        self.temps[group] = fit_temp(selected, self.pooled, .08)
        elif self.method == "isotonic":
            flat = survival(mass).ravel()
            interior = (flat > 0) & (flat < 1)
            if interior.any():
                self.isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0., y_max=1.)
                self.isotonic.fit(flat[interior], target.ravel()[interior])
            else:
                self.isotonic = None
        elif self.method == "dirichlet":
            # Diagonal affine log-probability map with temperature-specific intercepts.
            # Penalize departure from the identity to pool sparse settlement cells.
            features = log_mass(mass)
            width = mass.shape[1]
            sample = np.arange(len(mass))

            def loss(parameters):
                slope, bias = parameters[:width], parameters[width:]
                probability = softmax(features * slope + bias, axis=1)
                error = -log_mass(probability[sample, idx]).mean()
                probability[sample, idx] -= 1
                deviation = parameters - np.r_[np.ones(width), np.zeros(width)]
                regularization = .12
                grad = np.r_[(probability * features).mean(axis=0), probability.mean(axis=0)]
                return error + .5 * regularization * deviation @ deviation, grad + regularization * deviation

            with threadpool_limits(limits=2, user_api="blas"):
                fitted = minimize(loss, np.r_[np.ones(width), np.zeros(width)], jac=True, method="L-BFGS-B",
                                  bounds=[(.2, 3.)] * width + [(None, None)] * width)
            self.slope, self.bias = np.split(fitted.x, 2)
        elif self.method == "shrinkage":
            self.weight = blend_weight(fundamental, mass, target, score=score)
        else:
            raise ValueError(f"Unknown settlement calibration: {self.method}")
        return self

    def transform(self, mass, *, hours, fundamental, high_age):
        if self.method == "identity":
            return mass
        if self.method in ("temperature", "clock_temperature", "conditional"):
            if self.temps:
                groups = self._groups(mass, hours, high_age)
                scale = np.array([self.temps.get(group, self.pooled) for group in groups])[:, None]
            else:
                scale = self.pooled
            return temperature(mass, scale)
        if self.method == "isotonic":
            if self.isotonic is None:
                return mass
            basis = survival(mass)
            fitted = self.isotonic.predict(basis.ravel()).reshape(basis.shape)
            fitted = np.where((basis > 0) & (basis < 1), .9 * fitted + .1 * basis, basis)
            return from_survival(fitted)
        if self.method == "dirichlet":
            return softmax(log_mass(mass) * self.slope + self.bias, axis=1)
        return DistributionBlender(self.weight).transform(fundamental, mass)
