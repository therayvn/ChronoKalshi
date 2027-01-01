"""Historical error pools and leaf-weighted conditional distributions."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import ndtr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .settlement import normalize


class StableScaler(StandardScaler):
    """Freeze unidentifiable columns and bound out-of-training extrapolation."""

    def transform(self, x, copy=None):
        standardized = super().transform(x, copy=copy)
        # A field that first appears after the fit can have physical values in
        # the hundreds. It has no fitted meaning, even though scale_ is one.
        standardized[:, self.var_ <= 1e-10] = 0
        return standardized.clip(-8., 8.)


def preprocessor():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StableScaler())


def effective_size(weight):
    return 1 / np.square(normalize(weight)).sum(axis=-1)


def hour_pool(hour, dates, query_hour, query_dates, variant):
    """Each analog issue matches the clock; seasonal kernels use a circular annual clock."""
    clock = np.abs(np.asarray(query_hour)[:, None] - hour)
    eligible = clock < 1
    eligible = np.where(eligible.any(axis=1, keepdims=True), eligible, clock == clock.min(axis=1, keepdims=True))
    age = (query_dates[:, None] - dates).astype("timedelta64[D]").astype(float)
    if (age <= 0).any():
        raise ValueError("Analog library must predate all evaluated dates")
    if variant == "rolling":
        # Freeze the most recent 180 training-calendar days at the fit cutoff.
        # Aging against each test issue would exhaust the library during a full year.
        rolling = eligible & (dates >= dates.max() - np.timedelta64(180, "D"))
        return np.where(rolling.any(axis=1, keepdims=True), rolling, eligible)
    if variant == "seasonal":
        return eligible * np.exp(-.5 * ((age + 182.625) % 365.25 - 182.625) ** 2 / 50**2)
    return eligible.astype(float)


@dataclass
class ErrorPool:
    scaler: object
    x: np.ndarray
    errors: np.ndarray
    hours: np.ndarray
    days: np.ndarray

    @classmethod
    def fit(cls, x, errors, rows):
        scaler = preprocessor().fit(x)
        return cls(scaler, scaler.transform(x), np.asarray(errors), rows.hour.to_numpy(),
                   rows.day.to_numpy(dtype="datetime64[D]"))

    def amount(self, x, rows, center, settlement, *, method="knn", neighbors=100, metric="euclidean",
               weighting="gaussian", importance=None, bandwidth=0., days=None):
        query = self.scaler.transform(x)
        library = np.arange(len(self.x))
        if days is not None:
            library = library[self.days >= self.days.max() - np.timedelta64(days, "D")]
        importance = np.ones(self.x.shape[1]) if importance is None else importance
        index = NearestNeighbors(n_neighbors=min(neighbors, len(library)), metric=metric, n_jobs=2)
        if method == "knn":
            index.fit(self.x[library] * importance)
        masses, sizes = [], []
        for start in range(0, len(rows), 96):
            stop = min(start + 96, len(rows))
            if method == "knn":
                distance, analog = index.kneighbors(query[start:stop] * importance)
                analog = library[analog]
                local = (distance[:, [-1]] * .5).clip(.05)
                weight = (np.exp(-.5 * (distance / local) ** 2) if weighting == "gaussian" else
                          1 / (distance + .25) if weighting == "inverse" else np.ones_like(distance))
            else:
                analog = library[None, :]
                weight = hour_pool(self.hours[library], self.days[library], rows.hour.iloc[start:stop],
                                   rows.day.iloc[start:stop].to_numpy(dtype="datetime64[D]"), method)
            weight = normalize(weight)
            draws = center[start:stop, None] + self.errors[analog]
            if bandwidth:
                # Adapt the kernel width to the local weighted residual spread.
                mean = (weight * draws).sum(axis=1, keepdims=True)
                scale = bandwidth * np.sqrt((weight * (draws - mean) ** 2).sum(axis=1)).clip(.4, 5.)
                cdf = np.einsum("ijk,ij->ik", ndtr((settlement.edges - draws[:, :, None]) / scale[:, None, None]), weight)
                mass = settlement.from_cdf(cdf)
            else:
                mass = settlement.from_draws(draws, weight)
            masses.append(mass)
            sizes.append(effective_size(weight))
        return np.vstack(masses), np.concatenate(sizes)


def terminal_leaves(model, x):
    if hasattr(model, "booster_"):
        values = model.booster_.predict(x, pred_leaf=True, num_threads=2)
    else:
        values = model.apply(x)
    return np.asarray(values).reshape(len(x), -1).astype(int)


@dataclass
class LeafPool:
    model: object
    encoder: object
    leaves: object
    errors: np.ndarray

    @classmethod
    def fit(cls, model, x, errors):
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        leaves = encoder.fit_transform(terminal_leaves(model, x))
        return cls(model, encoder, leaves.T.tocsr(), errors)

    def predict(self, x, center, settlement, physical=None, neighbors=100):
        query = self.encoder.transform(terminal_leaves(self.model, x))
        mass, sizes = [], []
        for start in range(0, len(x), 96):
            stop = min(start + 96, len(x))
            overlap = (query[start:stop] @ self.leaves).toarray()
            similarity = (overlap + .1) ** 2
            if physical is not None:
                query_state, analog_state = physical
                difference = np.clip(query_state[start:stop, None, :] - analog_state, -10, 10)
                distance = (difference**2).mean(axis=2)
                distance -= distance.min(axis=1, keepdims=True)
                similarity *= np.exp(-distance / 2)
            index = np.argpartition(similarity, -neighbors, axis=1)[:, -neighbors:]
            weight = np.take_along_axis(similarity, index, axis=1)
            mass.append(settlement.from_draws(center[start:stop, None] + self.errors[index], weight))
            sizes.append(effective_size(weight))
        return np.vstack(mass), np.concatenate(sizes)


@dataclass
class QuantileForest:
    scaler: object
    model: object
    encoder: object
    leaf_mass: np.ndarray

    @classmethod
    def fit(cls, x, target, grid, *, seed=19):
        scaler = preprocessor().fit(x)
        values = scaler.transform(x)
        forest = RandomForestRegressor(n_estimators=72, min_samples_leaf=24, max_features=.75, n_jobs=1,
                                       random_state=seed).fit(values, target)
        leaves = forest.apply(values)
        encoder = OneHotEncoder(handle_unknown="error", dtype=np.float32).fit(leaves)
        base = int(grid[0])
        label = np.asarray(target, int).clip(base, grid[-1]) - base
        histograms = []
        for tree, sample in enumerate(forest.estimators_samples_):
            cols = np.searchsorted(encoder.categories_[tree], leaves[sample, tree])
            history = sparse.coo_matrix((np.ones(len(sample)), (cols, label[sample])),
                                        shape=(len(encoder.categories_[tree]), len(grid))).toarray()
            histograms.append(normalize(history))
        return cls(scaler, forest, encoder, np.vstack(histograms).astype("float32"))

    def predict(self, x):
        leaf = self.encoder.transform(self.model.apply(self.scaler.transform(x)))
        return normalize(leaf @ self.leaf_mass)
