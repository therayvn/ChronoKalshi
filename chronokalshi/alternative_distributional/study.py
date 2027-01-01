"""Run the staged alternative distributional forecast study from local caches."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import dump
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

from ..forecast import remaining_upside_trees as trees
from ..forecast.artifacts import json_write, write
from ..forecast.extended_metrics import KEY
from ..ordinal_valuation.data import history_before
from ..store import atomic
from .densities import DistributionBoost, GatedExperts, NeuralDensity
from .empirical import ErrorPool, LeafPool, QuantileForest, preprocessor
from .inputs import BASE, MARKET, XGB, aligned, read_inputs
from .market import Correction, contract_inputs, fit_temperature, offset_probabilities
from .settlement import hurdle, normalize

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None


LOG = logging.getLogger(__name__)
OUTPUT = Path("forecast/alternative_distributional/runs/stable_features")


class Study:
    def __init__(self, data, output):
        self.data, self.output = data, output
        self.rows, self.x, self.settlement = data.rows, data.weather, data.settlement
        self.train = np.flatnonzero(self.rows.phase.eq("head"))
        self.calibration = np.flatnonzero(self.rows.phase.eq("calibration"))
        self.ids = np.flatnonzero(self.rows.phase.isin(["selection", "test"]))
        self.target = self.rows.actual.to_numpy(dtype=int)
        self.center = np.floor(self.x.fundamental_mean.to_numpy() + .5).astype(int)
        self.anchor = np.floor(self.rows.observed_extreme.to_numpy()).astype(int)
        self.event = self.target > self.anchor
        self.evidence = self.rows.iloc[self.ids]
        self.test = self.rows.phase.eq("test").to_numpy()
        self.model_dir = output / "models"
        self.prediction_dir = output / "predictions"
        self.meta_dir = output / "variants"
        for path in (self.model_dir, self.prediction_dir, self.meta_dir):
            path.mkdir(parents=True, exist_ok=True)

    def save(self, name, family, pmf, *, ids=None, model=None, started=None, inference=None, scope="weather",
             oracle=False, parameters=None, diagnostics=None):
        ids = self.ids if ids is None else np.asarray(ids)
        rows = self.rows.iloc[ids]
        pmf = normalize(pmf)
        if pmf.shape != (len(ids), len(self.settlement.grid)) or rows.duplicated(KEY).any():
            raise ValueError(f"Forecast rows do not align for {name}")
        table = rows[KEY + ["phase"]].assign(pmf=list(pmf.astype("float32")))
        if diagnostics:
            table = table.assign(**diagnostics)
        write(self.prediction_dir, name, table)
        artifact_size = None
        if model is not None:
            path = self.model_dir / f"{name}.joblib"
            atomic(path, lambda stage: dump(model, stage, compress=2))
            artifact_size = path.stat().st_size
        train = self.rows.iloc[self.train]
        n_parameters = sum(p.numel() for p in model.model.parameters()) if isinstance(model, NeuralDensity) else None
        info = dict(model=name, family=family, scope=scope, oracle=oracle, parameters=parameters or {},
                    train_start=train.day.min() if model is not None else None,
                    train_end=train.day.max() if model is not None else None,
                    last_train_label=train.label_at.max().isoformat() if model is not None else None,
                    test_start=rows.loc[rows.phase.eq("test"), "day"].min() if rows.phase.eq("test").any() else None,
                    test_end=rows.day.max(), fit_s=started, batch_ms_per_issue=1000 * inference / len(ids) if inference else None,
                    pmf_working_mb=pmf.nbytes / 1e6, artifact_bytes=artifact_size, parameters_count=n_parameters)
        json_write(self.meta_dir / f"{name}.json", info)
        LOG.info("Saved %s (%s issues)", name, len(rows))

    def fitted(self, name, family, fit, predict, *, ids=None, scope="weather", parameters=None):
        if (self.meta_dir / f"{name}.json").is_file():
            return
        start = perf_counter()
        model = fit()
        seconds_fit = perf_counter() - start
        start = perf_counter()
        mass, diagnostics = predict(model)
        self.save(name, family, mass, ids=ids, model=model, started=seconds_fit, inference=perf_counter() - start,
                  scope=scope, parameters=parameters, diagnostics=diagnostics)

    def existing(self):
        for name, mass in self.data.baselines.items():
            self.save(name, "Incumbent", mass[self.ids], parameters={"source": "production and expanding OOF cache"})
        for engine in ("lightgbm", "xgboost"):
            for objective, method in (("direct", "point"), ("residual", "point"), ("latest", "point"),
                                      ("latest", "quantile")):
                name = f"hrrr_{engine}_{objective}_{method}"
                table = pd.read_parquet(self.data.snapshot / "predictions" / f"{name}.parquet")
                index = aligned(self.rows, table)
                ids = np.flatnonzero(self.test & (index >= 0))
                self.save(name, "Incumbent", np.stack(table.pmf.iloc[index[ids]]), ids=ids,
                          parameters={"source": "production test predictions"})
        self.save(MARKET, "Kalshi", self.data.contracts.lift(self.data.contracts.quotes[self.market_ids], self.market_ids),
                  ids=self.market_ids, scope="market", parameters={"tails": "geometric, ratio 0.65"})

    @property
    def market_ids(self):
        return self.ids[self.data.contracts.audit.complete.to_numpy()[self.ids]]

    def reconstruct(self):
        levels = self.data.settings["quantiles"]
        for engine, q in self.data.quantiles.items():
            lo = self.target[self.train] - q[self.train, 0]
            hi = self.target[self.train] - q[self.train, -1]
            residuals = (np.sort(np.r_[lo[lo < 0], -1.]), np.sort(np.r_[hi[hi > 0], 1.]))
            for method in ("linear", "cubic", "cdf", "gaussian", "empirical_tails", "discrete"):
                start = perf_counter()
                mass = self.settlement.quantile_reconstruction(q[self.ids], levels, method, residuals)
                self.save(f"reconstruction_{engine}_{method}", "Reconstruction", mass,
                          parameters={"input": "calibrated hurdle quantiles", "reconstruction": method},
                          inference=perf_counter() - start)

    def empirical(self):
        train, ids = self.train, self.ids
        x, rows = self.x, self.rows
        errors = self.target[train] - self.center[train]
        amount = [
            ("hour", {"method": "hour"}), ("seasonal", {"method": "seasonal"}), ("rolling", {"method": "rolling"}),
            ("knn_35", {"neighbors": 35}), ("knn_100", {"neighbors": 100}), ("knn_250", {"neighbors": 250}),
            ("knn_manhattan", {"metric": "manhattan", "weighting": "inverse"}),
            ("knn_uniform", {"weighting": "uniform"}),
            ("knn_weighted", {"importance": np.where(x.columns.isin(
                ["hour", "KNYC__deficit", "fundamental_upside", "fundamental_sd", "nwp_disagreement"]), 2., 1.)}),
            ("knn_recent90", {"days": 90}), ("knn_recent180", {"days": 180}),
            ("kde_025", {"bandwidth": .25}), ("kde_060", {"bandwidth": .60}),
        ]
        for name, config in amount:
            def predict(model):
                mass, size = model.amount(x.iloc[ids], rows.iloc[ids], self.center[ids], self.settlement, **config)
                return self.settlement.evidence(mass, self.evidence), {"effective_size": size}

            self.fitted(f"empirical_{name}", "Empirical residuals", lambda: ErrorPool.fit(
                x.iloc[train], errors, rows.iloc[train]), predict,
                parameters={key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in config.items()})
        broad = self.data.broad
        first = rows.iloc[train].iloc[0]
        before = history_before(broad, first.issue_at, first.day)
        columns = list(x.columns.difference([key for key in x if key.startswith("fundamental_")]))
        # The leaf maps are fixed before the residual library starts. Reusing the
        # final production checkpoint here would let its fit see validation labels.
        geometry = self.data.tree_features
        geometry_x = broad.loc[before, geometry].astype("float32")
        common = rows[geometry].astype("float32")
        for engine in ("lightgbm", "xgboost"):
            model = trees.estimator(engine, self.data.settings | {"tree_estimators": 64, "threads": 3}).fit(
                geometry_x, broad.actual.loc[before] - broad.observed_extreme.loc[before])
            for hybrid in (False, True):
                def predict(pool):
                    physical = None
                    if hybrid:
                        scale = preprocessor().fit(x.iloc[train][columns])
                        physical = (scale.transform(x.iloc[ids][columns]), scale.transform(x.iloc[train][columns]))
                    mass, size = pool.predict(common.iloc[ids], self.center[ids], self.settlement, physical)
                    return self.settlement.evidence(mass, self.evidence), {"effective_size": size}

                self.fitted(f"empirical_leaf_{engine}{'_hybrid' if hybrid else ''}", "Empirical residuals", lambda: (
                    LeafPool.fit(model, common.iloc[train], errors)), predict,
                    parameters={"geometry_fit_days": int(broad.day.loc[before].nunique()), "physical_distance": hybrid})

    def hurdle_controls(self):
        low, high, p = self.data.branches["lightgbm"]
        ids = self.ids
        for engine, (a, b, probability) in self.data.branches.items():
            self.save(f"hurdle_{engine}_unchanged", "Hurdle attribution", hurdle(a[ids], b[ids], probability[ids]),
                      diagnostics={"branch_p_up": probability[ids]})
        self.save("oracle_hurdle", "Oracle", hurdle(low[ids], high[ids], self.event[ids]), oracle=True,
                  diagnostics={"branch_p_up": self.event[ids]})
        for name, shift in [("location", self.target[ids] - self.center[ids]), ("dispersion", None)]:
            base = self.data.baselines[BASE][ids]
            grid = self.settlement.grid
            if shift is not None:
                mass = self.settlement.from_draws(grid + shift[:, None], base)
            else:
                center = self.center[ids, None]
                values = [self.settlement.from_draws(center + scale * (grid - center), base)
                          for scale in (.35, .6, .85, 1., 1.3, 1.8)]
                errors = np.stack([((value.cumsum(1)[:, :-1] - (self.target[ids, None] <= grid[:-1]))**2).sum(1)
                                   for value in values], axis=1)
                mass = np.stack(values, axis=1)[np.arange(len(ids)), errors.argmin(axis=1)]
            self.save(f"oracle_{name}", "Oracle", mass, oracle=True)
        train = self.train
        for name, state in (("weather", self.rows.realized_weather),
                            ("timing", self.rows.observed_peak_at.gt(self.rows.issue_at))):
            estimates = []
            for i in ids:
                compatible = train[(state.iloc[train].to_numpy() == state.iat[i])
                                   & (abs(self.rows.hour.iloc[train].to_numpy() - self.rows.hour.iat[i]) < 1)]
                library = compatible if len(compatible) >= 12 else train
                estimates.append(self.settlement.from_draws(
                    (self.center[i] + self.target[library] - self.center[library])[None, :])[0])
            self.save(f"oracle_{name}", "Oracle", self.settlement.evidence(np.stack(estimates), self.evidence), oracle=True)

    def conditional(self):
        train, ids, x = self.train, self.ids, self.x
        common = x.drop(columns=[name for name in x if name.startswith("fundamental_")])
        low, high, incumbent = self.data.branches["lightgbm"]
        positive = train[self.event[train]]
        y = self.target[positive] - self.anchor[positive]
        up = self.anchor[ids]
        low_train = self.rows.phase.eq("calibration").to_numpy()
        classifiers = {
            "logistic": LogisticRegression(C=.1, max_iter=400),
            "mlp": MLPClassifier(hidden_layer_sizes=(16,), alpha=.08, max_iter=230, random_state=19),
            **{key: trees.estimator(key, self.data.settings | {"tree_estimators": 75, "threads": 3}, classifier=True)
               for key in ("lightgbm", "xgboost")},
        }
        probabilities = {}
        for name, estimator in classifiers.items():
            start = perf_counter()
            fitted = make_pipeline(preprocessor(), estimator).fit(x.iloc[train], self.event[train])
            if FrozenEstimator is None:
                model = CalibratedClassifierCV(fitted, method="sigmoid", cv="prefit")
            else:
                model = CalibratedClassifierCV(FrozenEstimator(fitted), method="sigmoid")
            model.fit(x.loc[low_train], self.event[low_train])
            fit_s = perf_counter() - start
            start = perf_counter()
            p = model.predict_proba(x.iloc[ids])[:, 1]
            probabilities[name] = p
            self.save(f"hurdle_classifier_{name}", "Hurdle classifier", hurdle(low[ids], high[ids], p), model=model,
                      started=fit_s, inference=perf_counter() - start, diagnostics={"branch_p_up": p},
                      parameters={"calibration": "separate chronological sigmoid"})
        for family in ("gaussian", "student", "skewnormal", "skewstudent", "gamma", "lognormal",
                       "negative_binomial", "truncated_student"):
            if family in ("gaussian", "student", "skewnormal", "skewstudent"):
                # The direct response is centered at an as-of weather anchor.
                anchor = np.floor(self.rows.raw_hrrr.to_numpy() + .5).astype(int)
                self.fitted(f"boost_{family}", "Distributional boosting", lambda: DistributionBoost.fit(
                    common.iloc[train], self.target[train] - anchor[train], family),
                    lambda model: (self.settlement.evidence(model.predict(common.iloc[ids], anchor[ids],
                                                                          self.settlement), self.evidence), None),
                    parameters={"distribution": family, "target": "official high minus raw HRRR high"})
                continue
            self.positive_branch(family, lambda: DistributionBoost.fit(x.iloc[positive], y, family),
                                 lambda model: model.predict(x.iloc[ids], up, self.settlement), probabilities)
        max_up = 45
        self.positive_branch("categorical", lambda: HistGradientBoostingClassifier(
            max_iter=70, max_leaf_nodes=9, min_samples_leaf=60, random_state=19).fit(x.iloc[positive], y.clip(1, max_up)),
            lambda model: self.settlement.from_draws(up[:, None] + model.classes_, model.predict_proba(x.iloc[ids])),
            probabilities)
        self.positive_branch("empirical", lambda: ErrorPool.fit(x.iloc[positive], y, self.rows.iloc[positive]),
                             lambda model: positive_empirical(model, x.iloc[ids], up, self.settlement), probabilities)
        self.fitted("quantile_forest", "Quantile regression forest",
                    lambda: QuantileForest.fit(common.iloc[train], self.target[train], self.settlement.grid),
                    lambda model: (self.settlement.evidence(model.predict(common.iloc[ids]), self.evidence), None))
        self.positive_branch("mixture2", lambda: NeuralDensity.fit(x.iloc[positive], y, "gaussian_mixture", positive=True),
                             lambda model: model.predict(x.iloc[ids], up, self.settlement)[0], probabilities)
        for kind, components, seed in (("gaussian_mixture", 1, 19), ("gaussian_mixture", 2, 19),
                                        ("gaussian_mixture", 2, 37), ("student_mixture", 2, 19),
                                        ("student_mixture", 2, 37)):
            self.neural(common, kind, components, seed, stack=False)
        self.controlled()

    def controlled(self):
        """Same weather features, anchor, train dates and scoring for four distribution estimators."""
        x = self.x.drop(columns=[name for name in self.x if name.startswith("fundamental_")])
        train, ids = self.train, self.ids
        anchor = np.floor(self.rows.raw_hrrr.to_numpy() + .5).astype(int)
        error = self.target[train] - anchor[train]
        settings = self.data.settings | {"tree_estimators": 72, "threads": 3}
        levels = trees.TREE_QUANTILES

        def quantile_prediction(model):
            q = trees.quantiles(model, x.iloc[ids]) + anchor[ids, None]
            return self.settlement.evidence(self.settlement.quantile_reconstruction(q, levels, "cdf"),
                                            self.evidence), None

        self.fitted("controlled_quantiles_lightgbm", "Controlled quantiles",
                    lambda: trees.quantile_models("lightgbm", x.iloc[train], error, settings), quantile_prediction,
                    parameters={"quantiles": list(levels), "target": "official high minus raw HRRR high"})
        def empirical_prediction(pool):
            raw, size = pool.amount(x.iloc[ids], self.evidence, anchor[ids], self.settlement)
            return self.settlement.evidence(raw, self.evidence), {"effective_size": size}

        self.fitted("controlled_empirical_hrrr", "Empirical residuals",
                    lambda: ErrorPool.fit(x.iloc[train], error, self.rows.iloc[train]), empirical_prediction,
                    parameters={"neighbors": 100, "target": "official high minus raw HRRR high"})

    def positive_branch(self, label, fit, predict, probabilities):
        ids = self.ids
        low, _, old = self.data.branches["lightgbm"]
        variants = (("incumbent", old[ids]), *probabilities.items())
        if all((self.meta_dir / f"hurdle_{name}_{label}.json").is_file() for name, _ in variants):
            return
        start = perf_counter()
        fitted = fit()
        elapsed = perf_counter() - start
        start = perf_counter()
        positive = predict(fitted)
        inference = perf_counter() - start
        for name, p in variants:
            self.save(f"hurdle_{name}_{label}", "Hurdle upside", hurdle(low[ids], positive, p),
                      model=fitted if name == "incumbent" else None, started=elapsed, inference=inference,
                      parameters={"positive_branch": label, "occurrence_branch": name},
                      diagnostics={"branch_p_up": p})

    def neural(self, x, kind, components, seed, *, stack):
        train, ids = self.train, self.ids
        anchor = self.center if stack else np.floor(self.rows.raw_hrrr.to_numpy() + .5).astype(int)
        name = f"{kind}_{components}_seed{seed}" + ("_stack" if stack else "")
        def predict(fitted):
            pmf, weights = fitted.predict(x.iloc[ids], anchor[ids], self.settlement)
            diagnostics = {f"weight_{i+1}": weights[:, i] for i in range(components)} if weights is not None else None
            return self.settlement.evidence(pmf, self.evidence), diagnostics
        self.fitted(name, "Conditional flow" if kind == "flow" else "Mixture density",
                    lambda: NeuralDensity.fit(x.iloc[train], self.target[train] - anchor[train], kind,
                                              seed=seed, components=components),
                    predict, parameters={"components": components, "seed": seed, "stacked": stack})

    def market(self):
        panel = self.data.contracts
        ids = np.flatnonzero(panel.audit.complete & self.rows.phase.isin(["head", "calibration", "selection", "test"]))
        q, f, valid, x, new = contract_inputs(self.data, ids)
        phase = self.rows.phase.iloc[ids].to_numpy()
        train, calibration = phase == "head", phase == "calibration"
        evaluation = np.isin(phase, ["selection", "test"])
        out = ids[evaluation]
        winner = panel.winner[ids]
        q_eval, f_eval, valid_eval = q[evaluation], f[evaluation], valid[evaluation]
        start = perf_counter()
        temperature = fit_temperature(q[calibration], valid[calibration], winner[calibration])
        self.save("market_temperature", "Market calibration", panel.lift(offset_probabilities(
            q_eval, (1 / temperature - 1) * np.log(q_eval.clip(1e-7)), valid_eval), out), ids=out,
            model={"temperature": temperature}, started=perf_counter() - start, scope="market",
            parameters={"temperature": temperature, "fit_window": "calibration"})
        for weight in (.05, .15):
            self.save(f"market_blend_{int(100 * weight)}", "Market blend",
                      panel.lift((1 - weight) * q_eval + weight * f_eval, out), ids=out,
                      scope="market", parameters={"fundamental_weight": weight})
        # Regime weights use validation likelihood and shrink toward the market.
        regime = self.rows.regime.iloc[ids].to_numpy()
        weights = {}
        for key in np.unique(regime[calibration]):
            subset = calibration & (regime == key)
            if subset.sum() >= 50:
                weights[key] = float(minimize_scalar(lambda w: -np.log(
                    ((1 - w) * q[subset] + w * f[subset])[np.arange(subset.sum()), winner[subset]].clip(1e-9)
                ).mean() + .08 * w, bounds=(0., .6), method="bounded").x)
        blend = np.asarray([weights.get(key, .0) for key in regime[evaluation]])[:, None]
        self.save("market_blend_regime", "Market blend", panel.lift((1 - blend) * q_eval + blend * f_eval, out),
                  ids=out, model=weights, scope="market", parameters={"fit_window": "calibration"})
        for name, kind, design in (("linear", "linear", x), ("boost", "boost", x),
                                   ("neural", "neural", x), ("new_information", "linear", new)):
            self.fitted(f"market_correction_{name}", "Market correction", lambda: Correction.fit(
                design[train], q[train], valid[train], winner[train], kind),
                lambda fitted: (panel.lift(fitted.predict(design[evaluation], q_eval, valid_eval), out), None),
                ids=out, scope="market", parameters={"offset": "archived market", "near_zero_dust": .001})

    def advanced(self):
        common = self.x.drop(columns=[name for name in self.x if name.startswith("fundamental_")])
        self.neural(common, "gaussian_mixture", 3, 19, stack=False)
        self.neural(common, "flow", 1, 19, stack=False)
        self.neural(self.x, "flow", 1, 19, stack=True)
        positive = self.train[self.event[self.train]]
        ids = self.ids
        y = self.target[positive] - self.anchor[positive]
        self.positive_branch("flow", lambda: NeuralDensity.fit(self.x.iloc[positive], y, "flow", positive=True),
                             lambda model: model.predict(self.x.iloc[ids], self.anchor[ids], self.settlement)[0], {})
        anchor = np.floor(self.rows.raw_hrrr.to_numpy() + .5).astype(int)
        day = self.rows.day.iloc[self.train[int(.68 * len(self.train))]]
        gate = self.train[self.rows.day.iloc[self.train].ge(day)]
        early = self.train[history_before(self.rows, self.rows.issue_at.iloc[gate].min(), day).iloc[self.train]]

        def predict(model):
            mass, weight = model.predict(common.iloc[ids], anchor[ids], self.settlement)
            return self.settlement.evidence(mass, self.evidence), {f"weight_{i + 1}": weight[:, i] for i in range(3)}

        self.fitted("boosted_mixture_experts", "Mixture density", lambda: GatedExperts.fit(
            common, self.target, anchor, early, gate, self.settlement), predict,
            parameters={"clusters": 3, "gate_training_start": day, "gate": "stagewise interval likelihood"})


def positive_empirical(model, x, anchor, settlement):
    # Reuse the nearest neighbor PMF constructor without weather target labels at inference.
    from sklearn.neighbors import NearestNeighbors

    index = NearestNeighbors(n_neighbors=100, n_jobs=2).fit(model.x)
    dist, ids = index.kneighbors(model.scaler.transform(x))
    weight = np.exp(-.5 * (dist / (.5 * dist[:, [-1]]).clip(.05)) ** 2)
    return settlement.from_draws(anchor[:, None] + model.errors[ids], weight)


def execute(lake, output, phases):
    study = Study(read_inputs(lake), output)
    rows = study.rows
    write(output, "coverage", rows.groupby("phase").day.agg(first="min", last="max", days="nunique",
                                                         issues="size").reset_index())
    if 1 in phases:
        study.existing()
        study.reconstruct()
        study.empirical()
        study.hurdle_controls()
        json_write(output / "phase_1.json", {"complete": True})
    if 2 in phases:
        study.conditional()
        json_write(output / "phase_2.json", {"complete": True})
    if 3 in phases:
        study.market()
        json_write(output / "phase_3.json", {"complete": True})
    if 4 in phases:
        from .trajectories import run_trajectories

        run_trajectories(study, lake)
        json_write(output / "phase_4.json", {"complete": True})
    if 5 in phases:
        study.advanced()
        json_write(output / "phase_5.json", {"complete": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phases", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    execute(args.lake, args.output or args.lake / OUTPUT, args.phases)


if __name__ == "__main__":
    main()
