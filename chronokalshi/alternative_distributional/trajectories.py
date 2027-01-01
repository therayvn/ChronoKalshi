"""Coherent HRRR residual trajectories on an audited, hourly common-support cohort."""

from dataclasses import dataclass, field
import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.covariance import LedoitWolf
from xgboost import XGBRegressor

from ..forecast.artifacts import write
from ..forecast.data import observation_cache_version
from ..forecast.deterministic_nwp import TEMP
from ..forecast.extended_metrics import KEY
from ..forecast.nwp import future_grid
from ..forecast.remaining_upside_run import source_runs
from ..store import months
from ..temperature import HIGH_COLUMNS
from .empirical import preprocessor


SAMPLES = (100, 500, 1000, 5000)


def read_paths(study, lake):
    data = study.data
    manifest = json.loads((data.snapshot / "configuration.json").read_text(encoding="utf-8"))
    recorded = manifest["benchmark"].replace("\\", "/")
    benchmark = lake / "forecast/deterministic_nwp/runs" / recorded.rstrip("/").split("/")[-1]
    minutes = study.rows.minutes_left
    eligible = minutes.between(120, 21 * 60) & (minutes % 180 == 0)
    rows = study.rows.loc[eligible]
    run = source_runs(lake, benchmark, rows, manifest["definitions"], data.settings, ("hrrr",))["hrrr"]
    chosen, _ = run.select_target_runs(rows)
    grid = future_grid(rows, 60)
    hrrr = np.concatenate([run.values(chosen[i:i+256], grid[i:i+256])[:, :, 0, run.fields.index(TEMP)]
                           for i in range(0, len(rows), 256)]) * 1.8 + 32
    max_future = rows.end_at.to_numpy()[:, None]
    future = (grid > pd.DatetimeIndex(rows.issue_at).as_unit("ns").asi8[:, None])
    if (grid >= pd.DatetimeIndex(max_future[:, 0]).as_unit("ns").asi8[:, None]).any():
        raise ValueError("Trajectory verification crosses a climate-day boundary")
    versions = [observation_cache_version(data.settings), observation_cache_version(data.settings, version=6)]
    cache = lake / "forecast/deterministic_nwp/observation_cache"
    tables = []
    first_month = pd.Timestamp(rows.day.min()).replace(day=1).date().isoformat()
    for first, _ in months(first_month, (pd.Timestamp(rows.day.max()) + pd.Timedelta(days=1)).date().isoformat()):
        # Version six supplies the same retrospective verification vectors.
        # No running-high or predictor fields are read from this cache.
        names = [path for version in versions for path in cache.glob(f"*/{version}/{first:%Y-%m-%d}_*.parquet")]
        if not names:
            continue
        path = max(names, key=lambda path: path.stat().st_mtime_ns)
        table = pd.read_parquet(path, columns=["day", "verification"]).drop_duplicates("day")
        tables.append(table)
    if not tables:
        raise FileNotFoundError("No observation-cache paths matching the running-high station-feed policy")
    source = pd.concat(tables).drop_duplicates("day").set_index("day")
    matched = source.reindex(rows.day).verification
    verify = np.full(hrrr.shape, np.nan)
    has_obs = matched.notna()
    if has_obs.any():
        verify[has_obs] = np.stack(matched[has_obs]).reshape(has_obs.sum(), 24, len(data.settings["station_ids"]))[:, :, 0]
    climate_index = np.minimum((24 - minutes.loc[rows.index] / 60).astype(int).to_numpy(), 23)
    current_error = rows["KNYC__temp_f"].to_numpy() - hrrr[np.arange(len(rows)), climate_index]
    # Verification completeness defines a disclosed common-support retrospective cohort.
    usable = np.all(~future | (np.isfinite(hrrr) & np.isfinite(verify)), axis=1) & np.isfinite(current_error)
    return rows.index.to_numpy()[usable], hrrr[usable], verify[usable], future[usable], current_error[usable]


@dataclass
class PathLibrary:
    residual: np.ndarray
    features: np.ndarray
    lead: np.ndarray
    regime: np.ndarray
    current: np.ndarray
    gap: np.ndarray
    scaler: object
    autoregression: object
    copula_cache: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, x, residual, future, regime, current, gap):
        scaler = preprocessor().fit(x)
        features = scaler.transform(x)
        n = future.sum(axis=1)
        previous = np.column_stack([current, residual[:, :-1]])
        previous = np.where(future & np.isfinite(previous), previous, current[:, None])
        row, col = np.where(future)
        step = col - (24 - n[row]) + 1
        design = np.column_stack([features[row], previous[row, col], step])
        # Shallow autoregression trained on teacher-forced past values, sampled
        # recursively at inference. Innovation scale is fit on a held-out tail.
        cutoff = int(len(x) * .82)
        early = row < cutoff
        model = XGBRegressor(n_estimators=65, max_depth=3, min_child_weight=25, learning_rate=.08,
                             n_jobs=2, random_state=19).fit(design[early], residual[row[early], col[early]])
        innovation = residual[row[~early], col[~early]] - model.predict(design[~early])
        return cls(residual, features, n, np.asarray(regime), current, gap, scaler, (model, innovation))

    def residual_draws(self, x, n, regime, current, mode, rng, count):
        analogs = np.flatnonzero(self.lead == n)
        historical = self.residual[analogs, -n:]
        if mode == "resample":
            state = np.r_[x, current / 3]
            analog_state = np.column_stack([self.features[analogs], self.current[analogs] / 3])
            distance = ((state - analog_state)**2).mean(axis=1)
            closest = np.argsort(distance)[:60]
            weight = np.exp(-.5 * distance[closest] / max(np.median(distance[closest]), .05))
            selected = rng.choice(closest, count, replace=True, p=weight / weight.sum())
            return historical[selected]
        if mode.startswith("copula"):
            key = (mode, n, regime if mode == "copula_regime" else None)
            if key not in self.copula_cache:
                nearest = self.regime[analogs] == regime
                base = historical[nearest] if mode == "copula_regime" and nearest.sum() >= 24 else historical
                if mode == "copula_pooled":
                    base = np.stack([value[-length:][:n] for value, length in zip(self.residual, self.lead) if length >= n])
                ranked = pd.DataFrame(base).rank(pct=True).to_numpy()
                from scipy.special import ndtri

                normal = ndtri(ranked.clip(.003, .997))
                if mode == "copula_hour":
                    corr = np.nan_to_num(np.atleast_2d(np.corrcoef(normal, rowvar=False))) + .03 * np.eye(n)
                else:
                    corr = LedoitWolf().fit(normal).covariance_ + .001 * np.eye(n)
                scale = np.sqrt(np.diag(corr)).clip(.01)
                factor = np.linalg.cholesky(corr / (scale[:, None] * scale))
                self.copula_cache[key] = (factor, np.sort(historical, axis=0))
            factor, ordered = self.copula_cache[key]
            joint = ndtr(rng.standard_normal((count, n)) @ factor.T)
            return ordered[(joint * len(ordered)).astype(int).clip(0, len(ordered) - 1), np.arange(n)]
        if mode == "state_space":
            mean = historical.mean(axis=0)
            centered = historical - mean
            prev = np.column_stack([self.current[analogs] - self.current[analogs].mean(), centered[:, :-1]])
            rho = (np.sum(prev * centered) / max(float(np.sum(prev**2)), .1)).clip(-.9, .97)
            innovation = (centered - rho * prev).std(axis=0).clip(.2)
            shocks = rng.normal(0., innovation, size=(count, n))
            previous = current - self.current[analogs].mean()
            result = np.empty_like(shocks)
            for j in range(n):
                previous = rho * previous + shocks[:, j]
                result[:, j] = mean[j] + previous
            return result
        if mode != "autoregressive":
            raise ValueError(f"Unknown trajectory variant {mode}")
        model, innovation = self.autoregression
        previous = np.full(count, current)
        out = np.empty((count, n))
        design = np.column_stack([np.broadcast_to(x, (count, len(x))), previous, np.ones(count)]).astype("float32")
        for j in range(n):
            design[:, -2], design[:, -1] = previous, j + 1
            previous = model.get_booster().inplace_predict(design) + rng.choice(innovation, count)
            out[:, j] = previous
        return out


def path_scores(simulated, observed, future_hours, proxy_peak_at, issue_hour, raw=None):
    n = len(simulated)
    median = np.median(simulated, axis=0)
    mae = np.abs(median - observed)
    ordered = np.sort(simulated, axis=0)
    crps = np.mean(np.abs(simulated - observed), axis=0) - (np.arange(1 - n, n, 2) @ ordered) / n**2
    n_half = n // 2
    energy = np.linalg.norm(simulated - observed, axis=1).mean() - (
        np.linalg.norm(simulated[:n_half] - simulated[n_half:2 * n_half], axis=1).mean() / 2)
    lag = [j for j in (1, 3, 6) if j < len(observed)]
    variogram = np.mean([np.mean((np.sqrt(np.abs(observed[j:] - observed[:-j])) -
                                  np.sqrt(np.abs(simulated[:, j:] - simulated[:, :-j])).mean(axis=0))**2)
                         for j in lag]) if lag else np.nan
    peak = np.mean(future_hours[simulated.argmax(axis=1)])
    simulated_corr, observed_corr = np.nan, np.nan
    if raw is not None and len(raw) >= 4:
        observed_error = observed - raw
        simulated_error = simulated - raw
        a, b = simulated_error[:, :-1].ravel(), simulated_error[:, 1:].ravel()
        if a.std() > 0 and b.std() > 0:
            simulated_corr = np.corrcoef(a, b)[0, 1]
        a, b = observed_error[:-1], observed_error[1:]
        if a.std() > 0 and b.std() > 0:
            observed_corr = np.corrcoef(a, b)[0, 1]
    return dict(hourly_mae=mae.mean(), hourly_crps=crps.mean(), energy=energy, variogram=variogram,
                peak_lead=peak, future_peak_error=abs(peak - proxy_peak_at) if proxy_peak_at > issue_hour else np.nan,
                simulated_lag1_error_corr=simulated_corr, observed_lag1_error_corr=observed_corr)


def run_trajectories(study, lake):
    ids, raw, actual, future, current = read_paths(study, lake)
    x = study.x.iloc[ids].copy()
    rows = study.rows.iloc[ids]
    train = rows.phase.eq("head").to_numpy()
    evaluation = rows.phase.isin(["selection", "test"]).to_numpy()
    if train.sum() < 100 or rows.loc[evaluation, "day"].nunique() < 60:
        raise ValueError("Insufficient common-support dates for coherent trajectories")
    residual = np.where(future, actual - raw, np.nan)
    labels = rows.actual.to_numpy()
    gap = np.maximum(labels[train] - np.nanmax(actual[train], axis=1), 0).clip(0, 5)
    start = perf_counter()
    library = PathLibrary.fit(x.loc[train], residual[train], future[train], rows.regime.loc[train], current[train], gap)
    seconds_fit = perf_counter() - start
    values = library.scaler.transform(x)
    bounds = rows.loc[:, list(HIGH_COLUMNS[1:3])].to_numpy()
    nominal = rows.observed_extreme.to_numpy()
    proxy_lead = ((rows.observed_peak_at - rows.issue_at).dt.total_seconds() / 3600).to_numpy()
    evaluation_ids = np.flatnonzero(evaluation)
    cases = []
    for mode in ("resample", "copula_pooled", "copula_hour", "copula_shrink", "copula_regime",
                 "state_space", "autoregressive"):
        start = perf_counter()
        masses = {count: [] for count in SAMPLES}
        scores = []
        invalid = 0
        for i in evaluation_ids:
            rng = np.random.default_rng(19 + int(ids[i]))
            horizon = future[i]
            n = int(horizon.sum())
            sequence = library.residual_draws(values[i], n, rows.regime.iat[i], current[i], mode, rng, max(SAMPLES))
            if not np.isfinite(sequence).all():
                invalid += 1
                raise ValueError(f"Nonfinite simulated path for {mode}, issue ID {ids[i]}")
            sim = sequence + raw[i, horizon]
            floor = np.where(np.isfinite(bounds[i]), bounds[i], nominal[i])
            floor = rng.choice(floor, len(sim))
            peak = sim.max(axis=1) + rng.choice(library.gap, len(sim))
            # The hour-by-hour path preserves the observed state. A small
            # explicit station-to-official discrepancy channel is scored separately.
            maximum = np.where(rng.random(len(sim)) < .025, peak, np.maximum(peak, floor))
            for count in SAMPLES:
                masses[count].append(study.settlement.from_draws(maximum[None, :count])[0])
            scores.append(path_scores(sim[:1000], actual[i, horizon], np.arange(1, n + 1), proxy_lead[i], 0,
                                      raw[i, horizon]))
            if (len(scores) - 1) % 95 == 0:
                cases.append(dict(day=rows.day.iat[i], issue_at=rows.issue_at.iat[i], model=mode,
                                  raw=raw[i, horizon].tolist(), observed=actual[i, horizon].tolist(),
                                  trajectories=sim[:20].astype("float32").tolist()))
        kept = ids[evaluation]
        elapsed = perf_counter() - start
        name = f"trajectory_{mode}"
        study.save(name, "Stochastic trajectory", np.stack(masses[1000]), ids=kept, model=library,
                   scope="trajectory", started=seconds_fit, inference=elapsed,
                   parameters={"simulations": 1000, "verification": "hourly station, same sampled issues",
                               "stability_errors": invalid})
        for count in (100, 500, 5000):
            study.save(f"{name}_{count}", "Trajectory convergence", np.stack(masses[count]), ids=kept,
                       scope="trajectory_sensitivity", parameters={"simulations": count})
        table = pd.concat([rows.iloc[evaluation_ids][KEY + ["phase"]].reset_index(drop=True), pd.DataFrame(scores)], axis=1)
        write(study.output, name + "_path_scores", table)
    write(study.output, "trajectory_cases", pd.DataFrame(cases))
