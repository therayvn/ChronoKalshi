"""Chronological evaluation, conditional surfaces, and day-block inference."""

from functools import lru_cache

import numpy as np
import pandas as pd

from .models import REGIMES, correlation, regimes
from .sample import FACTOR_NAMES, outer, terminal_cov


def walk_forward(days, first_test, end, fold_days=60, embargo_days=1):
    first, stop = map(pd.Timestamp, (first_test, end))
    for start in pd.date_range(first, stop, freq=f"{fold_days}D"):
        last = min(stop, start + pd.Timedelta(days=fold_days - 1))
        cutoff = start - pd.Timedelta(days=embargo_days + 1)
        yield days <= cutoff.strftime("%Y-%m-%d"), (
            (days >= start.strftime("%Y-%m-%d")) & (days <= last.strftime("%Y-%m-%d"))
        ), (cutoff.date().isoformat(), start.date().isoformat(), last.date().isoformat())


def signs(values, threshold=.10):
    return np.where(np.isfinite(values), np.sign(values) * (np.abs(values) >= threshold), np.nan)


def evaluate_predictions(sample, predictions, horizon):
    rows, signs_rows, hedges = [], [], []
    f = sample.features.reset_index(drop=True)
    target = outer(sample.move)
    raw = outer(sample.raw_move)
    pair = np.triu_indices(sample.p.shape[1], k=1)
    index = np.arange(len(f))
    anchor = sample.p.argmax(axis=1)
    neighbors = np.abs(np.arange(sample.p.shape[1]) - anchor[:, None]) == 1
    hedge = np.where(neighbors, sample.p, -1).argmax(axis=1)
    for name, forecast in predictions.items():
        keep = np.isfinite(target[:, 0, 0]) & np.isfinite(forecast[:, 0, 0])
        if not keep.any():
            continue
        loss = ((forecast - target)**2).mean(axis=(1, 2))
        trace = np.trace(forecast, axis1=1, axis2=2)
        realized_trace = np.trace(target, axis1=1, axis2=2)
        diag = np.diagonal(forecast, axis1=1, axis2=2)
        raw_error = (forecast[:, pair[0], pair[1]] - raw[:, pair[0], pair[1]])**2
        raw_counts = np.isfinite(raw_error).sum(axis=1)
        errors = pd.DataFrame(dict(day=f.day, loss=loss, predicted=trace / sample.p.shape[1],
                                   realized=realized_trace / sample.p.shape[1],
                                   raw_loss_sum=np.nansum(raw_error, axis=1), raw_pairs=raw_counts,
                                   bucket_variance_loss=((diag - sample.move**2)**2).mean(axis=1)))
        daily = errors.loc[keep].groupby("day")
        result = daily.mean().assign(n=daily.size()).reset_index()
        rows.append(result.assign(horizon=horizon, model=name))

        # Pool forecasts and realized quadratic covariation within same-day clock blocks.
        for (day, band), indices in f.loc[keep].groupby(["day", "time_band"]).indices.items():
            group = np.flatnonzero(keep)[indices]
            if len(group) < 4:
                continue
            estimated = correlation(forecast[group].mean(axis=0))[pair]
            observed = correlation(target[group].mean(axis=0))[pair]
            actual, fitted = signs(observed), signs(estimated)
            valid = np.isfinite(actual + fitted)
            if valid.any():
                counts = {f"actual_{label}": int((actual[valid] == sign).sum())
                          for sign, label in [(-1, "negative"), (0, "flat"), (1, "positive")]}
                correct = {f"correct_{label}": int(((actual[valid] == sign) & (fitted[valid] == sign)).sum())
                           for sign, label in [(-1, "negative"), (0, "flat"), (1, "positive")]}
                signs_rows.append(dict(day=day, band=band, horizon=horizon, model=name,
                                       correct=int((actual[valid] == fitted[valid]).sum()), pairs=int(valid.sum()),
                                       **counts, **correct))

        hedge_var = forecast[index, hedge, hedge]
        ratio = (forecast[index, anchor, hedge] / hedge_var.clip(1e-6)).clip(-2, 2)
        move_held = sample.move[index, anchor]
        move_hedge = sample.move[index, hedge]
        variance = forecast[index, anchor, anchor] - 2 * ratio * forecast[index, anchor, hedge] + ratio**2 * hedge_var
        hedge_rows = pd.DataFrame(dict(day=f.day, hour=f.hour, regime=np.asarray(REGIMES)[regimes(sample)],
                                       unhedged=move_held**2, hedged=(move_held - ratio * move_hedge)**2,
                                       predicted=variance.clip(0), abs_ratio=np.abs(ratio)))
        hedges.append(hedge_rows.loc[keep].groupby(["day", "regime"], as_index=False).mean()
                      .assign(model=name, horizon=horizon))
    return map(pd.DataFrame, (pd.concat(rows, ignore_index=True), signs_rows, pd.concat(hedges, ignore_index=True)))


def daily_covariances(sample, predictions, horizon):
    f = sample.features.reset_index(drop=True)
    target = outer(sample.move)
    eligible = np.isfinite(sample.move).all(axis=1)
    raw = sample.midpoint_move
    before = terminal_cov(sample.p)
    gap = before - terminal_cov(sample.future)
    rows = []
    for (day, time_band), subset in f.groupby(["day", "time_band"]).indices.items():
        usable = subset[eligible[subset]]
        if len(usable) < 4:
            continue
        realized = target[usable].mean(axis=0)
        forecasts = {name: predictions[name][usable].mean(axis=0) for name in ("EWMA", "Factors", "Factors only")}
        models = {"Realized": realized, "Terminal": before[usable].mean(axis=0),
                  "Uncertainty reduction": gap[usable].mean(axis=0), **forecasts}
        mids = raw[usable]
        count = np.isfinite(outer(mids)).sum(axis=0)
        mid_cov = np.divide(np.nansum(outer(mids), axis=0), count,
                            out=np.full(realized.shape, np.nan), where=count > 0)
        mid_squares = np.where(np.isfinite(mids[:, None, :]), mids[:, :, None]**2, np.nan)
        mid_var = np.divide(np.nansum(mid_squares, axis=0), count,
                            out=np.full(realized.shape, np.nan), where=count > 0)
        mid_corr = mid_cov / np.sqrt(mid_var * mid_var.T).clip(1e-15)
        for name, matrix in models.items():
            rho = correlation(matrix) if name != "Uncertainty reduction" else np.full_like(matrix, np.nan)
            for i, j in np.ndindex(matrix.shape):
                rows.append((day, time_band, horizon, name, i, j, matrix[i, j], rho[i, j], len(usable)))
        for i, j in np.ndindex(mid_cov.shape):
            if count[i, j] >= 4 and mid_var[i, j] > 0 and mid_var[j, i] > 0:
                rows.append((day, time_band, horizon, "Quote midpoints", i, j,
                             mid_cov[i, j], mid_corr[i, j], count[i, j]))
    return pd.DataFrame(rows, columns=["day", "band", "horizon", "series", "i", "j", "cov", "rho", "n"])


def conditional_surface(sample, horizon, forecast):
    f = sample.features.reset_index(drop=True)
    valid = np.isfinite(sample.move).all(axis=1)
    f = f.loc[valid]
    move = sample.move[valid]
    forecast = forecast[valid]
    z = sample.coordinates[valid]
    n = move.shape[1]
    put_tail = np.tile(np.r_[-1, np.zeros(n - 2), 1], len(f))
    clock = np.floor(f.close_minutes.to_numpy() / 180).astype(int)
    group = pd.DataFrame(dict(day=f.day, band=f.time_band, hours_to_close=clock * 3,
                              regime=np.asarray(REGIMES)[regimes(sample)[valid]],
                              uncertainty=pd.cut(f.sd, [-np.inf, 1, 2, np.inf], labels=["Low", "Medium", "High"]),
                              winner_concentration=pd.cut(f.winner_mass, [-1, .25, .65, 2],
                                                          labels=["Low", "Medium", "High"]),
                              observed_above_forecast=pd.cut(f.observed_gap, [-np.inf, -3, 0, np.inf],
                                                             labels=["Below by >3°F", "Within 3°F", "Above"]),
                              weather=pd.cut(f.heating, [-np.inf, 0, np.inf], labels=["Nonpositive", "Positive"]),
                              active=pd.cut(f.quote_coverage, [-1, .5, 2], labels=["Thin", "Quoted"]),
                              surprise=pd.cut(f.obs_surprise.abs(), [-1, 3, np.inf], labels=["Small", "Large"]),
                              release=f.nwp_release.map({0: "No recent release", 1: "Recent release"})))
    group = group.reset_index(drop=True)
    bucket = group.iloc[np.repeat(np.arange(len(f)), n)].reset_index(drop=True)
    bucket["tail"] = np.where(put_tail < 0, "Cold tail", np.where(put_tail > 0, "Warm tail", "Interior"))
    bucket["move2"] = move.ravel()**2
    bucket["predicted"] = np.diagonal(forecast, axis1=1, axis2=2).ravel()
    coordinate_names = ("Market z", "Wider-tail z", "From mode °F", "From observed high °F", "From Crazy 8 °F")
    for pos, name in enumerate(coordinate_names):
        points = z[:, :, pos].ravel()
        bucket[name] = np.round(np.clip(points, -4, 4) * 2) / 2 if pos < 2 else np.round(np.clip(points, -20, 20))
    vol = (bucket.melt(id_vars=["day", "hours_to_close", "tail", "move2", "predicted"], value_vars=coordinate_names,
                       var_name="coordinate", value_name="moneyness")
           .groupby(["day", "hours_to_close", "tail", "coordinate", "moneyness"], observed=True)
           .agg(realized=("move2", "mean"), predicted=("predicted", "mean"), n=("move2", "size"))
           .reset_index().assign(horizon=horizon))

    i, j = np.triu_indices(n, k=1)
    pairs = group.iloc[np.repeat(np.arange(len(f)), len(i))].reset_index(drop=True)
    pairs["zi"] = np.round(np.clip(z[:, i, 0], -4, 4).ravel())
    pairs["zj"] = np.round(np.clip(z[:, j, 0], -4, 4).ravel())
    pairs["separation"] = np.tile(j - i, len(f))
    pairs["cross"] = (move[:, i] * move[:, j]).ravel()
    pairs["square_i"] = (move[:, i]**2).ravel()
    pairs["square_j"] = (move[:, j]**2).ravel()
    pairs["projected_cross"] = forecast[:, i, j].ravel()
    pairs["projected_i"] = forecast[:, i, i].ravel()
    pairs["projected_j"] = forecast[:, j, j].ravel()
    values = ["cross", "square_i", "square_j", "projected_cross", "projected_i", "projected_j"]
    pair_surface = (pairs.groupby(["day", "hours_to_close", "zi", "zj"], observed=True)[values]
                    .mean().reset_index().assign(horizon=horizon))
    driver_rows = []
    for name in ("regime", "uncertainty", "winner_concentration", "observed_above_forecast", "weather",
                 "active", "surprise", "release"):
        grouped = pairs.groupby(["day", name, "separation"], observed=True)
        driver_rows.append(grouped[values].mean().assign(n=grouped.size()).reset_index()
                           .rename(columns={name: "state"}).assign(driver=name, horizon=horizon))
    greeks = pd.DataFrame(sample.exposure[valid].reshape(-1, len(FACTOR_NAMES)), columns=FACTOR_NAMES)
    greeks["day"] = bucket.day
    greeks["moneyness"] = bucket["Market z"]
    greeks["tail"] = bucket["tail"]
    greeks = greeks.groupby(["day", "moneyness", "tail"], as_index=False).mean().assign(horizon=horizon)
    return vol, pair_surface, pd.concat(driver_rows, ignore_index=True), greeks


def holm(values):
    p = np.asarray(values, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    result = np.full(len(p), np.nan)
    result[order] = np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)).clip(0, 1)
    return result


@lru_cache(maxsize=6)
def block_indices(n, draws, block, seed):
    rng = np.random.default_rng(seed)
    start = rng.integers(0, n, (draws, (n + block - 1) // block, 1), dtype=np.int32)
    return ((start + np.arange(block, dtype=np.int32)) % n).reshape(draws, -1)[:, :n]


def block_interval(values, *, draws=9999, block=7, seed=42):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2 or np.isfinite(values).sum() < 2:
        return np.nan, np.nan, np.nan
    boot = values[block_indices(n, draws, block, seed)]
    count = np.isfinite(boot).sum(axis=1)
    usable = count > 0
    means = np.nansum(boot, axis=1)[usable] / count[usable]
    lo, hi = np.quantile(means, [.025, .975])
    p = min(1., (1 + (np.abs(means - np.nanmean(values)) >= abs(np.nanmean(values))).sum()) / (len(means) + 1))
    return lo, hi, p
