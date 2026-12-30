"""Matched-issue scores and date-block inference for ordinal settlement forecasts."""

import numpy as np
import pandas as pd
from scipy.special import entr

from ..forecast.extended_metrics import KEY, block_indices, interval
from .heads import BucketTarget
from .probability import survival

METRICS = ("crps", "bucket_brier", "rps", "threshold_brier", "bucket_log_loss", "settlement_log_loss",
           "mae", "entropy", "bucket_ece", "threshold_ece", "bias", "spread", "near_boundary_mass")


class ContractPanel:
    def __init__(self, grid, market_inputs):
        self.grid = grid
        self.listed, self.listings, self.group, self.winner, self.market, self.audit, self.quotes = market_inputs
        self.complete = self.listed & self.audit.complete.to_numpy()
        width = self.market.shape[1]
        n = len(self.listed)
        self.cuts = np.full((n, width), len(grid) - 1, dtype=np.int64)
        self.truth = np.zeros((n, width), dtype="float32")
        self.present = np.arange(width) < self.audit.n_contracts.to_numpy()[:, None]
        self.truth[self.listed, self.winner[self.listed]] = 1.
        self.lower = np.full((n, width), np.nan)
        self.upper = self.lower.copy()
        self.book = np.full((n, width, 2), np.nan)
        for group, (_, low, high, _, tickers) in enumerate(self.listings):
            ids = np.flatnonzero(self.listed & (self.group == group))
            self.lower[ids, :len(low)], self.upper[ids, :len(low)] = low, high
            self.cuts[ids, :len(high) - 1] = high[:-1].astype(int) - grid[0]
            lookup = pd.MultiIndex.from_frame(self.audit.iloc[ids][KEY].loc[
                self.audit.iloc[ids].index.repeat(len(tickers))].assign(ticker=np.tile(tickers, len(ids))))
            quotes = self.quotes.reindex(lookup)[["yes_bid_close", "yes_ask_close"]].to_numpy()
            self.book[ids, :len(tickers)] = quotes.reshape(len(ids), len(tickers), 2)

    def bucket_mass(self, mass, ids):
        cumulative = np.take_along_axis(mass.cumsum(axis=1), self.cuts[ids], axis=1)
        return np.diff(cumulative, axis=1, prepend=0.)

    def bucket_target(self, base, active):
        def locate(temperature_indices):
            return (temperature_indices[:, :, None] > self.cuts[:, None, :]).sum(axis=2).astype("int64")
        return BucketTarget(self.bucket_mass(base, slice(None)).astype("float32"), self.truth,
                            locate(active), locate(active + 1), self.listed)

    def reconstruct_market(self, prior=None):
        """Uniform interiors and geometric tails; a train-period climate prior is the sensitivity control."""
        grid = self.grid
        result = np.full((len(self.listed), len(grid)), np.nan)
        for group, (membership, low, high, _, _) in enumerate(self.listings):
            ids = np.flatnonzero(self.complete & (self.group == group))
            if not len(ids):
                continue
            weights = membership.astype(float)
            if prior is None:
                weights[:, 0] *= .65**np.maximum(high[0] - grid, 0)
                weights[:, -1] *= .65**np.maximum(grid - low[-1], 0)
            else:
                weights *= np.asarray(prior)[:, None]
            weights /= weights.sum(axis=0)
            result[ids] = self.market[ids, :len(low)] @ weights.T
        return result

    def market_features(self):
        bid, ask = self.book[..., 0], self.book[..., 1]
        keep = np.isfinite(bid) & np.isfinite(ask)
        count = keep.sum(axis=1)
        result = {}
        for name, val in (("mean_yes_bid", bid), ("mean_yes_ask", ask), ("mean_spread", ask - bid)):
            result[name] = np.divide(np.nansum(np.where(keep, val, np.nan), axis=1), count,
                                     out=np.full(len(count), np.nan), where=count > 0)
        result["quote_fraction"] = count / self.present.sum(axis=1).clip(1)
        return result


class ScorePanel:
    def __init__(self, rows, grid, contracts, seed):
        self.rows = rows
        self.grid = grid
        self.contracts = contracts
        self.actual = rows.actual.to_numpy(dtype=int)
        self.threshold_truth = self.actual[:, None] >= grid[1:]
        # An identical deterministic uniform draw for a given issue across models.
        self.pit_draw = np.random.default_rng(seed).random(len(rows))

    def primary(self, mass, ids):
        local = np.asarray(mass)
        crps = np.square(survival(local) - self.threshold_truth[ids]).sum(axis=1)
        bucket = self.contracts.bucket_mass(local, ids)
        brier = np.square(bucket - self.contracts.truth[ids]).sum(axis=1)
        return crps, np.where(self.contracts.listed[ids], brier, np.nan)

    def frame(self, pmf, ids, name, split, *, raw_curve=None):
        rows = self.rows.iloc[ids][KEY].copy()
        actual = self.actual[ids]
        curves = survival(pmf) if raw_curve is None else raw_curve
        threshold_error = np.square(curves - self.threshold_truth[ids])
        crps = threshold_error.sum(axis=1)
        buckets = self.contracts.bucket_mass(pmf, ids)
        observed_probability = (buckets * self.contracts.truth[ids]).sum(axis=1)
        bucket_rps = np.square(np.cumsum(buckets - self.contracts.truth[ids], axis=1))
        paired = self.contracts.listed[ids] & np.isfinite(pmf).all(axis=1)
        valid_rows = np.isfinite(pmf).all(axis=1) & (pmf >= -1e-8).all(axis=1)
        valid_pmf = np.where(valid_rows[:, None], pmf, np.nan)
        cdf = valid_pmf.cumsum(axis=1)
        idx = actual - self.grid[0]
        row = np.arange(len(actual))
        mass_at_actual = valid_pmf[row, idx]
        median = self.grid[(cdf < .5).sum(axis=1).clip(max=len(self.grid) - 1)]
        center = valid_pmf @ self.grid
        spread = np.sqrt(np.sum(valid_pmf * (self.grid - center[:, None])**2, axis=1))
        cuts = np.where(np.isfinite(self.contracts.upper[ids]), self.contracts.upper[ids] + .5, np.inf)
        forecast_distance = np.abs(center[:, None] - cuts).min(axis=1)
        actual_distance = np.abs(actual[:, None] - cuts).min(axis=1)
        near = (np.abs(self.grid[None, :, None] - cuts[:, None, :]) <= 1.).any(axis=2)
        rows["model"], rows["split"] = name, split
        rows["crps"], rows["threshold_brier"] = crps, threshold_error.mean(axis=1)
        rows["bucket_brier"] = np.where(paired, np.square(buckets - self.contracts.truth[ids]).sum(axis=1), np.nan)
        rows["rps"] = np.where(paired, bucket_rps.sum(axis=1) / (self.contracts.present[ids].sum(axis=1) - 1).clip(1),
                               np.nan)
        rows["bucket_log_loss"] = np.where(paired & valid_rows, -np.log(observed_probability.clip(1e-12, 1)), np.nan)
        rows["settlement_log_loss"] = -np.log(mass_at_actual.clip(1e-12))
        rows["mae"] = np.where(valid_rows, abs(median - actual), np.nan)
        rows["entropy"] = entr(valid_pmf.clip(0)).sum(axis=1)
        rows["pit"] = (cdf[row, idx] - (1 - self.pit_draw[ids]) * mass_at_actual).clip(0, 1)
        rows["bias"], rows["spread"] = center - actual, spread
        rows["forecast_boundary_distance"] = np.where(paired, forecast_distance, np.nan)
        rows["actual_boundary_distance"] = np.where(paired, actual_distance, np.nan)
        rows["near_boundary_mass"] = np.where(paired, (valid_pmf * near).sum(axis=1), np.nan)
        rows["bucket_ece"], rows["threshold_ece"] = np.nan, np.nan
        rows["market_complete"] = self.contracts.complete[ids]
        return rows

    def joint_objective(self, base, ids):
        crps, brier = self.primary(base, ids)
        crps_scale, brier_scale = max(np.mean(crps), .05), max(np.nanmean(brier), .05)

        def loss(candidate):
            crps_new, brier_new = self.primary(candidate, ids)
            return np.nanmean(brier_new) / brier_scale + np.mean(crps_new) / crps_scale

        return loss


def reliability(probability, outcome, *, nbins=10):
    p, y = np.asarray(probability).ravel(), np.asarray(outcome).ravel()
    valid = np.isfinite(p) & (p >= -1e-6) & (p <= 1 + 1e-6) & np.isfinite(y)
    p, y = p[valid].clip(0, 1), y[valid]
    bins = (p * nbins).astype(int).clip(max=nbins - 1)
    raw = pd.DataFrame({"bin": bins, "probability": p, "observed": y, "brier": (p - y)**2})
    summary = raw.groupby("bin").agg(count=("observed", "size"), probability=("probability", "mean"),
                                     observed=("observed", "mean"), brier=("brier", "mean")).reset_index()
    if summary.empty:
        return summary, {}
    weight = summary["count"] / len(raw)
    mean = y.mean()
    reliability_ = (weight * (summary.probability - summary.observed)**2).sum()
    resolution = (weight * (summary.observed - mean)**2).sum()
    uncertainty = mean * (1 - mean)
    return summary, {"ece": (weight * (summary.probability - summary.observed).abs()).sum(),
                     "reliability": reliability_, "resolution": resolution, "uncertainty": uncertainty,
                     "binning_residual": raw.brier.mean() - reliability_ + resolution - uncertainty}


def summarize(scores, by=("model", "split")):
    columns = list(by)
    counts = scores.groupby(columns, observed=True).agg(issues=("day", "size"), dates=("day", "nunique"))
    daily = scores.groupby([*columns, "day"], observed=True)[list(METRICS)].mean()
    return daily.groupby(columns, observed=True).mean().join(counts).reset_index()


def pareto(summary):
    pairs = summary[["crps", "bucket_brier"]].to_numpy()
    dominates = (pairs[:, None] <= pairs[None, :]).all(axis=-1) & (pairs[:, None] < pairs[None, :]).any(axis=-1)
    return np.isfinite(pairs).all(axis=1) & ~dominates.any(axis=0)


def paired_intervals(scores, comparisons, settings):
    out = []
    for reference, model in comparisons:
        columns = ["crps", "bucket_brier", "threshold_brier"]
        base = scores.loc[scores.model.eq(reference), [*KEY, *columns]].set_index(KEY)
        candidate = scores.loc[scores.model.eq(model), [*KEY, *columns]].set_index(KEY)
        shared = candidate.index.intersection(base.index)
        if shared.empty:
            continue
        delta = (candidate.loc[shared] - base.loc[shared]).groupby("day").mean()
        days = delta.index.to_numpy()
        draws = block_indices(days, settings)
        for column in columns:
            lo, hi = interval(delta[column], days, draws)
            out.append(dict(reference=reference, model=model, metric=column, delta=delta[column].mean(),
                            lower_95=lo, upper_95=hi, dates=len(days), issues=len(shared)))
    return pd.DataFrame(out)
