"""Coordinates, distribution sensitivities, and aligned horizon samples."""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from .data import endpoint_moves, forward, lagged, weather_at

MARKET = ["hour", "close_minutes", "expected_minutes", "mean", "sd", "skew", "entropy",
          "tail", "maximum", "coverage", "spread", "volume", "shape_gap", "past_rms",
          "past_location", "past_scale"]
FUNDAMENTALS = ["observed", "observed_gap", "obs_surprise", "heating", "cloud",
                "nwp_remaining", "nwp_revision", "nwp_release", "nwp_disagreement"]
CRAZY8 = ["c8_mean_gap", "c8_sd_gap", "c8_revision", "c8_distance"]
FACTOR_NAMES = ["Location", "Scale", "Skew", "Tail"]


def moments(p, center):
    mean = np.sum(p * center, axis=-1)
    deviation = center - mean[:, None]
    sd = np.sqrt(np.sum(p * deviation**2, axis=-1))
    z = np.divide(deviation, sd[:, None], out=np.zeros_like(deviation), where=sd[:, None] > 1e-3)
    skew = np.sum(p * z**3, axis=-1)
    entropy = -np.sum(p * np.log(np.maximum(p, 1e-15)), axis=-1)
    return mean, sd, skew, entropy, z


def terminal_cov(p):
    return np.eye(p.shape[-1]) * p[..., None] - outer(p)


def outer(x):
    return x[..., :, None] * x[..., None, :]


def sensitivities(p, z, tail):
    # Columns are local exponential tilts. A small common floor stabilizes rare-bucket fits.
    z = np.clip(z, -5, 5)
    scores = np.stack([z, z**2, z**3 - 3 * z, np.broadcast_to(tail, z.shape)], axis=-1)
    centered = scores - (p[:, :, None] * scores).sum(axis=1, keepdims=True)
    scale = np.sqrt((p[:, :, None] * centered**2).sum(axis=1, keepdims=True)).clip(.1)
    return p[:, :, None] * centered / scale


def factor_changes(move, exposure):
    cross = exposure.transpose(0, 2, 1)
    shock = np.linalg.solve(cross @ exposure + 1e-3 * np.eye(exposure.shape[-1]),
                            (cross @ move[..., None]))[..., 0]
    residual = move - (exposure @ shock[..., None])[..., 0]
    return shock, residual


def mean_available(x):
    count = np.isfinite(x).sum(axis=1)
    return np.divide(np.nansum(x, axis=1), count, out=np.full(len(x), np.nan), where=count > 0)


def median_available(frame, pattern):
    values = frame.filter(regex=pattern).to_numpy(dtype=float)
    return np.ma.median(np.ma.masked_invalid(values), axis=1).filled(np.nan)


@dataclass
class Sample:
    features: pd.DataFrame
    p: np.ndarray
    future: np.ndarray
    move: np.ndarray
    midpoint_move: np.ndarray
    raw_move: np.ndarray
    past: np.ndarray
    past_raw: np.ndarray
    past_log: np.ndarray
    exposure: np.ndarray
    residual: np.ndarray
    coordinates: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    quote: np.ndarray
    arrival_bid: np.ndarray
    arrival_ask: np.ndarray
    arrival_quote: np.ndarray
    exit_bid: np.ndarray
    exit_ask: np.ndarray
    exit_quote: np.ndarray
    win: np.ndarray

    def subset(self, mask):
        return Sample(*[getattr(self, field.name)[mask] for field in fields(self)])

    @classmethod
    def combine(cls, blocks):
        blocks = list(blocks)
        return cls(pd.concat([block.features for block in blocks], ignore_index=True),
                   *[np.concatenate([getattr(block, col.name) for block in blocks])
                     for col in fields(cls)[1:]])


def day_sample(path, weather_path, horizon, *, stride=15, latency=1, min_coverage=2/3):
    panel = pd.read_parquet(path)
    n = panel.bucket.nunique()
    clock = pd.DatetimeIndex(panel.decision_at.iloc[::n])
    indices = np.flatnonzero((clock.minute % stride == 0)
                             & (np.arange(len(clock)) + horizon + latency < len(clock)))

    def matrix(name):
        return panel[name].to_numpy().reshape(-1, n)

    def scalar(name):
        return matrix(name)[:, 0]

    p = matrix("probability").astype(float)
    p /= p.sum(axis=1, keepdims=True)
    reference, midpoint, stamps = map(matrix, ("reference", "midpoint", "reference_ns"))
    coverage = np.isfinite(reference).mean(axis=1)
    move, midpoint_move, raw_move = endpoint_moves(p, reference, midpoint, stamps, horizon,
                                                   min_coverage=min_coverage)
    bid, ask, quote = map(matrix, ("exec_bid", "exec_ask", "quote_ns"))
    # Histories end at or before the decision clock, even when the target horizon exceeds stride.
    past = np.stack([lagged(move, j * horizon) for j in range(1, 13)], axis=1)
    past_raw = np.stack([lagged(raw_move, j * horizon) for j in range(1, 13)], axis=1)
    logp = np.log(p.clip(.005))
    logp -= logp.mean(axis=1, keepdims=True)
    log_move = np.where(np.isfinite(move), forward(logp, horizon) - logp, np.nan)
    past_log = np.stack([lagged(log_move, j * horizon) for j in range(1, 13)], axis=1)
    center = matrix("bucket_center")[0].astype(float)
    tail = matrix("bucket_lower_tail")[0] | matrix("bucket_upper_tail")[0]
    mean, sd, skew, entropy, z = moments(p, center)
    wide_center = center + np.where(matrix("bucket_lower_tail")[0], -2., 0.)
    wide_center += np.where(matrix("bucket_upper_tail")[0], 2., 0.)
    _, _, _, _, wide_z = moments(p, wide_center)
    exposure = sensitivities(p, z, tail)
    move_30, _, _ = endpoint_moves(p, reference, midpoint, stamps, 30, min_coverage)
    _, residual = factor_changes(np.nan_to_num(lagged(move_30, 30)), exposure)

    weather = weather_at(weather_path, clock)
    legacy_high = weather[["wx_KNYC_minute_max_so_far", "wx_KNYC_metar_max_so_far"]].max(axis=1)
    observed = weather.running_high_nominal_f.combine_first(legacy_high).to_numpy()
    observed_temp = weather.wx_KNYC_minute_temp_f.fillna(weather.wx_KNYC_metar_temp_f).to_numpy()
    remaining = median_available(weather, "nwp_.*_remaining_max$")
    nwp_now = median_available(weather, "nwp_.*_temp_now$")
    run_revision = median_available(weather, "nwp_.*_run_revision$")
    ages = weather.filter(regex="nwp_.*_release_age$").to_numpy()
    release = np.where(np.isfinite(ages).any(axis=1), (ages <= .5).any(axis=1), np.nan)
    crazy8 = matrix("crazy8")
    c8_mean, c8_sd, _, _, _ = moments(crazy8, center)
    modal = center[p.argmax(axis=1)]
    local = clock.tz_convert("America/New_York")
    hour = local.hour + local.minute / 60
    time_band = (hour // 3).astype(int)
    raw_distance = mean_available(np.abs(reference - p))
    prior_changes = lagged(move_30, 30)
    lag_mean = mean - lagged(mean, 30)
    lag_sd = sd - lagged(sd, 30)
    frame = pd.DataFrame(dict(
        day=path.stem, at=clock, hour=hour, time_band=time_band,
        close_minutes=scalar("scheduled_close_minutes"), expected_minutes=scalar("expected_settlement_minutes"),
        mean=mean, sd=sd,
        skew=skew, entropy=entropy, tail=p[:, tail].sum(axis=1), maximum=p.max(axis=1), coverage=coverage,
        spread=mean_available(matrix("raw_ask") - matrix("raw_bid") + np.where(np.isfinite(midpoint), 0, np.nan)),
        volume=np.log1p(np.nansum(matrix("volume_15"), axis=1)), shape_gap=raw_distance,
        past_rms=np.sqrt(mean_available(prior_changes**2)),
        past_location=lag_mean, past_scale=lag_sd, observed=observed, observed_gap=observed - mean,
        obs_surprise=observed_temp - nwp_now, heating=weather.wx_regime_heating.to_numpy(),
        cloud=weather.wx_KNYC_metar_cloud_fraction.to_numpy(), nwp_remaining=remaining,
        nwp_revision=run_revision, nwp_release=release, nwp_disagreement=weather.nwp_disagreement.to_numpy(),
        c8_mean_gap=c8_mean - mean, c8_sd_gap=c8_sd - sd, c8_revision=c8_mean - lagged(c8_mean, 30),
        c8_distance=np.abs(crazy8 - p).sum(axis=1), winner_mass=(p * matrix("win")).sum(axis=1),
        quote_coverage=np.isfinite(bid).mean(axis=1), compatible=scalar("quote_compatible"),
        valid_history=np.isfinite(prior_changes).all(axis=1),
    ))
    coordinates = np.stack([z, wide_z, center[None, :] - modal[:, None],
                            center[None, :] - observed[:, None], center[None, :] - c8_mean[:, None]], axis=-1)
    return Sample(frame.iloc[indices], p[indices], p[indices + horizon], move[indices],
                  midpoint_move[indices], raw_move[indices], past[indices], past_raw[indices],
                  past_log[indices], exposure[indices], residual[indices], coordinates[indices],
                  bid[indices], ask[indices], quote[indices],
                  bid[indices + latency], ask[indices + latency], quote[indices + latency],
                  bid[indices + latency + horizon], ask[indices + latency + horizon],
                  quote[indices + latency + horizon], matrix("win")[indices])
