"""A direct weather backbone trained against official temperatures and listed buckets."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import softplus

from ..temperature import HIGH_COLUMNS
from .features import WEATHER
from .probability import integer_support

HRRR_PATH = "nwp__hrrr__KNYC_remain_"
WEATHER_FIELDS = (*WEATHER["running_high"], *WEATHER["intraday"], *WEATHER["mesonet"], *WEATHER["rounding"],
                  "previous_cli", "KNYC__dewpoint_f", "KNYC__temp_change_180", "KNYC__pressure_change_60",
                  "warming_history_median", "warming_history_no_exceed", "raw_hrrr",
                  *(HRRR_PATH + name for name in ("temperature_high", "temperature_peak_hours", "rise_from_latest",
                     "cloud_cover_01", "cloud_cover_04", "shortwave_radiation_mean", "wind_u_10m_change",
                     "wind_v_10m_change", "surface_pressure_change")))


def weather_inputs(rows):
    """Build weather predictors from an allowlist; listing data is never an input."""
    values = rows.loc[:, WEATHER_FIELDS].copy()
    hours = rows.issue_at.dt.tz_convert("America/New_York").dt.hour.to_numpy()
    values["hour_sin"] = np.sin(hours * np.pi / 12)
    values["hour_cos"] = np.cos(hours * np.pi / 12)
    neighbors = rows[[key for key in rows if key.endswith("__temp_f") and key != "KNYC__temp_f"]]
    values["regional_sd"] = neighbors.std(axis=1)
    values["regional_delta"] = neighbors.mean(axis=1) - rows["KNYC__temp_f"]
    high = rows.observed_extreme.fillna(rows["KNYC__temp_f"])
    remaining = rows[HRRR_PATH + "temperature_high"].where(rows.minutes_left.gt(0))
    anchor = np.fmax(high, remaining).fillna(rows.raw_hrrr)
    if not np.isfinite(anchor).all():
        raise ValueError("A weather temperature anchor is required for every issue")
    high = high.fillna(anchor)
    values["anchor_upside"] = anchor - high
    physical = pd.DataFrame({"high": high, "anchor": anchor, "low_evidence": rows[HIGH_COLUMNS[1]],
                             "high_evidence": rows[HIGH_COLUMNS[2]]}, index=rows.index)
    return values, physical.to_numpy(dtype="float32", copy=True)


@dataclass
class WeatherScale:
    fields: tuple
    center: np.ndarray
    spread: np.ndarray

    @classmethod
    def fit(cls, values):
        values = values.replace([np.inf, -np.inf], np.nan)
        fields = values.columns[values.nunique().gt(1)]
        center = values.loc[:, fields].mean().to_numpy()
        spread = values.loc[:, fields].std(ddof=0).to_numpy().clip(.05)
        return cls(tuple(fields), center, spread)

    def transform(self, values):
        array = values.loc[:, self.fields].to_numpy(dtype="float32", na_value=np.nan)
        finite = np.isfinite(array)
        scaled = np.where(finite, (array - self.center) / self.spread, 0.).clip(-8, 8)
        return np.concatenate((scaled, ~finite), axis=1).astype("float32")


class WeatherDistribution(nn.Module):
    """Three continuous components and an optional ASOS-cell component on the official grid."""

    def __init__(self, width, grid):
        super().__init__()
        grid = integer_support(grid)
        self.net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Dropout(.08),
                                 nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 10))
        self.register_buffer("cells", torch.as_tensor(grid[:-1], dtype=torch.float32))
        self.register_buffer("initial_scale", torch.tensor([-.35, 1., 2.8]))
        self.register_buffer("initial_mix", torch.log(torch.tensor([.25, .5, .15, .10])))
        nn.init.normal_(self.net[-1].weight, std=.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, physical):
        out = self.net(x)
        high, anchor, low_cell, high_cell = physical.unbind(dim=1)
        centers = torch.stack((high, anchor, anchor), dim=1) + 12 * torch.tanh(out[:, :3] / 8)
        scales = .15 + softplus(out[:, 3:6].clamp(-9, 12) + self.initial_scale)
        cdf = ((self.cells + .5 - centers[..., None]) / scales[..., None]).sigmoid()
        has_evidence = torch.isfinite(low_cell) & torch.isfinite(high_cell) & (low_cell <= high_cell)
        atoms = .5 * (self.cells >= low_cell[:, None]).to(cdf.dtype)
        atoms += .5 * (self.cells >= high_cell[:, None]).to(cdf.dtype)
        logits = out[:, 6:] + self.initial_mix
        mix = torch.cat((logits[:, :3], logits[:, 3:].masked_fill(~has_evidence[:, None], -torch.inf)), dim=1)
        curve = (torch.cat((cdf, atoms[:, None]), dim=1) * mix.softmax(dim=1)[..., None]).sum(dim=1)
        return torch.cat((curve, torch.ones_like(curve[:, :1])), dim=1)


def cdf_losses(cdf, threshold_truth, cuts, truth):
    """Integer-grid CRPS and Brier summed over the active contract partition, per issue."""
    crps = (cdf[:, :-1] - threshold_truth).square().sum(dim=1)
    boundaries = cdf.gather(1, cuts)
    mass = torch.diff(boundaries, dim=1, prepend=torch.zeros_like(boundaries[:, :1]))
    brier = (mass - truth).square().sum(dim=1)
    return crps, brier


def daily_weights(days):
    counts = pd.Series(days).map(pd.Series(days).value_counts()).to_numpy()
    weights = 1. / counts
    return weights / weights.mean()


def loss_scales(actual, physical, grid, cuts, truth, weight):
    """Scale both objectives using the same fold-local deterministic weather forecast."""
    reference = np.floor(physical[:, 1] + .5).clip(grid[0], grid[-1])
    crps = np.abs(reference - actual)
    cutpoints = grid[cuts]
    bucket = np.argmax(reference[:, None] <= cutpoints, axis=1)
    brier = 2. * (truth[np.arange(len(actual)), bucket] != 1.)
    return max(np.average(crps, weights=weight), .1), max(np.average(brier, weights=weight), .1)


@dataclass
class WeatherEnsemble:
    grid: np.ndarray
    scale: WeatherScale
    members: list
    bucket_weight: float
    normalization: tuple

    def predict(self, rows):
        values, physical = weather_inputs(rows)
        x = torch.from_numpy(self.scale.transform(values))
        physical = torch.from_numpy(physical)
        pmf = np.zeros((len(rows), len(self.grid)), dtype=float)
        with torch.inference_mode():
            model = WeatherDistribution(x.shape[1], self.grid).eval()
            for state in self.members:
                model.load_state_dict(state)
                for start in range(0, len(rows), 1024):
                    batch = slice(start, start + 1024)
                    cdf = model(x[batch], physical[batch]).numpy()
                    pmf[batch] += np.diff(cdf.astype(float), axis=1, prepend=0.)
        if not np.isfinite(pmf).all() or (pmf < -1e-6).any():
            raise ValueError("Direct weather backbone produced an invalid settlement distribution")
        pmf = pmf.clip(0)
        return pmf / pmf.sum(axis=1, keepdims=True)


def train_weather(rows, grid, cuts, bucket_truth, *, bucket_weight, seeds, epochs):
    """Fit from weather features and labeled partitions. Each loss uses the same training issues."""
    inputs, physical = weather_inputs(rows)
    scaler = WeatherScale.fit(inputs)
    weights = daily_weights(rows.day)
    actual = rows.actual.to_numpy(dtype=int)
    normalization = loss_scales(actual, physical, grid, cuts, bucket_truth, weights)
    targets = (actual[:, None] <= grid[None, :-1]).astype("float32")
    tensors = tuple(torch.as_tensor(array) for array in (
        scaler.transform(inputs), physical, targets, cuts, bucket_truth, weights.astype("float32")))
    states = []
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = WeatherDistribution(tensors[0].shape[1], grid)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.006)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.0004)
            for _ in range(epochs):
                for batch in torch.randperm(len(rows)).split(256):
                    x, anchors, threshold, boundaries, outcomes, weight = (tensor[batch] for tensor in tensors)
                    crps, brier = cdf_losses(model(x, anchors), threshold, boundaries, outcomes)
                    loss = ((1 - bucket_weight) * crps / normalization[0] +
                            bucket_weight * brier / normalization[1])
                    optimizer.zero_grad()
                    (loss * weight).mean().backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.)
                    optimizer.step()
                schedule.step()
            states.append(model.state_dict())
    return WeatherEnsemble(grid, scaler, states, bucket_weight, normalization)
