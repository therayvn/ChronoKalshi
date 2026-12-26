"""GRU forecast interface and an optional station-graph encoder for later experiments."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import HORIZONS
from .models import Forecast, Q, columns, estimated_round_trip, matrix

AUX = ("markout", "volatility", "volume_15")


class StationGraph(nn.Module):
    """Input is (batch, time, station, feature); graph rows aggregate their neighbors."""

    def __init__(self, features, hidden):
        super().__init__()
        self.local = nn.Linear(2 * features, hidden)
        self.neighbor = nn.Linear(hidden, hidden, bias=False)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)

    def forward(self, station, adjacency, central_index=0):
        present = torch.isfinite(station)
        z = self.local(torch.cat((torch.nan_to_num(station), present.float()), dim=-1)).relu()
        observed = present.any(dim=-1).float()
        weights = adjacency * observed.unsqueeze(-2)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        mixed = (z + self.neighbor(weights @ z)).relu()
        return self.temporal(mixed[:, :, central_index])[1][-1]


class GRUNetwork(nn.Module):
    def __init__(self, features, hidden=32, spatial_encoder=None):
        super().__init__()
        self.encoder = nn.GRU(features, hidden, batch_first=True)
        self.spatial_encoder = spatial_encoder
        self.shared = nn.Sequential(nn.Linear(hidden * (3 if spatial_encoder else 2), hidden), nn.SiLU())
        self.settlement = nn.Linear(hidden, 1)
        self.dynamics = nn.Linear(hidden, len(HORIZONS) * 6)

    def forward(self, x, p, buckets, station=None, adjacency=None):
        batch, count, steps, fields = x.shape
        local = self.encoder(x.reshape(batch * count, steps, fields))[1][-1].reshape(batch, count, -1)
        pooled = (local * buckets[..., None]).sum(dim=1, keepdim=True) / buckets.sum(dim=1)[:, None, None]
        parts = [local, pooled.expand_as(local)]
        if self.spatial_encoder is not None:
            if station is None or adjacency is None:
                raise ValueError("The spatial encoder requires station histories and an adjacency matrix")
            spatial = self.spatial_encoder(station, adjacency)
            parts.append(spatial[:, None].expand_as(local))
        state = self.shared(torch.cat(parts, dim=-1))
        log_p = (self.settlement(state).squeeze(-1) + p.clamp_min(1e-6).log()).masked_fill(~buckets, -1e9)
        dynamics = self.dynamics(state).reshape(batch, count, len(HORIZONS), 6)
        mean = dynamics[..., 0].tanh() * .5
        median = dynamics[..., 1].tanh() * .5
        lower = (median - dynamics[..., 2].sigmoid() * .30).clamp(-1, 1)
        upper = (median + dynamics[..., 3].sigmoid() * .30).clamp(-1, 1)
        volatility = dynamics[..., 4].sigmoid() * .5
        log_volume = nn.functional.softplus(dynamics[..., 5])
        return log_p, mean, torch.stack((lower, median, upper), -1), volatility, log_volume


def input_fields(frame, variant="full"):
    fields = columns(frame, variant)
    # Keep native trajectories accessible via the dataset. The compact first model uses
    # a twelve-hour temperature path sampled every two hours plus the full-run summaries.
    return [f for f in fields if (
        not f.startswith("nwp_") or "_t_" not in f or f.rsplit("_", 1)[-1] in {"00", "02", "04", "06", "08", "10", "12"})
        and not f.endswith(("_mean", "_release_age")) or f in {"market_mean"}]


class Windows(Dataset):
    def __init__(self, blocks, fields, center, scale, steps, stride=1, labels=True):
        self.steps = steps
        self.blocks, self.index = [], []
        self.bucket_count = max(int(frame.bucket.max()) + 1 for frame in blocks)
        for frame in blocks:
            count = int(frame.bucket.max()) + 1
            x = matrix(frame, fields)
            valid = np.isfinite(x)
            x = np.clip((x - center) / scale, -12, 12)
            x = np.where(valid, x, 0)
            x = np.concatenate((x, valid), axis=-1).astype("float16").reshape(-1, count, 2 * len(fields))
            prob = frame.market_probability.to_numpy(dtype=np.float32).reshape(-1, count)
            win = frame.win.to_numpy(dtype=np.float32).reshape(prob.shape) if labels else np.zeros_like(prob)
            if labels:
                y = np.stack([matrix(frame, [f"{name}_{h}" for h in HORIZONS]) for name in AUX], axis=-1)
                y = y.reshape(*prob.shape, len(HORIZONS), len(AUX))
            else:
                y = np.zeros((*prob.shape, len(HORIZONS), len(AUX)), dtype=np.float32)
            self.index.extend((len(self.blocks), i) for i in range(0, len(x), stride))
            self.blocks.append((x, prob, win, y))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        block, i = self.index[index]
        x, p, win, y = self.blocks[block]
        count = p.shape[1]
        seq = x[max(0, i + 1 - self.steps):i + 1].transpose(1, 0, 2)
        result = np.zeros((self.bucket_count, self.steps, x.shape[-1]), dtype=np.float32)
        result[:count, -seq.shape[1]:] = seq
        target = np.full((self.bucket_count, len(HORIZONS), len(AUX)), np.nan, dtype=np.float32)
        target[:count] = y[i]
        probability = np.pad(p[i], (0, self.bucket_count - count))
        return result, probability, np.arange(self.bucket_count) < count, win[i].argmax(), target


def masked_mean(values, mask):
    return torch.where(mask, values, 0).sum() / mask.sum().clamp_min(1)


def loss_batch(output, win, target):
    log_p, mean, quantiles, vol, volume = output
    marks = torch.isfinite(target[..., 0])
    mark = target[..., 0].nan_to_num()
    error = mark[..., None] - quantiles
    levels = torch.tensor(Q, device=mean.device)
    pinball = torch.maximum(levels * error, (levels - 1) * error).mean(dim=-1)
    volume_error = (volume - target[..., 2].nan_to_num().clamp_min(0).log1p()).abs()
    return (nn.functional.cross_entropy(log_p, win) + 5 * masked_mean((mean - mark).abs(), marks)
            + 4 * masked_mean(pinball, marks)
            + masked_mean((vol - target[..., 1].nan_to_num()).abs(), torch.isfinite(target[..., 1]))
            + .05 * masked_mean(volume_error, torch.isfinite(target[..., 2])))


class GRU:
    def __init__(self, cfg, execution):
        self.cfg, self.execution = cfg, execution

    def fit(self, blocks, template=None):
        self.fields = input_fields(template if template is not None else blocks[0])
        sample = np.concatenate([matrix(f.iloc[::60], self.fields) for f in blocks], axis=0)
        present = np.isfinite(sample).any(axis=0)
        self.fields = list(np.asarray(self.fields)[present])
        self.center = np.nanmean(sample[:, present], axis=0)
        scale = np.nanstd(sample[:, present], axis=0)
        self.scale = np.where(scale > 1e-3, scale, 1)
        torch.manual_seed(self.cfg["seed"])
        torch.set_num_threads(self.cfg["threads"])
        self.network = GRUNetwork(2 * len(self.fields))
        data = Windows(blocks, self.fields, self.center, self.scale, self.cfg["sequence_steps"],
                       self.cfg["training_stride"])
        loader = DataLoader(data, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(self.cfg["seed"]))
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=.002)
        self.training_loss = []
        self.network.train()
        for epoch in range(self.cfg["gru_epochs"]):
            loss_sum = 0.
            for x, p, mask, win, target in loader:
                optimizer.zero_grad()
                loss = loss_batch(self.network(x, p, mask), win, target)
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.)
                optimizer.step()
                loss_sum += loss.item()
            self.training_loss.append(loss_sum / len(loader))
            print(f"GRU epoch {epoch + 1}: {self.training_loss[-1]:.4f}", flush=True)
        return self

    @torch.inference_mode()
    def predict(self, frame):
        data = Windows([frame], self.fields, self.center, self.scale, self.cfg["sequence_steps"], labels=False)
        result = [[] for _ in range(5)]
        self.network.eval()
        for x, p, mask, *_ in DataLoader(data, batch_size=128):
            logits, mean, quantiles, vol, liquidity = self.network(x, p, mask)
            for dest, value in zip(result, (logits.softmax(-1), mean, quantiles, vol, liquidity.expm1()), strict=True):
                dest.append(value[mask].numpy())
        p, mean, quantiles, vol, liquidity = (np.concatenate(values) for values in result)
        return Forecast(p, mean, quantiles, volatility=vol, liquidity=liquidity).with_costs(
            estimated_round_trip(frame, self.execution["fee_rate"], self.execution["slippage"]))
