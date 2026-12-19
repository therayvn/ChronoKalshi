"""Pretrain the temporal encoder on causal Central Park ASOS temperature sequences."""

import argparse
import logging
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..features import read_observations, station_reports
from ..store import atomic
from .data import NODE, _stream
from .neural import TemporalModel

LOG = logging.getLogger(__name__)


def pretrain(root, settings, artifact):
    started = perf_counter()
    first, last = (pd.Timestamp(settings[k], tz="UTC") for k in ("extended_start", "start"))
    if last - first < pd.Timedelta(days=730):
        raise ValueError("At least two years of earlier observations are required for pretraining")
    clock = pd.date_range(first, last, freq="h", inclusive="left")
    rows = read_observations(root, ["KNYC"], first, last, ["temp_f"], sources=("noaa_ghcnh", "iem_metar"))
    report = station_reports(rows, "KNYC")
    values, _, _, _ = _stream(report, "temp_f", clock, 75, 5)
    raw = values.to_numpy(dtype=np.float32)
    context = settings["context_steps"]
    leads = np.array([6, 12, 24])
    positions = np.arange(context - 1, len(raw) - leads.max(), 4)
    histories = raw[positions[:, None] + np.arange(1 - context, 1)]
    targets = raw[positions[:, None] + leads]
    available = (np.isfinite(histories).sum(axis=1) >= context * .6) & np.isfinite(targets).all(axis=1)
    timestamp = clock[positions]
    cutoff = last - pd.Timedelta(days=180)
    train = np.flatnonzero(available & (timestamp < cutoff - pd.Timedelta(days=1)))
    validate = np.flatnonzero(available & (timestamp >= cutoff))
    if len(train) < 1000 or len(validate) < 200:
        raise ValueError("Insufficient available earlier ASOS observations for pretraining and validation")
    center, scale = raw[np.isfinite(raw) & (clock < cutoff)].mean(), raw[np.isfinite(raw) & (clock < cutoff)].std()
    block = np.zeros((len(positions), 2 * len(NODE), context), dtype=np.float32)
    block[:, NODE.index("temp_f")] = np.nan_to_num((histories - center) / scale)
    block[:, len(NODE) + NODE.index("temp_f")] = np.isfinite(histories)
    features = torch.as_tensor(block)
    outcomes = torch.as_tensor((targets - center) / scale)
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    model = TemporalModel(2 * len(NODE), 1, np.zeros((1, 0)), np.zeros((1, 0)), len(leads), None)
    head = nn.Linear(model.temporal[2].out_channels, len(leads))
    opt = torch.optim.AdamW([*model.temporal.parameters(), *head.parameters()], lr=.002)
    objective = nn.SmoothL1Loss()
    best_loss = np.inf
    best = None

    def forward(ids):
        states = model.temporal[1](model.temporal[0](features[ids])[..., :context])
        states = model.temporal[3](model.temporal[2](states)[..., :context])
        return head(.7 * states[..., -1] + .3 * states.mean(dim=-1))

    for _ in range(4):
        for batch in np.array_split(rng.permutation(train), max(1, len(train) // 256)):
            opt.zero_grad()
            loss = objective(forward(batch), outcomes[batch])
            loss.backward()
            opt.step()
        with torch.inference_mode():
            loss = float(objective(forward(validate), outcomes[validate]))
        if loss < best_loss:
            best_loss = loss
            best = {f"temporal.{name}": tensor.detach().clone()
                    for name, tensor in model.temporal.state_dict().items()}
    meta = dict(asos_pretrain_start=first.date().isoformat(), asos_pretrain_end=last.date().isoformat(),
                asos_pretrain_windows=len(train), asos_pretrain_validation_windows=len(validate),
                asos_pretrain_seconds=perf_counter() - started, asos_pretrain_validation_loss=best_loss)
    atomic(artifact, lambda path: torch.save(dict(state=best, metadata=meta), path))
    LOG.info("Completed ASOS pretraining %s", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("config/extended_forecast.toml"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pretrain(args.lake, tomllib.loads(args.config.read_text())["experiment"], args.output)


if __name__ == "__main__":
    main()
