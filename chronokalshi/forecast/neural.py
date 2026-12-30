"""Parameter-matched temporal encoders, directed weather attention, and station MOS."""

from copy import deepcopy
import logging
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..temperature import floor_argument
from .data import NODE, STATIC
from .distributions import constrain, quantile_samples
from .models import Prediction
from .nwp import future_grid

LOG = logging.getLogger(__name__)


class TemporalModel(nn.Module):
    def __init__(self, fields, stations, static, edges, levels, graph, future_fields=0, width=24):
        super().__init__()
        self.graph = graph
        self.register_buffer("static", torch.as_tensor(static, dtype=torch.float32))
        self.register_buffer("edges", torch.as_tensor(edges, dtype=torch.float32))
        self.temporal = nn.Sequential(nn.Conv1d(fields, width, 3, padding=2, dilation=1), nn.GELU(),
                                      nn.Conv1d(width, width, 3, padding=4, dilation=2), nn.GELU())
        extra = static.shape[1] if graph else 0
        self.nodes = nn.Linear(width + extra + future_fields, width)
        if graph:
            self.edge_score = nn.Sequential(nn.Linear(edges.shape[-1] + (3 if graph == "dynamic" else 0), 12),
                                            nn.GELU(), nn.Linear(12, 1))
            self.node_score = nn.Linear(width, width, bias=False)
        else:
            self.mix = nn.Sequential(nn.Linear(stations * width, width), nn.GELU())
        self.head = nn.Sequential(nn.Linear(width * 2 + 5, width), nn.GELU(), nn.Linear(width, levels))

    def forward(self, history, aux, future, state, *, static=None, static_edge_input=None,
                dynamic=None, active=None, trace=False):
        b, t, s, f = history.shape
        values = history.permute(0, 2, 3, 1).reshape(b * s, f, t)
        first = self.temporal[1](self.temporal[0](values)[..., :t])
        second = self.temporal[3](self.temporal[2](first)[..., :t])
        nodes = [(.7 * second[..., -1] + .3 * second.mean(dim=-1)).reshape(b, s, -1), future]
        if self.graph:
            nodes.append((self.static if static is None else static).expand(b, -1, -1))
        encoded = self.nodes(torch.cat(nodes, dim=-1))
        center = encoded[:, 0]
        if self.graph:
            edges = self.edges.expand(b, -1, -1)
            if self.graph == "dynamic":
                wind = state[..., 1:3]
                projection = (wind * edges[..., 1:3]).sum(dim=-1)
                spread = state[..., 0] - state[:, :1, 0]
                advection = torch.where(projection > .5, edges[..., 0] / projection.clamp_min(.5), 0.)
                weather = torch.stack([spread, projection / 10, advection], dim=-1)
            if static_edge_input is not None:
                edges = static_edge_input.expand(b, -1, -1)
            if self.graph == "dynamic":
                edges = torch.cat([edges, weather if dynamic is None else dynamic], dim=-1)
            logits = (self.node_score(encoded) * center.unsqueeze(1)).sum(dim=-1) / encoded.shape[-1]**.5
            logits = logits + self.edge_score(edges).squeeze(-1)
            masked = logits.masked_fill(state[..., 3] < .5, -12.)
            if active is not None:
                masked = masked.masked_fill(~active, -torch.inf)
            weights = masked.softmax(dim=-1)
            combined = (weights.unsqueeze(-1) * encoded).sum(dim=1)
        else:
            weights = None
            combined = self.mix(encoded.reshape(b, -1))
        decoder_input = torch.cat([center, combined, aux], dim=-1)
        if trace:
            if not self.graph:
                raise ValueError("Graph traces require a graph checkpoint")
            decoder = self.head[1](self.head[0](decoder_input))
            quantiles = self.head[2](decoder)
            return quantiles, dict(edge_inputs=edges, node_embedding=encoded, logits=logits,
                center_embedding=center, spatial_embedding=combined, decoder=decoder,
                edge_hidden=self.edge_score[1](self.edge_score[0](edges)),
                edge_bias=self.edge_score(edges).squeeze(-1), attention=weights,
                messages=weights.unsqueeze(-1) * encoded)
        return self.head(decoder_input), weights


def _scaled(block, fit, axis):
    selected = np.asarray(block[fit], dtype=np.float32)
    n = np.isfinite(selected).sum(axis=axis)
    mean = np.nansum(selected, axis=axis) / np.maximum(n, 1)
    centered = np.where(np.isfinite(selected), selected - mean, 0.)
    scale = np.maximum(np.sqrt(np.sum(centered**2, axis=axis) / np.maximum(n, 1)), .1)
    return np.nan_to_num(np.clip((block - mean) / scale, -12, 12)).astype("float32"), mean, scale


def _geometry(geo, edges, stations):
    static = geo.set_index("station").loc[stations, list(STATIC)].to_numpy(dtype=np.float32)
    mean = np.nan_to_num(np.nansum(static, axis=0) / np.maximum(np.isfinite(static).sum(axis=0), 1))
    static = np.nan_to_num((static - mean) / np.array([100, 20, .4, .4, 50, .4]))
    directed = edges.loc[edges.destination.eq("KNYC")].set_index("origin").reindex(stations)
    distance = directed.distance_km.fillna(0).to_numpy()
    edge = np.column_stack([distance / 100,
                            directed.east_km.fillna(0).to_numpy() / np.maximum(distance, 1),
                            directed.north_km.fillna(0).to_numpy() / np.maximum(distance, 1),
                            directed.elevation_delta_m.fillna(0).to_numpy() / 100,
                            static - static[0]])
    return static, edge


def _future_summary(future, frame, settings, n_stations):
    shaped = np.full((len(frame), n_stations, 6), np.nan, dtype=np.float32)
    grid = future_grid(frame, settings["trajectory_minutes"])
    issue = frame.issue_at.array.as_unit("ns").asi8
    for i, cube in future.items():
        narrow = cube[grid[i] >= issue[i], :, 0]
        if not len(narrow):
            continue
        seen = np.isfinite(narrow)
        count = seen.sum(axis=0)
        maximum = np.max(np.where(seen, narrow, -np.inf), axis=0)
        minimum = np.min(np.where(seen, narrow, np.inf), axis=0)
        earliest = np.argmax(seen, axis=0)
        latest = len(narrow) - 1 - np.argmax(seen[::-1], axis=0)
        shaped[i] = np.column_stack([np.where(count, maximum, np.nan), np.where(count, minimum, np.nan),
            np.nansum(narrow, axis=0) / np.where(count, count, np.nan), count / len(narrow),
            np.where(count, narrow[earliest, np.arange(n_stations)], np.nan),
            np.where(count, narrow[latest, np.arange(n_stations)], np.nan)])
    return shaped


def station_mos(frame, future, train, validation, predict, settings, directory):
    """Generate expanding-window MOS predictions with a two-day verification embargo."""
    from sklearn.linear_model import Ridge
    from joblib import dump

    actual = np.stack(frame.verification.to_numpy()).reshape(len(frame), -1, len(settings["station_ids"]))
    grid = future_grid(frame, settings["trajectory_minutes"])
    issue = frame.issue_at.array.as_unit("ns").asi8
    dates = pd.to_datetime(frame.day).to_numpy()
    train_ids = np.array(sorted(i for i in future if train[i]))
    unique = np.unique(dates[train_ids])
    if len(unique) < 8:
        return {}, pd.DataFrame()
    days = lambda indices: len(np.unique(dates[indices]))
    folds = [(train_ids[dates[train_ids] < day - np.timedelta64(2, "D")], train_ids[dates[train_ids] == day],
              str(day)[:10]) for day in unique[5:]]
    # Fit the frozen deployment MOS on training rows only. Validation is reserved for downstream selection.
    folds.append((train_ids, np.array(sorted(i for i in future if predict[i])), "frozen"))
    n_stations = len(settings["station_ids"])
    out, diagnostics = {}, []

    def design(i, cube, station):
        temp = cube[:, station, 0]
        hours = (grid[i] - issue[i]) / pd.Timedelta(hours=1).value
        phase = np.arange(len(hours)) * 2 * np.pi / len(hours)
        return np.column_stack([temp, hours, np.sin(phase), np.cos(phase)])

    for fit, held, name in folds:
        if days(fit) < 3 or not len(held):
            continue
        models = []
        for station in range(n_stations):
            x = np.concatenate([design(i, future[i], station) for i in fit])
            y = actual[fit, :, station].reshape(-1) - x[:, 0]
            finite = np.isfinite(y) & np.isfinite(x).all(axis=1) & (x[:, 1] >= 0)
            model = Ridge(alpha=30).fit(x[finite], y[finite]) if finite.sum() >= 30 else None
            models.append(model)
        for i in held:
            corrected = future[i].copy()
            for j, model in enumerate(models):
                x = design(i, future[i], j)
                mask = np.isfinite(x).all(axis=1) & (x[:, 1] >= 0)
                if model is not None and mask.any():
                    corrected[mask, j, 0] += model.predict(x[mask])
                elif model is None:
                    corrected[:, j, 0] = np.nan
            out[i] = corrected
        diagnostics.append(dict(fold=name, latest_train_day=str(dates[fit].max())[:10],
                                first_prediction_day=str(dates[held].min())[:10],
                                fit_dates=days(fit), predictions=len(held),
                                fitted_stations=sum(m is not None for m in models)))
        if name == "frozen":
            dump(dict(models=models, stations=settings["station_ids"]), directory / "station_mos.joblib")
    return out, pd.DataFrame(diagnostics)


def neural_models(frame, products, geography, edges, train, validation, predict, settings, directory,
                  *, pretrain=None, observation_only=False, stitched=None, stitched_mos=None,
                  asos_checkpoint=None, only=None, ifs_inputs=None, static_future=None):
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(settings["threads"])
    stations = settings["station_ids"]
    shape = (-1, settings["context_steps"], len(stations), len(NODE))
    history = np.stack(frame.history.to_numpy()).reshape(shape)
    observed = floor_argument(frame, settings["target"], settings["measurement_slack_f"])
    levels = np.asarray(settings["quantiles"])
    actual = frame.actual.to_numpy(dtype=np.float32)
    common = frame[["season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme"]].to_numpy()
    state = history[:, -1, :, :][:, :, [0, 3, 4]]
    state[:, :, 0] = (state[:, :, 0] - 60.) / 20.
    state = np.concatenate([np.nan_to_num(state), np.isfinite(history[:, -1, :, :1])], axis=-1).astype("float32")
    nwp = products["stitched"]["deterministic"]
    base_field = "raw_ifs_archived_hours" if ifs_inputs is not None else "nwp__stitched_point"
    base = frame[base_field].to_numpy()
    mos, folds = ({}, pd.DataFrame()) if observation_only or stitched is not None or ifs_inputs is not None else station_mos(
        frame, nwp, train, validation, predict, settings, directory)
    designs = [("tcn_knyc", 1, None, None, False),
               ("tcn_network", len(stations), None, None, False),
               ("stgnn_static", len(stations), "static", static_future, False),
               ("stgnn_dynamic", len(stations), "dynamic", None, False)]
    if asos_checkpoint is not None:
        designs.append(("tcn_asos_pretrained", 1, None, None, False))
    if ifs_inputs is not None:
        designs.extend(ifs_inputs)
    elif stitched is not None:
        designs.extend([("stgnn_stitched", len(stations), "dynamic", stitched, False),
                        ("mos_stgnn_stitched", len(stations), "dynamic", stitched_mos, False)])
    elif not observation_only:
        designs.extend([("tcn_nwp", len(stations), None, nwp, False),
                        ("stgnn_nwp", len(stations), "dynamic", nwp, False),
                        ("stgnn_residual", len(stations), "dynamic", nwp, True),
                        ("mos_stgnn", len(stations), "dynamic", mos, False)])
        if pretrain is not None:
            designs.append(("stgnn_nwp_pretrained", len(stations), "dynamic", nwp, False))
    y = torch.as_tensor(levels, dtype=torch.float32)
    output, attention, perturbation = [], [], []
    future_cache = {}
    for name, n_stations, graph, future, residual in designs:
        if only is not None and name not in only:
            continue
        available = np.isfinite(history[:, -1, 0, 0])
        if ifs_inputs is not None:
            available = np.isfinite(future).any(axis=(1, 2))
            if residual:
                available &= np.isfinite(base)
        elif stitched is not None:
            available = np.ones(len(frame), dtype=bool)
        elif future is static_future and static_future is not None:
            # The observation encoder also serves issues with missing NWP leads.
            available = np.ones(len(frame), dtype=bool)
        elif future is not None:
            available = np.isin(np.arange(len(frame)), list(future))
        fitted = train & available
        validated = validation & available
        use = predict & available
        days = frame.loc[fitted, "day"].nunique()
        family = "stgnn" if graph else "tcn"
        if name.startswith("mos_stgnn"):
            family = "mos"
        if days < settings["minimum_training_days"] or not validated.any():
            output.append(Prediction(name, family, "quantile", {}, predict,
                                     details={"reason": "insufficient_chronological_training_or_validation",
                                              "train_days": days}))
            continue
        history_here = history[:, :, :n_stations]
        values, means, scales = _scaled(history_here, fitted, (0, 1, 2))
        values = torch.from_numpy(np.concatenate([values, np.isfinite(history_here)], axis=-1))
        aux, aux_mean, aux_scale = _scaled(common, fitted, 0)
        aux = torch.from_numpy(aux)
        state_here = torch.from_numpy(state[:, :n_stations])
        if future is None:
            aggregate = np.empty((len(frame), n_stations, 0), dtype=np.float32)
        elif isinstance(future, np.ndarray):
            aggregate = future[:, :n_stations]
        else:
            if id(future) not in future_cache:
                future_cache[id(future)] = _future_summary(future, frame, settings, n_stations)
            aggregate = future_cache[id(future)]
        scaled_future, future_mean, future_scale = _scaled(aggregate, fitted, (0, 1))
        future_tensor = torch.from_numpy(np.concatenate([scaled_future, np.isfinite(aggregate)], axis=-1))
        static, edge = _geometry(geography, edges, stations[:n_stations])
        arch = dict(fields=values.shape[-1], stations=n_stations, static=static, edges=edge,
                    levels=len(levels), graph=graph, future_fields=future_tensor.shape[-1])
        model = TemporalModel(**arch)
        pretraining = {}
        if name == "tcn_asos_pretrained":
            checkpoint = torch.load(asos_checkpoint, weights_only=False)
            pretraining = checkpoint["metadata"]
            model.temporal.load_state_dict({key.removeprefix("temporal."): value for key, value in checkpoint["state"].items()})
        elif name.endswith("_pretrained") or (pretrain and name in ("stgnn_stitched", "mos_stgnn_stitched")):
            checkpoint = torch.load(directory / "stgnn_dynamic.pt" if pretrain is True else pretrain, weights_only=False)
            model.temporal.load_state_dict({key.removeprefix("temporal."): value for key, value
                                            in checkpoint["state"].items() if key.startswith("temporal.")})
        optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
        shift = base if residual else np.zeros(len(frame))
        labels = actual - shift
        center = np.nanmean(labels[fitted])
        scale = max(float(np.nanstd(labels[fitted])), 1.)
        truth = torch.as_tensor((labels - center) / scale, dtype=torch.float32)
        fit_ids = np.flatnonzero(fitted)
        val_ids = np.flatnonzero(validated)
        predict_ids = np.flatnonzero(use)
        rng = np.random.default_rng(settings["seed"])
        t0 = perf_counter()
        best_loss, best, epoch_used = np.inf, None, 0

        def batch(ids, perturbed=None):
            return model(values[ids] if perturbed is None else perturbed, aux[ids], future_tensor[ids], state_here[ids])

        def loss(q, ids):
            error = truth[ids, None] - q
            return torch.maximum(error * y, error * (y - 1)).mean()

        for epoch in range(settings["neural_epochs"]):
            model.train()
            for ids in np.array_split(rng.permutation(fit_ids), max(1, int(np.ceil(len(fit_ids) / 128)))):
                optimizer.zero_grad()
                q, _ = batch(ids)
                loss(q, ids).backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                if stitched is None and (ifs_inputs is None or residual):
                    score = float(np.mean([loss(batch(ids)[0], ids).item()
                                           for ids in np.array_split(val_ids, max(1, len(val_ids) // 256))]))
                else:
                    score = float(np.mean([_validation_crps(batch(ids)[0], ids, truth, levels, scale,
                                                            center, observed, settings)
                                           for ids in np.array_split(val_ids, max(1, len(val_ids) // 512))]))
            if score < best_loss:
                best_loss, best, epoch_used = score, deepcopy(model.state_dict()), epoch + 1
            if epoch + 1 - epoch_used >= settings.get("neural_patience", settings["neural_epochs"]):
                break
        model.load_state_dict(best)
        elapsed = perf_counter() - t0
        artifact = directory / f"{name}.pt"
        from ..store import atomic

        saved = dict(state=best, architecture=arch, means=means, scales=scales, aux_mean=aux_mean,
                        aux_scale=aux_scale, future_mean=future_mean, future_scale=future_scale,
                        center=center, scale=scale, station_ids=stations[:n_stations], levels=levels,
                        residual_base=base_field if residual else None, node_fields=NODE)
        if ifs_inputs is not None:
            saved["source"] = "ifs_hres_single_runs"
        atomic(artifact, lambda path: torch.save(saved, path))
        started = perf_counter()
        with torch.inference_mode():
            results = [batch(ids) for ids in np.array_split(predict_ids, max(1, int(np.ceil(len(predict_ids) / 256))))]
            q = torch.cat([part[0] for part in results]).numpy() * scale + center + shift[use, None]
        batch_seconds = perf_counter() - started
        started = perf_counter()
        with torch.inference_mode():
            for _ in range(10):
                batch(predict_ids[:1])
        single_ms = (perf_counter() - started) * 100
        draws = constrain(quantile_samples(q, levels, settings["samples"]), observed[use],
                          settings["target"], settings["measurement_slack_f"])
        metric = ({"validation_pinball": best_loss * scale} if stitched is None and (ifs_inputs is None or residual)
                  else {"validation_crps": best_loss})
        details = dict(train_days=days, train_rows=len(fit_ids), validation_rows=len(val_ids),
                       epoch=epoch_used, train_seconds=elapsed,
                       batch_seconds=batch_seconds, single_ms=single_ms, inference_rows=len(predict_ids),
                       parameters=sum(p.numel() for p in model.parameters()), artifact=str(artifact),
                       bytes=artifact.stat().st_size, **metric, **pretraining)
        if graph:
            weight = torch.cat([part[1] for part in results]).numpy()
            for pos, i in enumerate(predict_ids):
                attention.append(dict(index=i, model=name, weights=weight[pos], stations=stations[:n_stations]))
        if name in ("tcn_network", "stgnn_dynamic", "stgnn_nwp"):
            sample_ids = predict_ids[::max(1, len(predict_ids) // 320)]
            with torch.inference_mode():
                median = np.argmin(abs(levels - .5))
                reference = batch(sample_ids)[0][:, median]
                for group, node, time in [("neighbors", slice(1, None), slice(None)),
                                          ("older_history", slice(None), slice(0, settings["context_steps"] // 2)),
                                          *[(station, j, slice(None)) for j, station in enumerate(stations)]]:
                    copy = values[sample_ids].clone()
                    copy[:, time, node] = 0.
                    changes = ((batch(sample_ids, copy)[0][:, median] - reference) * scale).numpy()
                    perturbation.extend(dict(model=name, group=group, index=i, median_change=change)
                                        for i, change in zip(sample_ids, changes))
        output.append(Prediction(name, family, "quantile", dict(zip(predict_ids, draws)), predict, details=details))
        if stitched is not None:
            median = q[:, np.argmin(abs(levels - .5))]
            point = dict(zip(predict_ids, median))
            output.append(Prediction(name + "_point", family, "point",
                                     {i: np.array([value]) for i, value in point.items()}, predict,
                                     point=point, details=details))
        LOG.info("Trained %s on %s dates", name, days)
    return output, pd.DataFrame(attention), pd.DataFrame(perturbation), folds


def _validation_crps(quantiles, ids, truth, levels, scale, center, observed, settings):
    draws = quantile_samples(quantiles.numpy() * scale + center, levels, 41)
    draws = constrain(draws, observed[ids], settings["target"], settings["measurement_slack_f"])
    y = truth[ids].numpy() * scale + center
    n = draws.shape[1]
    return np.mean(np.abs(draws - y[:, None])) - np.mean(draws @ (2 * np.arange(n) - n + 1)) / n**2
