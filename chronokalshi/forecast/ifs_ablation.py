"""Map existing controlled GNN designs onto the single-model IFS feature axis."""

from dataclasses import asdict, replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..temperature import floor_argument
from ..store import atomic
from .data import NODE
from .full_gnn import settlement_mass
from .gnn_ablation import ControlledGraph, OBS_GROUPS, Variant, designs, fit_variant, future_for
from .gnn_explainability import AUX, normalize, with_normal
from .ifs_run import save_mass


def graph_inputs(frame, nodes, mos, stations, edges, settings, fitted=None, calibration=None):
    history = np.stack(frame.history).reshape(len(frame), settings["context_steps"], len(stations), len(NODE))
    recent = history[:, -1][:, :, [0, 3, 4]].copy()
    recent[:, :, 0] = (recent[:, :, 0] - 60.) / 20.
    state = np.concatenate([np.nan_to_num(recent), np.isfinite(history[:, -1, :, :1])], axis=-1)
    names = list(settings["ifs_fields"])
    transformed = nodes.copy()
    if names:
        names.extend(["temp_tendency_3h", "temp_tendency_24h", "run_age"])
        temp_index = names.index("temperature_2m")
        transformed[..., temp_index] = transformed[..., temp_index] * 1.8 + 32.
        names[temp_index] = "temp_f"
    if {"wind_direction_10m", "wind_speed_10m"}.issubset(names):
        angle = np.deg2rad(nodes[..., names.index("wind_direction_10m")])
        speed = nodes[..., names.index("wind_speed_10m")] / 3.6
        transformed = np.concatenate([transformed, (-speed * np.sin(angle))[..., None],
                                       (-speed * np.cos(angle))[..., None]], axis=-1)
        names.extend(["wind_u_10m", "wind_v_10m"])
    fields = tuple(("ifs", name) for name in names)
    return SimpleNamespace(frame=frame, state=state, history=history, aux=frame[list(AUX)].to_numpy(dtype="float32"),
                           geo=stations, edges=edges, fit=fitted, calibration=calibration,
                           nwp=transformed, expanded=transformed, mos=mos, nwp_fields=fields, extra_fields=fields)


def refit(output, inputs, held, settings, done):
    topology = [Variant(f"gnn_{rule}_ifs", graph=rule, nwp="core")
                for rule in ("fully_connected", "local", "randomized", "uniform", "distance", "wind")]
    selected = [replace(variant, name=f"{variant.name}_ifs")
                for variant in designs(inputs) if variant.nwp != "none" and variant.nwp != "provider"]
    ids = np.flatnonzero(held)
    for variant in [*topology, *selected]:
        name = variant.name
        if done(output, name):
            continue
        future = future_for(inputs, variant)
        if not future.shape[-1] or not np.isfinite(future[inputs.fit]).any():
            save_mass(output, name, inputs.frame, [], [], {"family": "gnn", "reason": "IFS covariates unavailable"})
            continue
        result = fit_variant(inputs, settings, variant, epochs=3, stride=6, predict_mask=held)
        path = output / "models" / f"{name}.pt"
        checkpoint = result["checkpoint"] | {"source": "ifs_hres_single_runs"}
        if variant.residual:
            normals = with_normal(inputs.frame, inputs).assign(month=lambda table: table.day.str[5:7])
            checkpoint["normals"] = normals.groupby("month").climate_normal.first().to_dict()
        atomic(path, lambda temp: torch.save(checkpoint, temp))
        observed = floor_argument(inputs.frame, settings["target"], settings["measurement_slack_f"])[ids]
        _, mass = settlement_mass(result["quantiles"], observed, settings)
        save_mass(output, name, inputs.frame, ids, mass, result["metadata"] | {
            "family": "gnn", "artifact": str(path), "source": "ifs_hres_single_runs", "design": asdict(variant)})


@torch.inference_mode()
def controlled_quantiles(saved, inputs, ids, *, batch_size=256):
    variant = Variant(**saved["variant"])
    positions = [inputs.geo.station.tolist().index(s) for s in saved["stations"]]
    pair = saved.get("pair_edges", saved["state"].get("pair_edges"))
    mask = saved.get("pair_mask", saved["state"].get("pair_mask"))
    model = ControlledGraph(saved["arch"], variant.graph, pair, mask)
    model.load_state_dict(saved["state"])
    model.eval()
    output = []
    for first in range(0, len(ids), batch_size):
        idx = ids[first:first + batch_size]
        hist = inputs.history[idx][:, :, positions].copy()
        aux = inputs.aux[idx].copy()
        state = inputs.state[idx][:, positions].copy()
        if variant.observed_group in OBS_GROUPS:
            hist[..., [NODE.index(name) for name in OBS_GROUPS[variant.observed_group]]] = np.nan
            if variant.observed_group == "Station temperature":
                state[..., 0] = 0.
            if variant.observed_group == "Observed wind":
                state[..., 1:3] = 0.
        if variant.observed_group == "Time remaining":
            aux[..., 2] = np.nan
        if variant.observed_group == "KNYC running daily extreme":
            aux[..., 4] = np.nan
        future = future_for(inputs, variant)[idx][:, positions]
        values = [normalize(block, *norm, missing=i != 1)
                  for i, (block, norm) in enumerate(zip((hist, aux, future), saved["normalization"], strict=True))]
        kwargs = {}
        if variant.observed_group == "Static graph edge features":
            kwargs["static_edge_input"] = torch.zeros_like(model.edges)
        if variant.observed_group == "Dynamic graph edge features":
            kwargs["dynamic"] = torch.zeros((len(idx), len(positions), 3))
        q, _ = model(*values, torch.from_numpy(state), **kwargs)
        q = q.numpy() * saved["scale"] + saved["center"]
        if variant.residual:
            frame = inputs.frame.iloc[idx]
            base = np.maximum.reduce(np.nan_to_num(np.stack(
                [inputs.mos[idx, 0, 0], inputs.mos[idx, 0, 2], frame.observed_extreme]), nan=-np.inf), axis=0)
            base = np.where(np.isfinite(base), base, frame.day.str[5:7].map(saved["normals"]))
            q += base[:, None]
        output.append(q)
    return np.concatenate(output)


def replay_archived(lake, output, frame, held, geo, settings, done):
    from joblib import load

    folders = list((lake / "forecast/gnn_explainability_max").glob("*/retraining_*"))
    if not folders:
        return
    folder = max(folders, key=lambda path: len(list(path.glob("*.joblib"))))
    shape = (len(frame), len(geo), 0)
    inputs = graph_inputs(frame, np.empty(shape), None, geo, None, settings | {"ifs_fields": []})
    ids = np.flatnonzero(held)
    for path in sorted(folder.glob("*.joblib")):
        if not path.stem.startswith(("graph_", "matched_", "without_", "obs_without_")):
            continue
        name = f"{path.stem}_obs"
        if done(output, name):
            continue
        saved = load(path)["checkpoint"]
        if saved["variant"]["nwp"] != "none":
            continue
        started = perf_counter()
        quantiles = controlled_quantiles(saved, inputs, ids)
        _, mass = settlement_mass(quantiles, floor_argument(frame, settings["target"], settings["measurement_slack_f"])[ids], settings)
        save_mass(output, name, frame, ids, mass, {"family": "observation", "artifact": str(path),
                                                   "batch_seconds": perf_counter() - started, "train_seconds": 0.,
                                                   "source": "reused_checkpoint"})
