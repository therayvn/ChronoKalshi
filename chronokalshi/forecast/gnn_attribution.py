"""Checkpoint interventions, graph tracing and full-calendar input attribution."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..store import atomic
from ..temperature import floor_argument
from .data import NODE
from .extended import cached
from .gnn_ablation import NWP_GROUPS, OBS_GROUPS
from .gnn_explainability import (AUX, ARCHIVE_MODELS, KEY, MOS, archive_mass, mass_from_quantiles, prepare,
                                 score_mass, signature, trained_model, with_normal, workspace)

GRAPH_MODELS = tuple(name for name in ARCHIVE_MODELS if "stgnn" in name)
STATIC_EDGE = ("distance_scaled", "east_unit", "north_unit", "elevation_scaled",
               "elevation_geo_delta", "coast_geo_delta", "built_geo_delta",
               "water_geo_delta", "relief_geo_delta", "impervious_geo_delta")
WEATHER_EDGE = ("scaled_temperature_spread", "scaled_wind_projection", "advection_input")


def write_table(directory, name, frame):
    atomic(directory / f"{name}.parquet", lambda path: frame.to_parquet(path, index=False, compression="zstd"))


def chunks(n, batch=256):
    return (slice(start, min(start + batch, n)) for start in range(0, n, batch))


def infer(model, saved, inputs, rows, settings, intervention=None):
    out = []
    for pos in chunks(len(rows)):
        block, kwargs = tuple(x[pos] for x in inputs), {}
        if intervention:
            block, kwargs = intervention(block, pos)
        with torch.inference_mode():
            out.append(model(*block, **kwargs)[0].numpy())
    quantiles = np.concatenate(out) * saved["scale"] + saved["center"]
    mass = mass_from_quantiles(quantiles, rows, settings, saved["levels"])
    return score_mass(mass, rows, settings), quantiles


def donor_indices(rows, *, analog=False, seed=19):
    """Use complete local-day blocks within month. Match physical forecast hours at DST."""
    if rows.day.nunique() < 2:
        return np.arange(len(rows))
    rng = np.random.default_rng(seed)
    days = rows.drop_duplicates("day")[["day", "season", "period"]].copy()
    days["month"] = days.day.str[:7]
    # Rotate every time series of a target day together, preserving station/time covariance.
    donor = {}
    if analog:
        unique = rows.loc[rows.slot.eq(12)].set_index("day")
        fields = ["KNYC__temp_f", "KNYC__cloud", "KNYC__wind_u", "KNYC__wind_v"]
        scale = np.array([12, .5, 5, 5])
        numerical = unique[fields].div(scale)
        for _, month in days.groupby("month"):
            calendar = month.day.to_numpy()
            values = numerical.reindex(calendar).to_numpy(dtype=float)
            distance = np.nanmean((values[:, None] - values[None, :])**2, axis=2)
            gap = np.abs(np.arange(len(calendar))[:, None] - np.arange(len(calendar)))
            distance = np.where(gap >= 3, np.nan_to_num(distance, nan=10), np.inf)
            donor.update(dict(zip(calendar, calendar[distance.argmin(axis=1)])))
    else:
        for _, month in days.groupby("month"):
            calendar = month.day.to_numpy()
            offset = rng.integers(4, max(5, len(calendar) - 3))
            donor.update(dict(zip(calendar, np.roll(calendar, offset))))
    lookup = pd.Series(np.arange(len(rows)), index=pd.MultiIndex.from_frame(rows[["day", "minutes_left"]]))
    indices = lookup.reindex(pd.MultiIndex.from_arrays([rows.day.map(donor), rows.minutes_left])).to_numpy()
    # Only an extra issuance around a clock transition can lack a same-lead donor.
    return np.where(np.isfinite(indices), indices, np.arange(len(rows))).astype(int)


def interventions(inputs, rows, model, batch, name, seed):
    size = len(model.static)
    obs = {group: [NODE.index(field) for field in fields] for group, fields in OBS_GROUPS.items()}
    nwp_fields = [("station_mos", field) for field in MOS] if name == "mos_stgnn_stitched" else inputs.nwp_fields
    nwp = ({group: [i for i, (_, field) in enumerate(nwp_fields) if field in fields]
            for group, fields in NWP_GROUPS.items()} if batch[2].shape[-1] else {})
    if name == "mos_stgnn_stitched":
        nwp = {"NWP MOS temperature": [0], "NWP forecast residuals": [1], "Past NWP extreme": [2]}

    def perturb(group, kind, donor=None, station=slice(None)):
        def apply(block, pos):
            history, aux, future, state = block
            kwargs = {}
            if group in obs or group == "Observations":
                fields = obs.get(group, list(range(len(NODE))))
                fields = fields + [j + len(NODE) for j in fields]
                history, state = history.clone(), state.clone()
                history[:, :, station, fields] = (
                    0. if donor is None else batch[0][donor[pos]][:, :, station, fields])
                state_vars = {"Station temperature": [0], "Observed wind": [1, 2],
                              "Observations": [0, 1, 2, 3]}.get(group, [])
                if state_vars:
                    state[:, station, state_vars] = (0. if donor is None else batch[3][donor[pos]][:, station, state_vars])
            elif group in nwp or group == "NWP at station":
                count = future.shape[-1] // 2
                fields = nwp.get(group, list(range(count)))
                fields = fields + [j + count for j in fields]
                future = future.clone()
                future[:, station, fields] = 0. if donor is None else batch[2][donor[pos]][:, station, fields]
            elif group in AUX:
                aux = aux.clone()
                idx = AUX.index(group)
                aux[:, idx] = 0. if donor is None else batch[1][donor[pos], idx]
            elif group == "Geographic station information":
                kwargs["static"] = torch.zeros_like(model.static)
                kwargs["static_edge_input"] = model.edges.clone()
                kwargs["static_edge_input"][..., 4:] = 0.
            elif group == "Static graph edge features":
                kwargs["static_edge_input"] = torch.zeros_like(model.edges)
            elif group == "Dynamic graph edge features":
                kwargs["dynamic"] = torch.zeros((len(history), size, 3))
            elif group == "Older temporal context":
                history = history.clone()
                history[:, :len(history[0]) // 2] = 0.
            elif group == "Recent temporal context":
                history, state = history.clone(), state.clone()
                history[:, -6:] = 0.
                state[..., :3] = 0.
            elif kind == "station_mask":
                kwargs["active"] = torch.ones(size, dtype=torch.bool)
                kwargs["active"][station] = False
            return (history, aux, future, state), kwargs
        return apply

    primary = name == "stgnn_stitched"
    if primary or name == "stgnn_dynamic":
        for j, station in enumerate(inputs.geo.station):
            if station != "KNYC":
                yield "station_mask", station, "", perturb(station, "station_mask", station=j)
    if primary:
        for j, station in enumerate(inputs.geo.station):
            yield "station_nwp", station, "NWP at station", perturb("NWP at station", "mask", station=j)
            yield "station_observations", station, "Observations", perturb("Observations", "mask", station=j)
        yield "nwp_mask", "All stations", "All NWP", perturb("NWP at station", "mask")
        for j, station in enumerate(inputs.geo.station):
            for group in ("Station temperature", "Observed wind", "Dew point and humidity"):
                yield "station_feature", station, group, perturb(group, "mask", station=j)
        for group in ("Geographic station information", "Static graph edge features", "Dynamic graph edge features",
                      "Older temporal context", "Recent temporal context", "observed_extreme", "climate_position",
                      "solar_elevation", "season_sin", "season_cos"):
            yield "feature_mask", "", group, perturb(group, "mask")
        for analog, method in ((False, "block_permutation"), (True, "analog_perturbation")):
            donor = donor_indices(rows, analog=analog, seed=seed)
            for group in (*obs, *(key for key, fields in nwp.items() if fields)):
                yield method, "", group, perturb(group, method, donor)
    if primary or name == "mos_stgnn_stitched":
        for group in (*obs, *(key for key, fields in nwp.items() if fields)):
            yield "feature_mask", "", group, perturb(group, "mask")


def graph_trace(model, batch, inputs, rows, settings, name, baseline, masks):
    origins = inputs.geo.station.tolist()
    per_edge = []
    for pos in chunks(len(rows)):
        with torch.inference_mode():
            _, trace = model(*(x[pos] for x in batch), trace=True)
        idx = rows.iloc[pos].index.to_numpy()
        edge = rows.iloc[pos][[*KEY, "season", "slot", "wind", "recent_nwp_error",
                              "nwp__disagreement", "KNYC__cloud", "KNYC__wind_kt",
                              "KNYC__wind_from_deg", "stability_proxy", "regimes"]].loc[
                                  rows.iloc[pos].index.repeat(len(origins))].reset_index(drop=True)
        edge["origin"], edge["destination"] = origins * len(idx), "KNYC"
        edge["model"], edge["layer"] = name, "KNYC attention pool"
        for field in ("attention", "logits", "edge_bias"):
            edge[field] = trace[field].numpy().reshape(-1)
        for field in ("node_embedding", "edge_hidden", "messages"):
            values = trace[field].numpy().reshape(len(edge), -1)
            edge[field] = list(values)
            if field == "messages":
                edge["message_norm"] = np.linalg.norm(values, axis=1)
        edge_fields = STATIC_EDGE + (WEATHER_EDGE if model.graph == "dynamic" else ())
        edge[list(edge_fields)] = trace["edge_inputs"].numpy().reshape(len(edge), -1)
        latest = inputs.history[idx, -1]
        edge["wind_u_ms"] = latest[..., NODE.index("wind_u")].reshape(-1)
        edge["wind_v_ms"] = latest[..., NODE.index("wind_v")].reshape(-1)
        edge["temperature_gradient_f"] = (latest[..., 0] - latest[:, :1, 0]).reshape(-1)
        edge["dewpoint_gradient_f"] = (latest[..., 1] - latest[:, :1, 1]).reshape(-1)
        edge["source_temperature_f"] = latest[..., 0].reshape(-1)
        edge["source_nwp"] = list(inputs.nwp[idx].reshape(len(edge), -1))
        edge["source_mos"] = list(inputs.mos[idx].reshape(len(edge), -1))
        edge["signed_median_influence_f"] = masks[pos].reshape(-1)
        edge["forecast_error_f"] = (baseline.iloc[pos]["median"] - rows.iloc[pos].actual).repeat(len(origins)).to_numpy()
        per_edge.append(edge)
    result = pd.concat(per_edge, ignore_index=True)
    geometry = inputs.edges.merge(inputs.geo[["station", "setting", "urbanization_group", "coastline_km"]],
                                  left_on="origin", right_on="station").drop(columns="station")
    result = result.merge(geometry, on=["origin", "destination"], how="left", validate="many_to_one")
    self_edge = result.origin.eq(result.destination)
    result.loc[self_edge, ["distance_km", "elevation_delta_m"]] = 0.
    radians = np.deg2rad(result.bearing_deg)
    projection = result.wind_u_ms * np.sin(radians) + result.wind_v_ms * np.cos(radians)
    result["wind_alignment_ms"] = projection.where(~self_edge, 0.)
    result["upstream"] = projection.gt(.5)
    result["distance_logit"] = -result.distance_km / 35
    result["wind_logit"] = result.distance_logit + result.wind_alignment_ms.clip(-10, 10).fillna(0.) / 4
    for name in ("distance", "wind"):
        weight = np.exp(result[f"{name}_logit"].where(result.source_temperature_f.notna(), -12.))
        result[f"{name}_weight"] = weight / weight.groupby([result.day, result.issue_at]).transform("sum")
    return result


def integrated_gradients(model, saved, batch, rows, settings, steps=12):
    """Attribute a differentiable CRPS surrogate to explicit standardized input branches."""
    levels = saved["levels"]
    probability = (np.arange(settings["samples"]) + .5) / settings["samples"]
    right = np.searchsorted(levels, probability).clip(1, len(levels)-1)
    left = right - 1
    weight = torch.tensor(((probability - levels[left]) / (levels[right] - levels[left])).clip(0, 1),
                          dtype=torch.float32)
    rank = 2 * torch.arange(len(probability), dtype=torch.float32) - len(probability) + 1
    outputs = []
    for pos in chunks(len(rows), batch=128):
        selected = rows.iloc[pos]
        truth = torch.tensor(selected.actual.to_numpy(dtype="float32"))[:, None]
        observed = floor_argument(selected, settings["target"], settings["measurement_slack_f"])
        bound = torch.tensor(observed, dtype=torch.float32)[:, None]
        is_max = settings["target"] == "max"
        bound = bound + (-1 if is_max else 1) * settings["measurement_slack_f"]
        history, aux, future, state = (x[pos] for x in batch)
        with torch.no_grad():
            _, trace = model(history, aux, future, state, trace=True)
        static = model.static.expand(len(history), -1, -1)
        edges = trace["edge_inputs"][..., :len(STATIC_EDGE)]
        dynamic = trace["edge_inputs"][..., len(STATIC_EDGE):]
        if not dynamic.shape[-1]:
            raise ValueError("Integrated gradients expects a dynamic checkpoint")
        values = (history, aux, future, static, edges, dynamic)
        bases = [torch.zeros_like(x) for x in values]
        # Hold availability fixed along the path from training-mean values.
        bases[0][..., len(NODE):] = history[..., len(NODE):]
        bases[2][..., future.shape[-1] // 2:] = future[..., future.shape[-1] // 2:]
        delta = [x - base for x, base in zip(values, bases)]
        total = [torch.zeros_like(x) for x in values]

        def objective(x):
            hx, ax, fx, sx, ex, dx = x
            q, _ = model(hx, ax, fx, state, static=sx, static_edge_input=ex, dynamic=dx)
            q = (q * saved["scale"] + saved["center"]).sort(dim=1).values
            draws = q[:, left] * (1 - weight) + q[:, right] * weight
            clamped = torch.maximum(draws, bound) if is_max else torch.minimum(draws, bound)
            draws = torch.where(torch.isfinite(bound), clamped, draws)
            return (draws - truth).abs().mean(axis=1) - (draws * rank).sum(axis=1) / len(rank)**2

        for j in range(steps + 1):
            scaled = [(base + (j / steps) * d).requires_grad_() for base, d in zip(bases, delta)]
            gradients = torch.autograd.grad(objective(scaled).sum(), scaled)
            for accumulated, grad in zip(total, gradients):
                accumulated.add_(grad, alpha=.5 if j in (0, steps) else 1.)
        attribution = [(gradient * diff / steps).detach().numpy() for gradient, diff in zip(total, delta)]
        with torch.no_grad():
            difference = (objective(values) - objective(bases)).numpy()
        record = selected[KEY].copy()
        record["surrogate_difference"] = difference
        record["completeness_residual"] = sum(x.reshape(len(selected), -1).sum(axis=1) for x in attribution) - difference
        for group, fields in OBS_GROUPS.items():
            record[group] = attribution[0][..., [NODE.index(field) for field in fields]].sum(axis=(1, 2, 3))
        for i, key in enumerate(AUX):
            record[key] = attribution[1][:, i]
        record["NWP state"] = attribution[2].sum(axis=(1, 2))
        record["Geographic station information"] = attribution[3].sum(axis=(1, 2))
        record["Static graph edge features"] = attribution[4].sum(axis=(1, 2))
        record["Dynamic graph edge features"] = attribution[5].sum(axis=(1, 2))
        outputs.append(record)
    return pd.concat(outputs, ignore_index=True)


def attribute(run, inputs, directory, settings, *, steps=12, models=GRAPH_MODELS):
    source = signature([Path(__file__)])
    output = directory / f"attribution_{source}_steps{steps}"
    output.mkdir(exist_ok=True)
    ids = np.flatnonzero(inputs.frame.split.eq("test"))
    rows = with_normal(inputs.frame.iloc[ids], inputs)
    for name in models:
        def calculate():
            model, saved, batch = trained_model(run, inputs, name, ids)
            reference, quantiles = infer(model, saved, batch, rows, settings)
            archived = archive_mass(run, name, rows, settings)
            scored = score_mass(archived, rows, settings)
            available = archived.sum(axis=1) > .99
            if not available.all():
                raise ValueError(f"{name} does not cover the complete common test calendar")
            difference = abs(reference.crps - scored.crps)
            replay_mass = mass_from_quantiles(quantiles, rows, settings, saved["levels"])
            parity = np.abs(replay_mass - archived).sum(axis=1) / 2
            if parity.mean() > .005:
                raise ValueError(f"{name} input replay differs from archived PMFs (mean variation {parity.mean():.4f})")
            print(f"{name}: replay mean PMF variation {parity.mean():.6f}", flush=True)
            masks = np.full((len(rows), len(inputs.geo)), np.nan)
            scores = []
            for method, station, group, intervention in interventions(inputs, rows, model, batch, name, settings["seed"]):
                changed, _ = infer(model, saved, batch, rows, settings, intervention)
                tagged = changed.assign(reference=name, method=method, station=station, feature_group=group,
                                        delta=changed.crps - reference.crps)
                scores.append(tagged)
                if method == "station_mask":
                    masks[:, inputs.geo.station.tolist().index(station)] = reference["median"] - changed["median"]
            if name in ("stgnn_static", "mos_stgnn_stitched"):
                for j in range(1, len(inputs.geo)):
                    active = torch.arange(len(inputs.geo)) != j
                    changed, _ = infer(model, saved, batch, rows, settings,
                                       lambda block, pos: (block, {"active": active}))
                    masks[:, j] = reference["median"] - changed["median"]
            write_table(output, name + "_edges", graph_trace(model, batch, inputs, rows, settings, name, reference, masks))
            if scores:
                write_table(output, name + "_interventions", pd.concat(scores, ignore_index=True))
            if name == "stgnn_stitched":
                ig = integrated_gradients(model, saved, batch, rows, settings, steps)
                write_table(output, "integrated_gradients", ig)
            write_table(output, name + "_reference", reference)
            return dict(model=name, forecasts=len(rows), mean_crps_abs_difference=difference.mean(),
                        max_crps_abs_difference=difference.max(), mean_pmf_variation=parity.mean())

        cached(output, name + "_completed", calculate, True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--target", default="max", choices=("max", "min"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--only", nargs="+", choices=GRAPH_MODELS)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use a positive number of integration steps")
    run = args.run or args.lake / "forecast" / f"extended_probabilistic_{args.target}"
    cache = args.cache or args.lake / "forecast" / f"gnn_explainability_{args.target}"
    directory, settings = workspace(args.lake, run, cache)
    inputs = prepare(args.lake, run, directory, settings)
    print(attribute(run, inputs, directory, settings, steps=args.steps, models=args.only or GRAPH_MODELS))


if __name__ == "__main__":
    main()

