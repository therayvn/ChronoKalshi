"""Controlled retraining on the benchmark calendar with cached per-variant test forecasts."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .data import NODE
from .extended import cached
from .gnn_explainability import (MOS, mass_from_quantiles, normalize, prepare, score_mass,
                                 signature, with_normal, workspace)
from .neural import TemporalModel, _geometry, _scaled


OBS_GROUPS = {
    "Station temperature": ("temp_f", "temp_mean_15", "temp_std_15", "temp_age"),
    "Temperature tendencies": ("temp_change_60",),
    "Dew point and humidity": ("dewpoint_f", "rh_pct"),
    "Observed wind": ("wind_u", "wind_v"),
    "Observed pressure": ("pressure_hpa",),
    "Observed cloud": ("cloud",),
}
NWP_GROUPS = {
    "NWP temperature": ("temp_f", "temp_tendency_3h", "temp_tendency_24h"),
    "NWP dew point and humidity": ("dew_point_2m", "relative_humidity_2m"),
    "NWP wind": ("wind_u_10m", "wind_v_10m"),
    "NWP radiation": ("shortwave_radiation", "terrestrial_radiation"),
    "NWP cloud": ("cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"),
    "NWP boundary layer": ("boundary_layer_height",),
    "NWP stability proxy": ("850hPa_minus_2m_temperature",),
    "NWP surface temperature": ("surface_temperature", "skin_temperature", "soil_temperature_0cm"),
    "NWP soil moisture": ("soil_moisture_0_to_1cm",),
    "NWP pressure level": ("temperature_850hPa", "wind_u_850hPa", "wind_v_850hPa",
                           "relative_humidity_850hPa", "geopotential_height_850hPa"),
    "NWP surface state": ("surface_pressure", "precipitation", "snow_depth"),
}


@dataclass(frozen=True)
class Variant:
    name: str
    graph: str = "dynamic"
    nwp: str = "none"
    station: str = ""
    observed_group: str = ""
    nwp_group: str = ""
    provider: str = ""
    residual: bool = False


def designs(inputs):
    result = [
        Variant("matched_dynamic"), Variant("matched_static", "static"), Variant("matched_tcn", "tcn"),
        Variant("matched_knyc", "tcn", station="KNYC"),
        Variant("matched_nwp", nwp="core"), Variant("matched_nwp_tcn", "tcn", nwp="core"),
        Variant("matched_mos", nwp="mos"), Variant("matched_hybrid", nwp="hybrid"),
        Variant("matched_residual", nwp="hybrid", residual=True),
        Variant("matched_extended_nwp", nwp="extended"),
        Variant("matched_temperature_only", nwp="temperature"),
        Variant("matched_other_nwp", nwp="other"),
        Variant("matched_direct_nwp", nwp="direct"), Variant("matched_neighbor_nwp", nwp="neighbors"),
        Variant("matched_direct_mos", nwp="direct_mos"),
        *(Variant("graph_" + name, name) for name in
          ("uniform", "distance", "wind", "fully_connected", "local", "randomized")),
        *(Variant("without_" + station, station=station) for station in inputs.geo.station if station != "KNYC"),
        *(Variant("obs_without_" + str(i), observed_group=group) for i, group in enumerate(OBS_GROUPS)),
        Variant("without_geography", observed_group="Geographic station information"),
        Variant("without_static_edge", observed_group="Static graph edge features"),
        Variant("without_dynamic_edge", observed_group="Dynamic graph edge features"),
        Variant("without_time", observed_group="Time remaining"),
        Variant("without_running_extreme", observed_group="KNYC running daily extreme"),
    ]
    for i, (group, fields) in enumerate(NWP_GROUPS.items()):
        selected = [j for j, (_, field) in enumerate(inputs.extra_fields) if field in fields]
        if selected and np.isfinite(inputs.expanded[:, :, selected]).any():
            result.extend([Variant(f"nwp_without_{i}", nwp="remove", nwp_group=group),
                           Variant(f"nwp_only_{i}", nwp="add", nwp_group=group)])
    result.extend(Variant("nwp_provider_" + name, nwp="provider", provider=name)
                  for name in sorted({name for name, _ in inputs.nwp_fields}))
    return result


def future_for(inputs, variant):
    mode = variant.nwp
    if mode == "none":
        return inputs.nwp[:, :, :0]
    if mode == "core":
        return inputs.nwp
    if mode == "mos":
        return inputs.mos
    if mode == "hybrid":
        return np.concatenate([inputs.nwp, inputs.mos], axis=-1)
    if mode in ("direct", "neighbors", "direct_mos"):
        future = inputs.mos.copy() if mode == "direct_mos" else inputs.nwp.copy()
        nodes = slice(0, 1) if mode == "neighbors" else slice(1, None)
        future[:, nodes] = np.nan
        return future
    if mode == "provider":
        return inputs.nwp[:, :, [i for i, (model, _) in enumerate(inputs.nwp_fields) if model == variant.provider]]
    fields = NWP_GROUPS["NWP temperature"]
    if mode in ("add", "remove"):
        fields = NWP_GROUPS[variant.nwp_group]
    if mode == "other":
        fields = (*fields, *(field for _, field in inputs.extra_fields if "temperature" in field))
    if mode == "remove" and variant.nwp_group == "NWP temperature":
        fields = (*fields, *NWP_GROUPS["NWP stability proxy"])
    exclude = mode in ("remove", "other")
    columns = [i for i, (_, field) in enumerate(inputs.extra_fields)
               if field not in MOS and (mode == "extended" or (field in fields) != exclude)]
    return inputs.expanded[:, :, columns]


class ControlledGraph(TemporalModel):
    """Share the production encoder/decoder while intervening on graph aggregation."""

    def __init__(self, arch, rule, pair_edges=None, mask=None, *, hops=2):
        super().__init__(**arch)
        if hops < 1:
            raise ValueError("Graph message-passing depth must be positive")
        self.rule = rule
        self.hops = hops
        self.register_buffer("pair_edges", pair_edges)
        self.register_buffer("pair_mask", mask)
        if rule in ("uniform", "distance", "wind"):
            del self.edge_score
            del self.node_score

    def forward(self, history, aux, future, state, **kwargs):
        if self.rule in ("dynamic", "static", "tcn"):
            return super().forward(history, aux, future, state, **kwargs)
        b, t, s, f = history.shape
        encoded = history.permute(0, 2, 3, 1).reshape(b * s, f, t)
        first = self.temporal[1](self.temporal[0](encoded)[..., :t])
        second = self.temporal[3](self.temporal[2](first)[..., :t])
        temporal = (.7 * second[..., -1] + .3 * second.mean(dim=-1)).reshape(b, s, -1)
        nodes = self.nodes(torch.cat([temporal, future, self.static.expand(b, -1, -1)], dim=-1))
        center = nodes[:, 0]
        if self.pair_edges is None:
            distance = self.edges[:, 0]
            alignment = (state[..., 1:3] * self.edges[:, 1:3]).sum(dim=-1)
            logits = torch.zeros_like(alignment)
            if self.rule == "distance":
                logits = logits - distance / .35
            if self.rule == "wind":
                logits = logits - distance / .35 + alignment.clamp(-10, 10) / 4
            weights = logits.masked_fill(state[..., 3] < .5, -12.).softmax(dim=-1)
            combined = (weights.unsqueeze(-1) * nodes).sum(dim=1)
        else:
            # Destination × origin. Reuse the learned weights at every hop.
            edge = self.pair_edges
            wind = state[:, None, :, 1:3]
            projection = (wind * edge[..., 1:3]).sum(dim=-1)
            spread = state[:, None, :, 0] - state[:, :, None, 0]
            advection = torch.where(projection > .5, edge[..., 0] / projection.clamp_min(.5), 0.)
            static = edge.expand(b, -1, -1, -1)
            edge_bias = self.edge_score(torch.cat(
                [static, torch.stack([spread, projection / 10, advection], dim=-1)], dim=-1)).squeeze(-1)
            scores = self.node_score(nodes) @ nodes.transpose(1, 2) / nodes.shape[-1]**.5
            weights = ((scores + edge_bias).masked_fill(state[:, None, :, 3] < .5, -12.)
                       .masked_fill(~self.pair_mask, -torch.inf).softmax(dim=-1))
            messages = nodes
            for _ in range(self.hops):
                messages = weights @ messages
            combined = messages[:, 0]
            weights = weights[:, 0]
        return self.head(torch.cat([center, combined, aux], dim=-1)), weights


def pair_graph(stations, static, edges, rule, seed):
    count = len(stations)
    vectors = np.zeros((count, count, 4 + static.shape[1]), dtype=np.float32)
    labels = {station: j for j, station in enumerate(stations)}
    for row in edges.itertuples(index=False):
        if row.origin in labels and row.destination in labels:
            i, j = labels[row.destination], labels[row.origin]
            vectors[i, j] = [row.distance_km / 100, row.east_km / row.distance_km,
                             row.north_km / row.distance_km, row.elevation_delta_m / 100,
                             *(static[j] - static[i])]
    rng = np.random.default_rng(seed)
    scores = rng.uniform(size=(count, count)) if rule == "randomized" else vectors[..., 0].copy()
    np.fill_diagonal(scores, -1)
    reachable = np.ones((count, count), dtype=bool)
    if rule != "fully_connected":
        def adjacency(rank):
            mask = np.zeros((count, count), dtype=bool)
            # KNYC receives exactly four direct neighbors. Those nodes relay the remainder.
            mask[0, rank[0, :5]] = True
            for dest in range(1, count):
                mask[dest, rank[dest, :4]] = True
            return mask

        reachable = adjacency(np.argsort(scores, axis=1))
        if rule == "randomized":
            for _ in range(512):
                if reachable[reachable[0]].any(axis=0).all():
                    break
                scores = rng.uniform(size=(count, count))
                np.fill_diagonal(scores, -1)
                reachable = adjacency(np.argsort(scores, axis=1))
            else:
                raise ValueError("Random graph did not connect all stations to KNYC in two hops")
        else:
            indirect = np.flatnonzero(~reachable[reachable[0]].any(axis=0))
            for origin in indirect:
                via = np.flatnonzero(reachable[0] & (np.arange(count) != 0))
                nearest = via[vectors[via, origin, 0].argmin()]
                reachable[nearest, origin] = True
    return torch.from_numpy(vectors), torch.from_numpy(reachable)


def fit_variant(inputs, settings, variant, *, epochs, stride, predict_mask=None):
    started = perf_counter()
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    frame = inputs.frame
    fit = inputs.fit & ((frame.minutes_left // 60 + pd.to_datetime(frame.day).dt.day_of_year) % stride == 0)
    held = frame.split.eq("test").to_numpy() if predict_mask is None else predict_mask
    ids = np.flatnonzero(fit | inputs.calibration | held)
    fit, val = np.flatnonzero(fit[ids]), np.flatnonzero(inputs.calibration[ids])
    test = np.flatnonzero(held[ids])
    stations = [s for s in inputs.geo.station if s != variant.station] if variant.station else inputs.geo.station.tolist()
    if variant.station == "KNYC":
        stations = ["KNYC"]
    positions = [inputs.geo.station.tolist().index(s) for s in stations]
    history = inputs.history[ids][:, :, positions].copy()
    aux, state = inputs.aux[ids].copy(), inputs.state[ids][:, positions].copy()
    if variant.observed_group in OBS_GROUPS:
        fields = [NODE.index(name) for name in OBS_GROUPS[variant.observed_group]]
        history[..., fields] = np.nan
        if variant.observed_group == "Station temperature":
            state[..., 0] = 0.
        if variant.observed_group == "Observed wind":
            state[..., 1:3] = 0.
    if variant.observed_group == "Time remaining":
        aux[..., 2] = np.nan
    if variant.observed_group == "KNYC running daily extreme":
        aux[..., 4] = np.nan
    future = future_for(inputs, variant)[ids][:, positions]
    static, edge = _geometry(inputs.geo, inputs.edges, stations)
    if variant.observed_group == "Geographic station information":
        static = np.zeros_like(static)
        edge[:, 4:] = 0.
    graph_override = {}
    no_dynamic = variant.observed_group == "Dynamic graph edge features"
    if variant.observed_group == "Static graph edge features":
        graph_override = {"static_edge_input": torch.zeros_like(torch.from_numpy(edge), dtype=torch.float32)}
    fit_mask = np.zeros(len(ids), dtype=bool)
    fit_mask[fit] = True
    stats = [_scaled(block, fit_mask, axis)[1:] for block, axis in
             ((history, (0, 1, 2)), (aux, 0), (future, (0, 1)))]
    tensors = (normalize(history, *stats[0]), normalize(aux, *stats[1], missing=False),
               normalize(future, *stats[2]), torch.from_numpy(state))
    del history, aux, state, future
    levels = np.asarray(settings["quantiles"])
    level_tensor = torch.from_numpy(levels.astype("float32"))
    width = 24
    if variant.graph == "tcn" and len(stations) > 1:
        width = 17 if variant.nwp == "none" else 19
    graph = None if variant.graph == "tcn" else "static" if variant.graph == "static" else "dynamic"
    arch = dict(fields=tensors[0].shape[-1], stations=len(stations), static=static, edges=edge,
                levels=len(levels), graph=graph, future_fields=tensors[2].shape[-1], width=width)
    pair, mask = (pair_graph(stations, static, inputs.edges, variant.graph, settings["seed"])
                  if variant.graph in ("fully_connected", "local", "randomized") else (None, None))
    model = ControlledGraph(arch, variant.graph, pair, mask)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
    rows = with_normal(frame.iloc[ids], inputs)
    actual = rows.actual.to_numpy()
    base = np.zeros(len(rows))
    if variant.residual:
        # As-of station MOS temperature, past climate-day NWP extreme and observed running extreme.
        # The same raw temperature and MOS terms are supplied to both the residual and hybrid controls.
        values = np.column_stack([inputs.mos[ids, 0, 0], inputs.mos[ids, 0, 2], rows.observed_extreme])
        base = pd.DataFrame(values).max(axis=1).to_numpy() if settings["target"] == "max" else (
            pd.DataFrame(values).min(axis=1).to_numpy())
        base = np.where(np.isfinite(base), base, rows.climate_normal.to_numpy())
    labels = actual - base
    center, scale = np.mean(labels[fit]), max(np.std(labels[fit]), 1.)
    truth = torch.tensor((labels - center) / scale, dtype=torch.float32)

    def predict(idx):
        kwargs = dict(graph_override)
        if no_dynamic:
            kwargs["dynamic"] = torch.zeros((len(idx), len(stations), 3))
        return model(*(block[idx] for block in tensors), **kwargs)[0]

    def evaluate(idx):
        with torch.inference_mode():
            quantiles = torch.cat([predict(batch) for batch in np.array_split(idx, int(np.ceil(len(idx)/384)))])
        q = quantiles.numpy() * scale + center + base[idx, None]
        selected = rows.iloc[idx]
        mass = mass_from_quantiles(q, selected, settings, levels)
        return score_mass(mass, selected, settings), q.astype("float32")

    best, validation, selected_epoch = None, np.inf, 0
    for epoch in range(epochs):
        model.train()
        for batch in np.array_split(rng.permutation(fit), int(np.ceil(len(fit)/128))):
            optimizer.zero_grad()
            error = truth[batch, None] - predict(batch)
            torch.maximum(error * level_tensor, error * (level_tensor - 1)).mean().backward()
            optimizer.step()
        model.eval()
        scores, _ = evaluate(val)
        score = scores.groupby("day").crps.mean().mean()
        if score < validation:
            validation, best, selected_epoch = score, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch + 1
    if best is None:
        raise ValueError(f"{variant.name} did not complete validation")
    model.load_state_dict(best)
    infer_started = perf_counter()
    scores, quantiles = evaluate(test)
    batch_seconds = perf_counter() - infer_started
    infer_started = perf_counter()
    with torch.inference_mode():
        for _ in range(15):
            predict(test[:1])
    single_ms = (perf_counter() - infer_started) / .015
    print(f"{variant.name}: epoch {selected_epoch}, {perf_counter() - started:.1f}s", flush=True)
    return dict(scores=scores.assign(model=variant.name), quantiles=quantiles,
                metadata=dict(model=variant.name, graph=variant.graph, nwp=variant.nwp,
                    feature_group=variant.observed_group or variant.nwp_group, station=variant.station,
                    parameters=sum(p.numel() for p in model.parameters()), epoch=selected_epoch,
                    train_rows=len(fit), train_days=rows.iloc[fit].day.nunique(),
                    validation_crps=validation, seconds=perf_counter() - started,
                    train_seconds=infer_started - started - batch_seconds, batch_seconds=batch_seconds,
                    single_ms=single_ms),
                checkpoint=dict(state=best, arch=arch, normalization=stats, variant=asdict(variant),
                                center=center, scale=scale, stations=stations, levels=levels,
                                pair_edges=pair, pair_mask=mask))


def ablation_directory(directory, epochs, stride):
    return directory / f"retraining_{signature([Path(__file__)])}_epochs{epochs}_stride{stride}"


def retrain(inputs, settings, directory, *, epochs=3, stride=6, names=None):
    output = ablation_directory(directory, epochs, stride)
    output.mkdir(exist_ok=True)
    variants = designs(inputs)
    if names and set(names).difference(v.name for v in variants):
        raise ValueError("An unknown controlled variant was selected")
    for variant in variants:
        if not names or variant.name in names:
            cached(output, variant.name, lambda: fit_variant(inputs, settings, variant, epochs=epochs, stride=stride), True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--target", default="max", choices=("max", "min"))
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--stride", default=6, type=int)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.stride <= 24:
        parser.error("Use at least one epoch and a stride between 1 and 24")
    run = args.run or args.lake / "forecast" / f"extended_probabilistic_{args.target}"
    cache = args.cache or args.lake / "forecast" / f"gnn_explainability_{args.target}"
    directory, settings = workspace(args.lake, run, cache)
    inputs = prepare(args.lake, run, directory, settings)
    print(directory, flush=True)
    retrain(inputs, settings, directory, epochs=args.epochs, stride=args.stride, names=args.only)


if __name__ == "__main__":
    main()

