"""Temporal and station interventions, weather cohorts, and paired case studies."""

from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
import torch

from ..temperature import floor_argument
from . import stitched
from .extended_metrics import KEY, block_indices, paired
from .full_gnn import load, settlement_mass
from .full_gnn_nwp import HistoricalForecast, clock_features
from .full_gnn_report import ORIGINAL, LABELS, _save_plot, decorate, support
from .gnn_explainability import normalize
from .neural import TemporalModel
from .run import write

WEATHER_GROUPS = {
    "Surface temperature": ("temperature_2m",),
    "Upper-air temperature and moisture": ("temperature_850hPa", "relative_humidity_850hPa",
                                          "geopotential_height_850hPa"),
    "Wind": ("wind_speed_10m", "wind_direction_10m", "wind_u_10m", "wind_v_10m", "wind_gusts_10m",
             "wind_speed_850hPa", "wind_direction_850hPa", "wind_u_850hPa", "wind_v_850hPa"),
    "Cloud and solar": ("cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
                        "shortwave_radiation", "direct_radiation", "terrestrial_radiation"),
    "Moisture and precipitation": ("dew_point_2m", "relative_humidity_2m", "precipitation",
                                    "snow_depth", "snowfall", "soil_moisture_0_to_1cm"),
    "Pressure and boundary layer": ("surface_pressure", "boundary_layer_height"),
}


def wind_group(angle):
    return pd.cut((angle + 45) % 360, [0, 90, 180, 270, 360],
                  labels=["Northerly", "Easterly", "Southerly", "Westerly"], right=False)


def _direction(path, schema):
    if not {"wind_u_10m", "wind_v_10m"}.issubset(schema.fields):
        return np.full(len(path.values), np.nan)
    index = [schema.fields.index(name) for name in ("wind_u_10m", "wind_v_10m")]
    uv = path.values[:, 0, 0][..., index]
    available = np.isfinite(uv).all(axis=2).sum(axis=1)
    mean = np.nansum(uv, axis=1) / np.where(available[:, None] > 0, available[:, None], np.nan)
    direction = np.degrees(np.arctan2(-mean[:, 0], -mean[:, 1])) % 360
    return np.where(np.linalg.norm(mean, axis=1) > .2, direction, np.nan)


@torch.inference_mode()
def original_attention(inputs, trows, benchmark, settings, lake, batch_size):
    saved = torch.load(benchmark / "models/stgnn_stitched.pt", weights_only=False, map_location="cpu")
    model = TemporalModel(**saved["architecture"])
    model.load_state_dict(saved["state"])
    model.eval()
    # Include the original archive's start in the provider clock so historical-only
    # model channels retain the ordering and shape the baseline checkpoint learned.
    first = inputs.frame.loc[inputs.frame.day.ge(settings["start"])].iloc[[0]]
    baseline_rows = pd.concat([first, trows], ignore_index=True)
    _, weather = stitched.load(lake, baseline_rows, list(inputs.provider.schema.stations), settings)
    aux = normalize(inputs.aux[trows.index], saved["aux_mean"], saved["aux_scale"], False)
    node = inputs.history[trows.index, -1]
    state = node[:, :, [0, 3, 4]].copy()
    state[:, :, 0] = (state[:, :, 0] - 60) / 20
    state = torch.from_numpy(np.concatenate([np.nan_to_num(state), np.isfinite(node[:, :, :1])], axis=-1))
    future = normalize(weather.station_state[1:], saved["future_mean"], saved["future_scale"])
    traces = dict(attention=[], node_embedding=[])
    for at in inputs.batches(np.arange(len(trows)), batch_size):
        history = normalize(inputs.history[trows.index.to_numpy()[at]], saved["means"], saved["scales"])
        _, trace = model(history, aux[at], future[at], state[at], trace=True)
        for field in traces:
            traces[field].append(trace[field].numpy())
    return {field: np.concatenate(blocks) for field, blocks in traces.items()}


def retrospective(trows, benchmark, raw):
    one = trows.drop_duplicates("day").set_index("day")
    temp = np.stack(one.retro_temp_f)
    valid = np.isfinite(temp)
    peak = np.where(valid, temp, -np.inf).argmax(1)
    trends = temp[:, 3:] - temp[:, :-3]
    events = pd.DataFrame(index=one.index)
    events["observed_peak_hour"] = np.where(valid.sum(1) >= 16, peak, np.nan)
    events["rapid_warming"] = (trends >= 10).any(1)
    events["rapid_cooling"] = (trends <= -10).any(1)
    events["season"] = one.season
    nwp = pd.DataFrame(raw)
    events = events.join(nwp.set_index("day"))
    events["unexpected_peak_timing"] = (events.observed_peak_hour - events.forecast_peak_hour).abs() >= 4
    events["high_trajectory_nwp_disagreement"] = events.trajectory_spread.ge(5)
    events["large_stitched_nwp_error"] = events.stitched_error.ge(6)
    # Score the actual initialized raw comparison only where a day-ahead forecast exists.
    archived = pd.read_parquet(benchmark / "scores.parquet", columns=[*KEY, "model", "absolute_error"])
    name = "raw_initialized_blend_full_trajectory"
    raw_error = archived.loc[archived.model.eq(name)].merge(trows.loc[trows.slot.lt(0), KEY], on=KEY)
    raw_error = raw_error.sort_values("issue_at").drop_duplicates("day").set_index("day").absolute_error
    events["large_raw_initialized_nwp_error"] = raw_error.ge(6).reindex(events.index)
    return events.reset_index()


def nwp_day_cases(inputs, trows):
    schema, rows = inputs.provider.schema, []
    if "temperature_2m" not in schema.fields:
        return [dict(day=day, forecast_peak_hour=np.nan, stitched_error=np.nan, trajectory_spread=np.nan)
                for day in trows.day.unique()]
    f = schema.fields.index("temperature_2m")
    day_rows = trows.loc[(trows.start_at - trows.issue_at) == pd.Timedelta(hours=1)]
    for ids in inputs.batches(day_rows.index.to_numpy(), 128):
        subset = trows.loc[ids]
        path = inputs.provider.get(subset)
        temperatures = np.where(path.settlement_day[:, :, None], path.values[:, 0, :, :, f], np.nan)
        observed = np.isfinite(temperatures)
        model_max = np.where(observed, temperatures, -np.inf).max(axis=1)
        model_max[observed.sum(axis=1) < 16] = np.nan
        count = observed.sum(axis=-1)
        mean = np.nansum(temperatures, axis=-1) / np.where(count, count, np.nan)
        peak = np.where(np.isfinite(mean), mean, -np.inf).argmax(axis=1)
        best = np.max(np.where(np.isfinite(model_max), model_max, -np.inf), axis=1)
        worst = np.min(np.where(np.isfinite(model_max), model_max, np.inf), axis=1)
        spread = np.where(np.isfinite(model_max).sum(axis=1) >= 2, (best - worst) * 1.8, np.nan)
        size = np.isfinite(model_max).sum(axis=1)
        maximum = np.nansum(model_max, axis=1) / np.where(size, size, np.nan) * 1.8 + 32
        for day, actual, h, cover, max_f, d in zip(subset.day, subset.actual, peak, (count > 0).sum(1), maximum, spread):
            rows.append(dict(day=day, forecast_peak_hour=h if cover >= 16 else np.nan,
                             stitched_error=abs(actual - max_f), trajectory_spread=d))
    return rows


def regime_skill(trows, scores, events, settings, bias):
    base = scores.loc[scores.model.eq(ORIGINAL)]
    keys = trows[KEY + ["regimes"]]
    left = base.merge(keys, on=KEY).merge(events, on=["day", "season"])
    full = scores.loc[scores.model.eq("full_gnn")]
    window = pd.Index(trows.day.unique())
    draws = block_indices(window, settings)
    results = []
    legacy = ("clear_radiational_heating", "persistent_cloud", "cold_front_proxy", "warm_front_proxy",
              "marine_influence", "sea_breeze_proxy", "high_nwp_disagreement", "rapid_temperature_change")
    flags = ("rapid_warming", "rapid_cooling", "high_trajectory_nwp_disagreement", "unexpected_peak_timing",
             "large_stitched_nwp_error", "large_raw_initialized_nwp_error")
    for name in legacy:
        cohort = left.loc[left.regimes.fillna("").str.split(",").map(lambda tags: name in tags)]
        results.extend(dict(row, regime=name) for row in paired(cohort, full, window, draws))
    for name in flags:
        cohort = left.loc[left[name].eq(True)]
        results.extend(dict(row, regime=name) for row in paired(cohort, full, window, draws))
    results.extend(dict(row, regime=row["window"]) for row in paired(left, full, window, draws, group="season"))
    return pd.DataFrame(results).drop(columns="window").assign(nwp_bias=bias)


def temporal_and_spatial(trows, traces, original, forecast_wind, geo, output, bias):
    station_count = len(geo)
    attention = np.stack(traces.attention).reshape(len(trows), station_count)
    temporal = np.stack(traces.temporal).reshape(len(trows), station_count, 24)
    embeddings = np.stack(traces.node_embedding).reshape(len(trows), station_count, -1)
    # Aggregate temporal pooling weights with the spatial pooling weights for the same issuance.
    contribution = np.einsum("nsh,ns->nh", temporal, attention)
    table = pd.DataFrame(contribution, index=trows.index, columns=np.arange(1, 25)).assign(slot=trows.slot)
    hourly = table.groupby("slot").mean()
    t = hourly.rename_axis(columns="forecast_hour").stack().rename("attention").reset_index()
    central = pd.DataFrame(temporal[:, 0], columns=np.arange(1, 25)).assign(slot=trows.slot.to_numpy())
    central = central.groupby("slot").mean().rename_axis(columns="forecast_hour").stack().rename("attention").reset_index()
    write(output, "temporal_attention", pd.concat([t.assign(scope="Spatial-weighted"), central.assign(scope="Central Park")])
          .assign(nwp_bias=bias))
    fig = go.Figure(go.Heatmap(x=list(hourly.columns), y=hourly.index, z=hourly.to_numpy(), colorscale="Viridis"))
    fig.update_layout(title="Forward-hour attention by forecast issuance",
                      xaxis_title="Forecast hour after issuance", yaxis_title="Issuance hour relative to target day (ET)")
    _save_plot(output, "temporal_attention", decorate(fig, bias))
    observed = pd.Series(wind_group(trows.KNYC__wind_from_deg), index=trows.index).astype("string")
    observed = observed.mask(trows.KNYC__wind_kt.lt(3), "Calm")
    wind = pd.Series(wind_group(forecast_wind), index=trows.index).astype("string")
    spatial = []
    meta = trows[KEY + ["slot", "season", "regimes"]].assign(observed_wind=observed, forecast_wind=wind)
    for name, weights in (("full_gnn", attention), (ORIGINAL, original["attention"])):
        wide = meta.assign(**dict(zip(geo.station, weights.T)))
        spatial.append(wide.melt(id_vars=list(meta), var_name="station", value_name="attention").assign(model=name))
    station = pd.concat(spatial, ignore_index=True)
    groups = [("Issuance hour", "slot"), ("Observed wind", "observed_wind"), ("Forecast +1h wind", "forecast_wind"),
              ("Season", "season"), ("Weather regime", "regime")]
    summaries = []
    for label, field in groups:
        frame = station
        if field == "regime":
            frame = station.assign(regime=station.regimes.str.split(",")).explode("regime")
            frame = frame.loc[frame.regime.ne("")]
        summary = frame.groupby(["model", "station", field], as_index=False, observed=True).attention.agg(["mean", "size"])
        summaries.append(summary.rename(columns={field: "group", "mean": "attention", "size": "issues"})
                         .assign(condition=label, group=lambda x: x.group.astype(str)))
    write(output, "station_attention", pd.concat(summaries, ignore_index=True).assign(nwp_bias=bias))
    means = station.groupby(["model", "station"], as_index=False).attention.mean().merge(geo, on="station")
    fig = make_subplots(rows=1, cols=2, subplot_titles=[LABELS[ORIGINAL], LABELS["full_gnn"]])
    for col, name in enumerate((ORIGINAL, "full_gnn"), 1):
        batch = means.loc[means.model.eq(name)]
        fig.add_scatter(x=batch.longitude, y=batch.latitude, mode="markers+text", text=batch.station,
                        textposition="top center", marker=dict(size=9 + 100 * batch.attention, color=batch.attention,
                                                               coloraxis="coloraxis"), col=col, row=1, showlegend=False)
        fig.update_xaxes(title="Longitude", range=[geo.longitude.min() - .12, geo.longitude.max() + .12],
                         col=col, row=1)
        fig.update_yaxes(title="Latitude", range=[geo.latitude.min() - .12, geo.latitude.max() + .12],
                         scaleanchor="x" if col == 1 else "x2",
                         scaleratio=1 / np.cos(np.deg2rad(geo.latitude.mean())), col=col, row=1)
    fig.update_layout(title="Station attention around Central Park", coloraxis=dict(colorscale="Viridis", colorbar_title="Weight"))
    _save_plot(output, "station_attention_map", decorate(fig, bias))
    pca = []
    sample = np.linspace(0, len(trows) - 1, min(len(trows), 2000), dtype=int)
    for name, embedded in (("full_gnn", embeddings), (ORIGINAL, original["node_embedding"])):
        reduced = PCA(n_components=2).fit_transform(embedded[sample].reshape(len(sample) * station_count, -1))
        pca.append(pd.DataFrame(dict(model=name, station=np.tile(geo.station, len(sample)), pc1=reduced[:, 0],
                                     pc2=reduced[:, 1], slot=np.repeat(trows.slot.to_numpy()[sample], station_count))))
    write(output, "station_pca", pd.concat(pca, ignore_index=True).assign(nwp_bias=bias))
    return attention


@torch.inference_mode()
def interventions(inputs, trows, model, features, saved, settings, config):
    """Score perturbations on whole sampled test dates. Permute paths within season and slot."""
    calendar = trows.day.unique()
    rng = np.random.default_rng(settings["seed"])
    days = rng.choice(calendar, size=min(config["interpretation_days"], len(calendar)), replace=False)
    selected = trows.loc[trows.day.isin(days) & ((trows.slot % 3 == 0) | trows.checkpoint.eq("endpoint"))].copy()
    ids = selected.index.to_numpy()
    schema = inputs.provider.schema
    stored = features.stats["weather"][2]
    interventions = [("Forecast hour occlusion", str(h + 1), (slice(None), slice(None), h, slice(None), slice(None)))
                     for h in range(24)]
    interventions += [("Variable occlusion", name, (slice(None), slice(None), slice(None), slice(None), f))
                      for f, name in enumerate(schema.fields) if stored[:, f].any()]
    interventions += [("NWP model removal", name, (slice(None), slice(None), slice(None), m, slice(None)))
                      for m, name in enumerate(schema.models) if stored[m].any()]
    groups = [(name, [schema.fields.index(f) for f in fields if f in schema.fields])
              for name, fields in WEATHER_GROUPS.items()]
    groups = [(name, f) for name, f in groups if f and stored[:, f].any()]
    stations = [(s, name) for s, name in enumerate(schema.stations) if s > 0]
    donor = np.arange(len(selected))
    for group in selected.groupby(["season", "slot"]).indices.values():
        if len(group) > 1:
            shuffled = rng.permutation(group)
            donor[shuffled] = np.roll(shuffled, 1)
    details = []

    def loss(q, sub):
        actual = sub.actual.to_numpy()
        _, mass = settlement_mass(q.numpy() * saved["scale"] + saved["center"], floor_argument(sub, settings["target"], settings["measurement_slack_f"]), settings)
        grid = support(settings)
        cdf = mass.cumsum(axis=1)
        values = ((cdf[:, :-1] - (actual[:, None] <= grid[:-1])) ** 2).sum(axis=1)
        median = grid[(cdf < .5).sum(axis=1).clip(max=len(grid) - 1)]
        return values, median

    for pos in inputs.batches(np.arange(len(ids)), config["batch_size"]):
        sub = selected.iloc[pos]
        take = ids[pos]
        path = inputs.provider.get(sub)
        swapped = inputs.provider.get(selected.iloc[donor[pos]])
        batch = features.batch(take)
        baseline, median = loss(model(*batch), sub)

        def record(experiment, name, q):
            error, point = loss(q, sub)
            details.append(sub[KEY + ["slot"]].assign(experiment=experiment, feature=name,
                                                        crps_change=error - baseline, median_shift_f=point - median))

        for experiment, name, index in interventions:
            changed = path.values.copy()
            changed[index] = np.nan
            record(experiment, name, model(*features.batch(take, override=replace(path, values=changed))))
        for name, columns in groups:
            changed = path.values.copy()
            changed[..., columns] = swapped.values[..., columns]
            record("Grouped permutation", name, model(*features.batch(take, override=replace(path, values=changed))))
        for index, name in stations:
            active = torch.ones((len(take), len(schema.stations)), dtype=torch.bool)
            active[:, index] = False
            record("Station removal", name, model(*batch, active=active))
    return pd.concat(details, ignore_index=True)


def cases(inputs, trows, scores, pmfs, attention, original, output, settings, bias):
    joint = scores.loc[scores.model.eq("full_gnn"), KEY + ["crps"]].merge(
        scores.loc[scores.model.eq(ORIGINAL), KEY + ["crps"]], on=KEY, suffixes=("_full", "_original"))
    joint["gain"] = joint.crps_original - joint.crps_full
    daily = joint.groupby("day").gain.mean()
    best, worst = daily.idxmax(), daily.idxmin()
    chosen = [(best, joint.loc[joint.day.eq(best)].gain.idxmax(), "Largest mean daily gain"),
              (worst, joint.loc[joint.day.eq(worst)].gain.idxmin(), "Largest mean daily loss")]
    grid = support(settings)
    schema = inputs.provider.schema
    summaries = []
    for date, index, title in chosen:
        key = joint.loc[index]
        i = np.flatnonzero(trows.day.eq(date) & trows.issue_at.eq(key.issue_at))[0]
        issue = trows.iloc[[i]]
        row = issue.iloc[0]
        paths = inputs.provider.get(issue)
        hours = pd.to_datetime(paths.valid_at[0], utc=True).tz_convert("America/New_York")
        fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]],
                            subplot_titles=["Observed and model temperature paths (°F)",
                                            "Integer-degree settlement probability", "Station attention"])
        real_time = pd.date_range(row.start_at, periods=len(row.retro_temp_f), freq="h").tz_convert("America/New_York")
        fig.add_scatter(x=real_time, y=row.retro_temp_f, name="Observed KNYC (retrospective)", line=dict(color="black"),
                        row=1, col=1)
        if "temperature_2m" in schema.fields:
            f = schema.fields.index("temperature_2m")
            for m, name in enumerate(schema.models):
                values = paths.values[0, 0, :, m, f]
                if np.isfinite(values).any():
                    fig.add_scatter(x=hours, y=values*1.8 + 32, name=name, mode="lines", row=1, col=1)
        for name in ("full_gnn", ORIGINAL):
            p = pmfs[name][i]
            if (p > 0).any():
                fig.add_bar(x=grid[p > 0], y=p[p > 0], name=LABELS[name], row=2, col=1)
            weights = attention[i] if name == "full_gnn" else original["attention"][i]
            fig.add_bar(x=list(schema.stations), y=weights, name=LABELS[name], showlegend=False, row=2, col=2)
        fig.add_vline(x=row.actual, line_color="black", row=2, col=1)
        fig.update_layout(title=f"{date} · {title} · Issued {row.issue_at.tz_convert('America/New_York'):%H:%M %Z}",
                          height=700, barmode="group")
        file = f"case_{date}"
        _save_plot(output, file, decorate(fig, bias))
        summaries.append(dict(day=date, issue_at=row.issue_at, label=title, day_mean_gain=daily[date],
                              issuance_gain=key.gain, actual_f=row.actual, artifact=file + ".html", nwp_bias=bias))
    write(output, "cases", pd.DataFrame(summaries))


def coverage(inputs, trows, config):
    provider = inputs.provider
    schema = provider.schema
    count = np.zeros((len(schema.stations), len(schema.models), len(schema.fields)), dtype="int64")
    wind = []
    historical = isinstance(provider, HistoricalForecast)
    if historical:
        valid, *_ = clock_features(trows, 24)
        weights = np.bincount(provider.positions(valid).ravel(), minlength=len(provider.clock))
        for positions in inputs.batches(np.flatnonzero(weights), 512):
            count += np.einsum("tsmv,t->smv", np.isfinite(provider.grid[positions]), weights[positions])
    for ids in inputs.batches(trows.index.to_numpy(), config["batch_size"]):
        path = provider.get(trows.loc[ids], 1 if historical else 24)
        if not historical:
            count += path.mask.sum(axis=(0, 2))
        wind.append(_direction(path, schema))
    index = pd.MultiIndex.from_product([schema.stations, schema.models, schema.fields],
                                       names=["station", "model", "variable"])
    table = pd.DataFrame({"observed": count.ravel(), "possible": len(trows) * 24}, index=index).reset_index()
    table["availability"] = table.observed / table.possible
    table["unit"] = table.variable.map(dict(zip(schema.fields, schema.units)))
    return table, np.concatenate(wind)


def diagnose(inputs, geo, benchmark, output, trows, scores, pmfs, settings, config, lake):
    bias = inputs.provider.bias
    traces = pd.read_parquet(output / "full_gnn_traces.parquet")
    traces = trows[KEY].merge(traces, on=KEY, validate="one_to_one")
    weather, wind = coverage(inputs, trows, config)
    write(output, "trajectory_coverage", weather.assign(nwp_bias=bias))
    events = retrospective(trows, benchmark, nwp_day_cases(inputs, trows))
    write(output, "weather_days", events.assign(nwp_bias=bias))
    write(output, "regime_skill", regime_skill(trows, scores, events, settings, bias))
    original = original_attention(inputs, trows, benchmark, settings, lake, config["batch_size"])
    attention = temporal_and_spatial(trows, traces, original, wind, geo, output, bias)
    cases(inputs, trows, scores, pmfs, attention, original, output, settings, bias)
    model, features, saved = load(output / "models/full_gnn.pt", inputs)
    perturbation = interventions(inputs, trows, model, features, saved, settings, config)
    write(output, "interventions", perturbation.assign(nwp_bias=bias))
    from .gnn_explainability import summarize_delta

    summary = summarize_delta(perturbation, settings, ["experiment", "feature"], metric="crps_change",
                              calendar=trows.day.unique())
    median = perturbation.assign(abs_shift=perturbation.median_shift_f.abs()).groupby(
        ["experiment", "feature", "day"]).abs_shift.mean().groupby(level=(0, 1)).mean()
    summary = summary.join(median.rename("mean_abs_median_shift_f"), on=["experiment", "feature"])
    write(output, "intervention_summary", summary.assign(nwp_bias=bias))
    stations = perturbation.loc[perturbation.experiment.eq("Station removal")].merge(
        trows[KEY + ["regimes"]], on=KEY, validate="many_to_one")
    stations = stations.assign(regime=stations.regimes.fillna("").str.split(",")).explode("regime")
    stations = stations.loc[stations.regime.ne("")]
    conditioned = summarize_delta(stations, settings, ["regime", "feature"], metric="crps_change",
                                  calendar=trows.day.unique())
    write(output, "station_removal_regimes", conditioned.assign(nwp_bias=bias))
