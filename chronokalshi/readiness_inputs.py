"""Small real-data input contracts. Label files remain separate from predictors."""

import json

import numpy as np
import pandas as pd

from .features import (MINUTE_SOURCES, build_station, edge_features, exact_observations,
                       read_files, read_observations, station_reports)
from .store import atomic, utc

NODE = ["temp_f", "dewpoint_f", "rh_pct", "wind_u_mps", "wind_v_mps", "pressure_hpa", "temp_f_change_60m",
        "temp_f_age_min", "solar_elevation_deg"]
STATIC_NODE = ["latitude", "longitude", "elevation_m", "coastline_km", "built_up_fraction", "vegetation_fraction",
               "water_fraction", "water_fraction_north", "water_fraction_east", "water_fraction_south",
               "water_fraction_west", "terrain_relief_m", "impervious_fraction"]
STATIC_EDGE = ["distance_km", "bearing_deg", "east_km", "north_km", "elevation_delta_m",
               "built_up_fraction_delta", "vegetation_fraction_delta", "water_fraction_delta", "coastline_km_delta"]
DYNAMIC_EDGE = ["temp_delta_f", "dewpoint_delta_f", "pressure_delta_hpa", "wind_alignment", "origin_wind_edge_cosine",
                "projected_wind_mps", "advection_minutes", "tendency_delta_f_60m"]
FORECAST_FIELDS = ["temp_f", "wind_u_10m", "wind_v_10m", "cloud_cover", "boundary_layer_height"]


def forecast_snapshot(forecasts, issue, end):
    """Select one coherent deterministic initialized forecast for a snapshot."""
    rows = forecasts.loc[forecasts.init_at.le(issue) & forecasts.valid_at.le(end)
                         & forecasts.valid_at.gt(issue - pd.Timedelta(days=2))
                         & forecasts.member.eq("deterministic")]
    future = rows.loc[rows.valid_at.gt(issue)].dropna(subset=["temp_f"])
    if future.empty:
        return rows.iloc[0:0]
    scores = future.groupby(["init_at", "source", "model"]).size().reset_index(name="points")
    recent = scores.loc[scores.init_at.ge(issue - pd.Timedelta(hours=24))]
    if not recent.empty:
        scores = recent
    scores = scores.assign(hrrr=scores.source.str.startswith("noaa_hrrr"))
    winner = scores.sort_values(["points", "hrrr", "init_at", "source"], ascending=[False, False, False, True]).iloc[0]
    return rows.loc[rows.init_at.eq(winner.init_at) & rows.source.eq(winner.source) & rows.model.eq(winner.model)]


def write_examples(lake, config, daily):
    root = lake.root
    geo = pd.read_parquet(root / "metadata/stations.parquet").set_index("station")
    stations = ["KNYC", *geo.index.drop("KNYC")]
    geo = geo.reindex(stations)
    edges = pd.read_parquet(root / "metadata/edges.parquet")
    for feature in ["built_up_fraction", "vegetation_fraction", "water_fraction", "coastline_km"]:
        edges[feature + "_delta"] = edges.destination.map(geo[feature]) - edges.origin.map(geo[feature])
    lookup = {name: index for index, name in enumerate(stations)}
    src, dst = edges.origin.map(lookup), edges.destination.map(lookup)
    selective = edges.groupby("destination").distance_km.rank(method="first").le(3) | edges.destination.eq("KNYC")
    assert len(edges) == 72 and len(set(zip(src, dst))) == 72 and src.ne(dst).all()
    assert geo[["latitude", "longitude", "elevation_m"]].notna().all().all()

    issues = utc(["2024-07-02T12:00Z", "2024-07-05T12:00Z", "2024-07-09T12:00Z", "2024-07-12T12:00Z"])
    cols = ["station", "init_at", "valid_at", "member", "source", "model", *FORECAST_FIELDS]
    forecasts = read_files(sorted(root.glob("normalized/nwp/source=*/model=*/month=2024-07/rows.parquet")), cols)
    settings = config["features"]
    histories, edge_histories, future_tensors, trajectories, labels, table, settlements = [], [], [], [], [], [], []
    chronos_past, chronos_future, chronos_labels, mos_verification, sources = [], [], [], [], []
    daily = daily.set_index("day")
    for issue in issues:
        before = pd.date_range(issue - pd.Timedelta(hours=23, minutes=45), issue, freq="15min")
        after = pd.date_range(issue + pd.Timedelta(minutes=15), periods=64, freq="15min")
        past_h = before[before.minute == 0]
        future_h = after[after.minute == 0]
        full_grid = pd.date_range(before[0] - pd.Timedelta(hours=73), after[-1], freq="min")
        rows = read_observations(root, stations, full_grid[0], full_grid[-1] + pd.Timedelta(minutes=1))
        frames = {}
        for station in geo.reset_index().itertuples(index=False):
            reports = station_reports(rows, station.station)
            frames[station.station] = build_station(None, station, full_grid[full_grid <= issue], [5, 15, 60, 4320],
                settings["temperature_max_age_minutes"], settings["minute_max_age_minutes"], reports=reports)
            if station.station == "KNYC" and issue == issues[0]:
                eligible = reports.loc[reports.available_at.le(issue)]
                prefix = build_station(None, station, full_grid[full_grid <= issue], [5, 15, 60, 4320],
                    settings["temperature_max_age_minutes"], settings["minute_max_age_minutes"], reports=eligible)
                pd.testing.assert_frame_equal(prefix, frames[station.station])
        histories.append(np.stack([frames[s].loc[before, NODE].to_numpy(dtype="float32") for s in stations], axis=1))
        edge_histories.append(np.stack([edge_features(frames[e.origin].loc[before], frames[e.destination].loc[before], e, [60])
                                        [DYNAMIC_EDGE].to_numpy(dtype="float32") for e in edges.itertuples(index=False)], axis=1))
        run = forecast_snapshot(forecasts, issue, after[-1])
        if run.empty:
            raise ValueError(f"No initialized forecast for sample issue {issue}")
        assert run.init_at.nunique() == 1 and run.init_at.le(issue).all()
        init = run.init_at.iloc[0]
        sources.append(dict(issue_at=str(issue), forecast_init_at=str(init), source=run.source.iloc[0], model=run.model.iloc[0]))
        forecast_station = {s: run.loc[run.station.eq(s)].drop_duplicates("valid_at").set_index("valid_at") for s in stations}
        future_tensors.append(np.stack([forecast_station[s].reindex(after)[FORECAST_FIELDS].to_numpy(dtype="float32")
                                        for s in stations], axis=1))
        native = exact_observations(rows.loc[rows.source.isin(MINUTE_SOURCES)], "KNYC", research_event_time=True).temp_f
        trajectory = native.reindex(pd.date_range(issue + pd.Timedelta(minutes=1), after[-1], freq="min"))
        labels.append(native.reindex(after).to_numpy(dtype="float32"))
        trajectories.append(trajectory.to_numpy(dtype="float32"))
        day = issue.strftime("%Y-%m-%d")
        running = frames["KNYC"].at[issue, "running_max_f"]
        final = daily.loc[day]
        settlements.append(dict(issue_at=issue, contract_day=day, cli_final_f=final.cli_final_f,
            settlement_f=final.settlement_f, running_observed_max_f=running,
            remaining_increase_from_cli_f=max(0, final.cli_final_f - running) if pd.notna(running) and pd.notna(final.cli_final_f) else np.nan,
            observed_running_above_cli=bool(running > final.cli_final_f) if pd.notna(running) and pd.notna(final.cli_final_f) else False))

        item_id = f"KNYC_{issue:%Y%m%dT%H%MZ}"
        context = pd.DataFrame({"item_id": item_id, "timestamp": past_h, "target": frames["KNYC"].loc[past_h, "temp_f"].to_numpy()})
        known = pd.DataFrame({"item_id": item_id, "timestamp": future_h})
        for station in stations:
            for field in ("temp_f", "temp_f_age_min", "dewpoint_f"):
                context[f"past_{station}_{field}"] = frames[station].loc[past_h, field].to_numpy()
            context[f"past_{station}_observed_available"] = context[f"past_{station}_temp_f"].notna().astype("int8")
            key = f"forecast_{station}_temp_f"
            context[key] = forecast_station[station].temp_f.reindex(past_h).to_numpy()
            known[key] = forecast_station[station].temp_f.reindex(future_h).to_numpy()
            context[key + "_available"] = context[key].notna().astype("int8")
            known[key + "_available"] = known[key].notna().astype("int8")
            verification = exact_observations(rows, station, research_event_time=True).temp_f.dropna()
            forecast = forecast_station[station].loc[lambda x: x.index > issue, ["temp_f", "init_at", "source", "model"]]
            if forecast.empty or verification.empty:
                continue
            matched = pd.merge_asof(forecast.reset_index().sort_values("valid_at"),
                verification.rename("verification_temp_f").rename_axis("verification_at").reset_index(),
                left_on="valid_at", right_on="verification_at", direction="nearest", tolerance=pd.Timedelta(minutes=10))
            matched["offset_min"] = (matched.verification_at - matched.valid_at).dt.total_seconds() / 60
            mos_verification.append(matched.assign(station=station, issue_at=issue,
                verification_residual_f=matched.temp_f - matched.verification_temp_f))
        chronos_past.append(context)
        chronos_future.append(known)
        chronos_labels.append(pd.DataFrame({"item_id": item_id, "timestamp": future_h, "label_temp_f": native.reindex(future_h).to_numpy()}))
        for horizon in (15, 30, 60, 120, 180, 360, 720):
            valid = issue + pd.Timedelta(minutes=horizon)
            rec = dict(issue_at=issue, horizon_min=horizon, target_station="KNYC", forecast_init_at=init,
                       nwp_source=run.source.iloc[0], nwp_model=run.model.iloc[0], running_max_f=running)
            for station in stations:
                rec.update({f"{station}_{field}": frames[station].at[issue, field] for field in NODE})
                rec[f"{station}_forecast_temp_f"] = forecast_station[station].temp_f.get(valid, np.nan)
            table.append(rec)

    def save(name, frame):
        path = root / "readiness/examples" / name
        atomic(path, lambda stage: frame.to_parquet(stage, index=False))

    tabular = pd.DataFrame(table)
    save("xgboost_lightgbm_features.parquet", tabular)
    tabular_labels = pd.DataFrame([(issue, h, labels[i][h // 15 - 1]) for i, issue in enumerate(issues)
                                  for h in (15, 30, 60, 120, 180, 360, 720)], columns=["issue_at", "horizon_min", "label_temp_f"])
    save("xgboost_lightgbm_labels.parquet", tabular_labels)
    save("knyc_daily_labels.parquet", pd.DataFrame(settlements))
    past_df, future_df = pd.concat(chronos_past, ignore_index=True), pd.concat(chronos_future, ignore_index=True)
    assert set(future_df).issubset(past_df) and not any(k.startswith("past_") for k in future_df)
    assert past_df.groupby("item_id").timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert future_df.groupby("item_id").timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    save("chronos_context.parquet", past_df)
    save("chronos_known_future.parquet", future_df)
    save("chronos_labels.parquet", pd.concat(chronos_labels, ignore_index=True))
    mos = pd.concat(mos_verification, ignore_index=True).drop_duplicates(["station", "source", "model", "init_at", "valid_at"])
    key = ["station", "source", "model", "init_at", "valid_at"]
    save("mos_forecasts.parquet", mos[[*key, "issue_at", "temp_f"]])
    save("mos_verification_labels.parquet", mos[[*key, "verification_at", "offset_min", "verification_temp_f", "verification_residual_f"]])

    x, e, f, y, minute = map(np.stack, (histories, edge_histories, future_tensors, labels, trajectories))
    assert x.shape == (4, 96, 9, len(NODE)) and e.shape == (4, 96, 72, len(DYNAMIC_EDGE))
    assert f.shape == (4, 64, 9, len(FORECAST_FIELDS)) and y.shape == (4, 64) and minute.shape == (4, 960)
    assert np.isfinite(f[..., 0]).any() and np.isfinite(y).any() and np.isfinite(x[..., 0]).any()
    assert np.isnan(f[:, np.arange(64) % 4 != 3]).all()
    tensor = dict(past_values=x, past_mask=np.isfinite(x), future_nwp=f, future_nwp_mask=np.isfinite(f),
                  issue_utc_ns=issues.as_unit("ns").asi8, station_ids=np.array(stations), node_fields=np.array(NODE),
                  nwp_fields=np.array(FORECAST_FIELDS), target_node=np.array(0))
    static_nodes = geo.reindex(columns=STATIC_NODE).to_numpy(dtype="float32")
    graph = dict(static_nodes=static_nodes, static_node_mask=np.isfinite(static_nodes), edge_index=np.stack([src, dst]),
                 static_edges=edges[STATIC_EDGE].to_numpy(dtype="float32"), past_edges=e, past_edge_mask=np.isfinite(e),
                 station_type=geo.station_type.fillna("unknown").to_numpy(dtype="str"),
                 urbanization=geo.urbanization_group.fillna("unknown").to_numpy(dtype="str"),
                 selective_edge_index=np.flatnonzero(selective), static_node_fields=np.array(STATIC_NODE),
                 static_edge_fields=np.array(STATIC_EDGE), dynamic_edge_fields=np.array(DYNAMIC_EDGE))
    for name, arrays in (("tcn_inputs", tensor), ("stgnn_inputs", {**tensor, **graph}),
                         ("knyc_trajectory_labels", dict(issue_utc_ns=tensor["issue_utc_ns"],
                            horizon_min=np.arange(15, 961, 15), native_horizon_min=np.arange(1, 961), labels_f=y,
                            label_mask=np.isfinite(y), native_labels_f=minute, native_label_mask=np.isfinite(minute)))):
        path = root / f"readiness/examples/{name}.npz"
        def write(stage):
            with stage.open("wb") as target:
                np.savez_compressed(target, **arrays)
        atomic(path, write)
    sizes = pd.DataFrame([
        ("XGBoost", "xgboost_lightgbm_features.parquet", str(tabular.shape), "KNYC per issue/horizon"),
        ("LightGBM", "xgboost_lightgbm_features.parquet", str(tabular.shape), "KNYC per issue/horizon"),
        ("Chronos", "chronos_context.parquet / chronos_known_future.parquet", f"{past_df.shape} / {future_df.shape}", "KNYC hourly, 24 past / 16 future"),
        ("TCN", "tcn_inputs.npz", str(x.shape), "sample × time × station × feature"),
        ("STGNN", "stgnn_inputs.npz", str(e.shape), f"72 directed edges, {int(selective.sum())} selective edges"),
        ("Hybrid MOS + residual", "mos_forecasts.parquet", str(mos.shape), "station/initialization/valid time; KNYC downstream"),
    ], columns=["architecture", "file", "shape", "contract"])
    manifest = dict(target="KNYC", time_axis="UTC", context_minutes=15, context_steps=96,
                    future_minutes=15, future_steps=64, sample_forecasts=sources,
                    sample_labels="Separate Parquet and NPZ files. True masks identify available source values.",
                    availability="Raw forecasts with initialization at or before issuance, archived observations use event time if receipt is absent.",
                    validation=["Forecast initialization is at or before issue in every fixture",
                                "Past KNYC features invariant when reports available after issue are removed",
                                "Chronos known-future schema excludes all observed covariates",
                                "Subhourly future NWP gaps remain masked",
                                "Full and selective graphs use identical typed node order",
                                "Native verifying trajectories and daily labels are separate from the inputs"])
    atomic(root / "readiness/examples/manifest.json", lambda stage: stage.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))
    return sizes
