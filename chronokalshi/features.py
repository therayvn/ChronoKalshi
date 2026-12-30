"""Causal station and graph features, plus separate retrospective targets."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .store import months, utc
from .temperature import HIGH_COLUMNS, TEMPERATURE_COLUMNS, running_high

OBS_COLUMNS = [
    "temp_f", "dewpoint_f", "rh_pct", "wind_kt", "wind_from_deg", "gust_kt",
    "station_pressure_inhg", "slp_hpa", "altimeter_inhg", "visibility_mi", "precip_1min_in",
]
MINUTE_SOURCES = ("noaa_asos_minute", "iem_minute")
SOURCES = ("noaa_ghcnh", "iem_metar", *MINUTE_SOURCES)
CONTEXT_COLUMNS = ["precip_1h_in", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4"]


def read_files(paths, columns=None):
    blocks = []
    for path in paths:
        reader = pq.ParquetFile(path)
        included = None if columns is None else [c for c in columns if c in reader.schema_arrow.names]
        blocks.append(reader.read(columns=included).to_pandas())
    if not blocks:
        return pd.DataFrame(columns=columns)
    result = pd.concat(blocks, ignore_index=True)
    return result if columns is None else result.reindex(columns=columns)


def read_observations(root, stations, start, stop, variables=OBS_COLUMNS, sources=SOURCES):
    root = Path(root)
    selected_months = [f"{day:%Y-%m}" for day, _ in months(start.date().isoformat(), (stop.ceil("D")).date().isoformat())]
    results = []
    temperature = TEMPERATURE_COLUMNS if "KNYC" in stations and "temp_f" in variables else ()
    cols = list(dict.fromkeys(["observed_at", "received_at", "record_id", *variables, *temperature]))
    for source in sources:
        for station in stations:
            paths = [root / f"normalized/observations/source={source}/station={station}/month={m}/rows.parquet"
                     for m in selected_months]
            frame = read_files((path for path in paths if path.exists()), cols)
            if not frame.empty:
                frame = frame.loc[frame["observed_at"].between(start, stop, inclusive="left")].copy()
                frame["station"] = station
                frame["source"] = source
                results.append(frame)
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=[*cols, "station", "source"])


def station_reports(rows, station, *, research_event_time=False):
    report = rows.loc[rows["station"].eq(station)].copy()
    if report.empty:
        return report
    report["priority"] = report["source"].map({name: i for i, name in enumerate(SOURCES)})
    report["available_at"] = report["observed_at"]
    if not research_event_time:
        receipt = utc(report["received_at"]).fillna(report["observed_at"])
        report["available_at"] = report["observed_at"].where(report["observed_at"].ge(receipt), receipt)
    if "station_pressure_inhg" in report:
        report["pressure_hpa"] = report["station_pressure_inhg"] * 33.8638867
    return report


def exact_observations(rows, station, *, research_event_time=False):
    """Merge same-time retrospective values by source precedence."""
    report = station_reports(rows, station, research_event_time=research_event_time)
    if report.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="timestamp"), columns=OBS_COLUMNS)
    report = report.sort_values(["observed_at", "priority", "record_id"], ascending=[True, False, True])
    grouped = report.groupby("observed_at", sort=True)
    value_columns = [column for column in [*OBS_COLUMNS, *CONTEXT_COLUMNS, "pressure_hpa"] if column in report]
    result = grouped[value_columns].first()
    for column in value_columns:
        present = report.loc[report[column].notna()]
        result[column + "_available_at"] = present.groupby("observed_at")["available_at"].first()
    if "temp_f" in result:
        present = report.loc[report["temp_f"].notna()]
        result["temp_source"] = present.groupby("observed_at")["source"].first()
    result.index.name = "timestamp"
    return result


def solar_elevation(times, latitude, longitude):
    hour = times.hour.to_numpy() + times.minute.to_numpy() / 60
    angle = 2 * np.pi / 365.2425 * (times.dayofyear.to_numpy() - 1 + (hour - 12) / 24)
    equation = 229.18 * (0.000075 + 0.001868 * np.cos(angle) - 0.032077 * np.sin(angle)
                         - 0.014615 * np.cos(2 * angle) - 0.040849 * np.sin(2 * angle))
    declination = (
        0.006918 - 0.399912 * np.cos(angle) + 0.070257 * np.sin(angle)
        - 0.006758 * np.cos(2 * angle) + 0.000907 * np.sin(2 * angle)
        - 0.002697 * np.cos(3 * angle) + 0.00148 * np.sin(3 * angle)
    )
    ha = np.deg2rad((hour * 60 + equation + 4 * longitude) / 4 - 180)
    lat = np.deg2rad(latitude)
    return np.rad2deg(np.arcsin(np.clip(
        np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(ha), -1, 1,
    )))


def weather_day(index):
    return index.tz_convert("Etc/GMT+5").strftime("%Y-%m-%d")


def causal_report_samples(reports, column, grid):
    """Resolve source priority only among reports eligible at each minute."""
    if reports.empty or column not in reports:
        return pd.DataFrame(index=grid, columns=[column, "source"]).assign(
            observed_at=pd.Series(pd.NaT, index=grid, dtype="datetime64[ns, UTC]"))
    rows = reports.loc[reports[column].notna(), [column, "observed_at", "available_at", "priority", "source", "record_id"]].copy()
    rows["eligible_minute"] = rows["available_at"].dt.ceil("min")
    rows = rows.sort_values(["eligible_minute", "observed_at", "priority", "record_id"],
                            ascending=[True, False, False, True]).drop_duplicates("eligible_minute")
    rows = rows.loc[rows["observed_at"].eq(rows["observed_at"].cummax())].copy()
    best_priority = rows.groupby("observed_at", sort=False)["priority"].cummax()
    rows = rows.loc[rows["priority"].eq(best_priority)].drop_duplicates(["observed_at", "priority"])
    return rows.set_index("eligible_minute")[[column, "observed_at", "source"]].reindex(grid)


def causal_samples(exact, column, grid):
    if column not in exact or exact[column].dropna().empty:
        return pd.Series(np.nan, index=grid), pd.Series(pd.NaT, dtype="datetime64[ns, UTC]", index=grid)
    rows = exact[[column, column + "_available_at"]].dropna().reset_index()
    rows["eligible_minute"] = rows[column + "_available_at"].dt.ceil("min")
    rows = rows.sort_values(["eligible_minute", "timestamp"]).drop_duplicates("eligible_minute", keep="last")
    # A late older report cannot displace an already eligible newer measurement.
    rows = rows.loc[rows["timestamp"].eq(rows["timestamp"].cummax())].set_index("eligible_minute")
    return rows[column].reindex(grid), rows["timestamp"].reindex(grid)


def build_station(exact, station, grid, lookbacks, max_age, minute_max_age, *, reports=None):
    features = {}
    physical = ["temp_f", "dewpoint_f", "pressure_hpa", "wind_kt", "wind_from_deg", "rh_pct",
                "gust_kt", "visibility_mi", "precip_1min_in", "precip_1h_in"]
    samples = {}
    for column in [*physical, *CONTEXT_COLUMNS[1:]]:
        stream = causal_report_samples(reports, column, grid) if reports is not None else None
        by_arrival, measured = (stream[column], stream["observed_at"]) if stream is not None else causal_samples(exact, column, grid)
        age = (pd.Series(grid, index=grid) - measured.ffill()).dt.total_seconds() / 60
        limit = max_age
        if column == "temp_f":
            source = stream["source"].ffill() if stream is not None else measured.map(exact.get("temp_source", {})).ffill()
            limit = np.where(source.isin(MINUTE_SOURCES), minute_max_age, max_age)
            features["temp_source"] = source.where(age.le(limit))
            temp_measured = measured
        if column == "precip_1min_in":
            limit = minute_max_age
        state = by_arrival.ffill().where(age.le(limit))
        features[column] = state.astype("string" if column.startswith("skyc") else "float32")
        features[column + "_age_min"] = age.astype("float32")
        samples[column] = by_arrival.where(~measured.duplicated())
    features["temp_missing"] = features["temp_f"].isna()
    features["temp_observed_exactly"] = temp_measured.eq(pd.Series(grid, index=grid))
    angle = np.deg2rad(features["wind_from_deg"])
    features["wind_u_mps"] = -features["wind_kt"] * 0.514444 * np.sin(angle)
    features["wind_v_mps"] = -features["wind_kt"] * 0.514444 * np.cos(angle)
    for component in ("wind_u_mps", "wind_v_mps"):
        features[component] = features[component].mask(features["wind_kt"].eq(0), 0)
    for width in lookbacks:
        for column in ("temp_f", "dewpoint_f", "pressure_hpa", "wind_kt"):
            features[f"{column}_change_{width}m"] = features[column] - features[column].shift(width)
        change = features["wind_from_deg"] - features["wind_from_deg"].shift(width)
        features[f"wind_dir_change_{width}m"] = ((change + 180) % 360 - 180).astype("float32")
        rolling = samples["temp_f"].rolling(f"{width}min", min_periods=1)
        for name, series in (("mean", rolling.mean()), ("min", rolling.min()), ("max", rolling.max()),
                             ("std", rolling.std()), ("count", rolling.count())):
            features[f"temp_{name}_{width}m"] = series.astype("float32")
    for width in (5, 15, 60):
        temperature = features["temp_f"]
        features[f"temp_acceleration_{width}m"] = ((temperature - 2 * temperature.shift(width)
                                                   + temperature.shift(2 * width)) / width**2)
        features[f"temp_ewm_{width}m"] = samples["temp_f"].ewm(halflife=width, ignore_na=False).mean().astype("float32")
    local = grid.tz_convert("America/New_York")
    phase = 2 * np.pi * (local.hour + local.minute / 60) / 24
    annual = 2 * np.pi * (local.dayofyear - 1) / 365.2425
    features["local_time_sin"], features["local_time_cos"] = np.sin(phase), np.cos(phase)
    features["season_sin"], features["season_cos"] = np.sin(annual), np.cos(annual)
    features["solar_elevation_deg"] = solar_elevation(grid, station.latitude, station.longitude)
    features["daylight"] = features["solar_elevation_deg"] > -0.833
    if station.station == "KNYC":
        day = weather_day(grid)
        clock = grid.tz_convert("Etc/GMT+5")
        features["minutes_to_climate_day_end"] = 1440 - clock.hour * 60 - clock.minute
        measurement_days = temp_measured.dt.tz_convert("Etc/GMT+5").dt.strftime("%Y-%m-%d")
        eligible = samples["temp_f"].where(measurement_days.eq(day))
        if reports is None:
            features["running_max_f"] = eligible.groupby(day).cummax().groupby(day).ffill()
        else:
            highs = running_high(reports, pd.DataFrame({"day": day, "issue_at": grid}, index=grid))
            features.update({column: highs[column] for column in HIGH_COLUMNS})
            features["running_max_f"] = highs[HIGH_COLUMNS[0]]
    result = pd.DataFrame(features, index=grid)
    result.index.name = "timestamp"
    result["station"] = station.station
    return result


def edge_features(origin, destination, edge, lookbacks):
    angle = np.deg2rad(edge.bearing_deg)
    u, v = origin["wind_u_mps"], origin["wind_v_mps"]
    du, dv = destination["wind_u_mps"], destination["wind_v_mps"]
    along = u * np.sin(angle) + v * np.cos(angle)
    speed, dest_speed = np.hypot(u, v), np.hypot(du, dv)
    values = {
        "origin": edge.origin, "destination": edge.destination,
        "temp_delta_f": destination["temp_f"] - origin["temp_f"],
        "dewpoint_delta_f": destination["dewpoint_f"] - origin["dewpoint_f"],
        "pressure_delta_hpa": destination["pressure_hpa"] - origin["pressure_hpa"],
        "wind_alignment": ((u * du + v * dv) / (speed * dest_speed).where(speed.gt(0) & dest_speed.gt(0))).clip(-1, 1),
        "origin_wind_edge_cosine": (along / speed.where(speed.gt(0))).clip(-1, 1),
        "projected_wind_mps": along,
        "advection_minutes": edge.distance_km * 1000 / along.where(along.ge(0.5)) / 60,
    }
    for width in lookbacks:
        name = f"temp_f_change_{width}m"
        values[f"tendency_delta_f_{width}m"] = destination[name] - origin[name]
    return pd.DataFrame(values, index=origin.index).reset_index()


def regional_features(frames, stations, edges, lookbacks):
    all_temps = pd.concat({sid: table["temp_f"] for sid, table in frames.items()}, axis=1)
    anchor = "KNYC"
    data = {"regional_temp_spread_f": all_temps.max(axis=1) - all_temps.min(axis=1),
            "stations_present": all_temps.count(axis=1)}
    geo = stations.set_index("station").reindex(all_temps.columns)
    for label, field, a, b in (
        ("urban_rural", "urbanization_group", "urban", "rural"),
        ("coastal_inland", "exposure_group", "coastal", "inland"),
    ):
        data[f"{label}_spread_f"] = all_temps.loc[:, geo[field].eq(a)].mean(axis=1) - all_temps.loc[:, geo[field].eq(b)].mean(axis=1)
    origin = edges.loc[edges["origin"].eq(anchor)].set_index("destination").reindex(all_temps.columns)
    xy = origin[["east_km", "north_km"]].fillna(0).to_numpy()
    x = np.column_stack([np.ones(len(xy)), xy])
    good = all_temps.notna().to_numpy()
    lhs = np.einsum("ti,ij,ik->tjk", good, x, x)
    rhs = all_temps.fillna(0).to_numpy() @ x
    gradients = (np.linalg.pinv(lhs) @ rhs[..., None])[..., 0]
    valid = np.linalg.matrix_rank(lhs) == 3
    data["east_gradient_f_per_km"] = np.where(valid, gradients[:, 1], np.nan)
    data["north_gradient_f_per_km"] = np.where(valid, gradients[:, 2], np.nan)
    if anchor in frames:
        for station in all_temps:
            if station == anchor:
                continue
            data[f"{station}_minus_KNYC_f"] = all_temps[station] - all_temps[anchor]
            for width in lookbacks:
                field = f"temp_f_change_{width}m"
                data[f"{station}_minus_KNYC_tendency_{width}m"] = frames[station][field] - frames[anchor][field]
    return pd.DataFrame(data, index=all_temps.index).reset_index()


def analysis_targets(exact, a, b, horizons):
    temps = exact["temp_f"].dropna()
    base = temps.loc[(temps.index >= a) & (temps.index < b)]
    target = pd.DataFrame({"observed_at": base.index, "temp_f": base.to_numpy()})
    for minutes in horizons:
        ahead = temps.reindex(base.index + pd.Timedelta(minutes=minutes)).to_numpy()
        target[f"future_{minutes}m_f"] = ahead
        target[f"change_{minutes}m_f"] = ahead - base.to_numpy()
    return target


def reconstruction(rows, members, a, b):
    """Equal-weight, exact-minute research index with full membership."""
    included = rows.loc[rows["source"].eq("iem_minute") & rows["station"].isin(members)].dropna(subset=["temp_f"])
    values = (
        included.drop_duplicates(["observed_at", "station"])
        .pivot(index="observed_at", columns="station", values="temp_f")
        .reindex(columns=members)
    )
    values = values.loc[(values.index >= a) & (values.index < b)]
    n = values.count(axis=1)
    return pd.DataFrame({
        "event_at": values.index, "value_f": values.mean(axis=1).where(n.eq(len(members))).round(2).to_numpy(),
        "members_present": n.to_numpy(), "method": "iem_exact_minute_equal_weights_uncalibrated",
        "canonical": False,
    })


def sampled_daily(lake, target, month):
    samples = target["temp_f"].dropna()
    daily = samples.groupby(weather_day(samples.index)).agg(["max", "count"]).reset_index()
    daily.columns = ["day", "max_f", "samples"]
    daily = daily.loc[daily["day"].str.startswith(month)].assign(station="KNYC", source="sampled_observations_lst")
    if not daily.empty:
        lake.write(f"derived/targets/sampled_daily/month={month}/rows.parquet", daily, ["station", "day"])


def build_daily_targets(lake, start, end):
    """Generate the broad KNYC sampled series without materializing predictor features."""
    for first, last in months(start, end):
        a = first + pd.Timedelta(hours=5)
        b = last + pd.Timedelta(hours=5)
        records = read_observations(lake.root, ["KNYC"], a, b)
        if not records.empty:
            target = exact_observations(records, "KNYC", research_event_time=True)
            sampled_daily(lake, target, f"{first:%Y-%m}")


def build_index_reconstruction(lake, config, start, end):
    """Refresh only the optional NYC research index from exact IEM minutes."""
    members = [station for station in config["stations"] if station != "KNYC"]
    for first, last in months(start, end):
        reports = read_observations(lake.root, members, first, last, ["temp_f"], sources=("iem_minute",))
        index = reconstruction(reports, members, first, last)
        if not index.empty:
            lake.write(f"derived/index/reconstructed/month={first:%Y-%m}/rows.parquet", index, ["event_at", "method"])


def build_features(lake, config, start, end, *, resolutions=None, materialize_edges=False, materialize_targets=False):
    metadata = pd.read_parquet(lake.root / "metadata/stations.parquet")
    edges = pd.read_parquet(lake.root / "metadata/edges.parquet")
    settings = config["features"]
    stations = metadata["station"].tolist()
    lookbacks, horizons = settings["lookbacks_minutes"], settings["horizons_minutes"]
    resolutions = resolutions or [15]
    if not set(resolutions) <= set(settings["resolutions_minutes"]):
        raise ValueError(f"Unsupported resolutions: {resolutions}")
    for first, last in months(start, end):
        from_date = first - pd.Timedelta(minutes=max(max(lookbacks), 120) + 90)
        to_date = last + pd.Timedelta(minutes=max(horizons)) + pd.Timedelta(hours=5)
        rows = read_observations(lake.root, stations, from_date, to_date, [*OBS_COLUMNS, *CONTEXT_COLUMNS])
        if rows.empty:
            continue
        day = f"{first:%Y-%m}"
        target = exact_observations(rows, "KNYC", research_event_time=True)
        sampled_daily(lake, target, day)
        if materialize_targets:
            labels = analysis_targets(target, first, last, horizons)
            lake.write(f"derived/targets/trajectories/month={day}/rows.parquet", labels, ["observed_at"])
        index = reconstruction(rows, [sid for sid in stations if sid != "KNYC"], first, last)
        if not index.empty:
            lake.write(f"derived/index/reconstructed/month={day}/rows.parquet", index, ["event_at", "method"])

        grid = pd.date_range(from_date.floor("min"), last, freq="min", inclusive="left")
        for resolution in resolutions:
            sampled = grid[(grid >= first) & (grid.minute % resolution == 0)]
            station_frames = {}
            folder = f"derived/observations/minutes={resolution}/month={day}"
            for station in metadata.itertuples(index=False):
                reports = station_reports(rows, station.station)
                full = build_station(None, station, grid, lookbacks,
                                     settings["temperature_max_age_minutes"], settings["minute_max_age_minutes"], reports=reports)
                station_slice = full.loc[sampled].rename_axis("timestamp")
                station_frames[station.station] = station_slice.copy()
                lake.write(f"{folder}/station={station.station}/rows.parquet", station_slice.reset_index(),
                           ["station", "timestamp"])
            region = regional_features(station_frames, metadata, edges, lookbacks)
            lake.write(f"derived/regional/minutes={resolution}/month={day}/rows.parquet", region, ["timestamp"])
            if materialize_edges:
                for origin, group in edges.groupby("origin"):
                    dynamic = pd.concat([
                        edge_features(station_frames[edge.origin], station_frames[edge.destination], edge, lookbacks)
                        for edge in group.itertuples(index=False)
                    ], ignore_index=True)
                    lake.write(f"derived/edges/minutes={resolution}/month={day}/origin={origin}/rows.parquet",
                               dynamic, ["origin", "destination", "timestamp"])
        lake.log("derived", source="features", month=day, resolutions=resolutions, input_rows=len(rows))


def match_residuals(lake, start, end, *, tolerance_minutes=10):
    """Retrospective nearest-event match with signed verification offsets."""
    start_at, end_at = utc(start), utc(end)
    tolerance = pd.Timedelta(minutes=tolerance_minutes)
    for path in sorted((lake.root / "normalized/nwp").glob("source=*/model=*/**/rows.parquet")):
        forecasts = pd.read_parquet(path)
        forecasts = forecasts.loc[forecasts["valid_at"].between(start_at, end_at, inclusive="left")].copy()
        if forecasts.empty:
            continue
        stations = forecasts["station"].unique()
        observations = read_observations(lake.root, stations, forecasts["valid_at"].min() - tolerance,
                                         forecasts["valid_at"].max() + tolerance + pd.Timedelta(seconds=1))
        blocks = []
        columns = ["temp_f", "dewpoint_f", "rh_pct", "wind_kt", "wind_from_deg", "gust_kt", "pressure_hpa"]
        for station, group in forecasts.groupby("station"):
            exact = exact_observations(observations, station)
            observed = exact.reindex(columns=[*columns, "temp_source", "temp_f_available_at"]).dropna(subset=["temp_f"])
            observed["temp_f_available_at"] = utc(observed["temp_f_available_at"])
            observed = observed.rename(columns=lambda c: "observed_" + c).reset_index(names="verifying_observed_at")
            aligned = pd.merge_asof(
                group.sort_values("valid_at"), observed.sort_values("verifying_observed_at"),
                left_on="valid_at", right_on="verifying_observed_at", direction="nearest", tolerance=tolerance,
            )
            aligned["verification_offset_minutes"] = (
                (aligned["verifying_observed_at"] - aligned["valid_at"]).dt.total_seconds() / 60
            )
            aligned["temp_residual_available_at"] = aligned["observed_temp_f_available_at"].where(
                aligned["observed_temp_f_available_at"].ge(aligned["valid_at"]), aligned["valid_at"]
            ).where(aligned["verifying_observed_at"].notna() & aligned["init_at"].notna())
            if "temp_f" in aligned:
                aligned["temp_error_f"] = aligned["temp_f"] - aligned["observed_temp_f"]
            for variable, observation, scale, offset in (
                ("dew_point_2m", "dewpoint_f", 1.8, 32),
                ("relative_humidity_2m", "rh_pct", 1, 0),
                ("surface_pressure", "pressure_hpa", 1, 0),
            ):
                if variable not in aligned:
                    continue
                bias = offset
                factor = scale
                if aligned["product"].iloc[0] == "native_forecast":
                    if variable == "dew_point_2m":
                        bias -= 273.15 * scale
                    elif variable == "surface_pressure":
                        factor = 0.01
                aligned[f"{observation}_error"] = aligned[variable] * factor + bias - aligned[f"observed_{observation}"]
            native = aligned["product"].iloc[0] == "native_forecast"
            if {"wind_u_10m", "wind_v_10m"} <= set(aligned):
                speed = np.hypot(aligned["wind_u_10m"], aligned["wind_v_10m"]) / 0.514444
                aligned["wind_kt_error"] = speed - aligned["observed_wind_kt"]
            if "wind_direction_10m" in aligned:
                direction_error = aligned["wind_direction_10m"] - aligned["observed_wind_from_deg"]
                aligned["wind_direction_deg_error"] = (direction_error + 180) % 360 - 180
            if "wind_gusts_10m" in aligned:
                kilometers_per_hour = 1 if native else 3.6
                gust = aligned["wind_gusts_10m"] / kilometers_per_hour / 0.514444
                aligned["gust_kt_error"] = gust - aligned["observed_gust_kt"]
            blocks.append(aligned)
        out = pd.concat(blocks, ignore_index=True)
        relative = path.relative_to(lake.root / "normalized/nwp")
        lake.write(Path("derived/nwp_residuals") / relative, out, ["station", "valid_at", "run_key", "member"])
