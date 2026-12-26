"""Point forecasts from Open-Meteo and native GRIB byte ranges."""

import json
import os
import threading
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .observations import run_jobs
from .store import read_json, utc

OPEN_METEO = "https://historical-forecast-api.open-meteo.com/v1/forecast"
SINGLE_RUN = "https://single-runs-api.open-meteo.com/v1/forecast"
NOAA_HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
NOAA_GEFS = "https://noaa-gefs-pds.s3.amazonaws.com"
GRIB_DECODER_LOCK = threading.Lock()
WINDOWS_DLL_DIRECTORY = None
GRIB_FIELDS = {
    ("TMP", "2 m above ground"): "temperature_2m",
    ("DPT", "2 m above ground"): "dew_point_2m",
    ("RH", "2 m above ground"): "relative_humidity_2m",
    ("UGRD", "10 m above ground"): "wind_u_10m",
    ("VGRD", "10 m above ground"): "wind_v_10m",
    ("GUST", "surface"): "wind_gusts_10m",
    ("PRES", "surface"): "surface_pressure",
    ("DSWRF", "surface"): "shortwave_radiation",
    ("DLWRF", "surface"): "longwave_radiation",
    ("TCDC", "entire atmosphere"): "cloud_cover",
    ("LCDc", "low cloud layer"): "cloud_cover_low",
    ("LCDC", "low cloud layer"): "cloud_cover_low",
    ("MCDC", "middle cloud layer"): "cloud_cover_mid",
    ("HCDC", "high cloud layer"): "cloud_cover_high",
    ("TCDC", "low cloud layer"): "cloud_cover_low",
    ("TCDC", "middle cloud layer"): "cloud_cover_mid",
    ("TCDC", "high cloud layer"): "cloud_cover_high",
    ("HPBL", "surface"): "boundary_layer_height",
    ("TMP", "surface"): "surface_temperature",
    ("TSOIL", "0-0.1 m below ground"): "soil_temperature_0_to_10cm",
    ("SOILW", "0-0.1 m below ground"): "soil_moisture_0_to_10cm",
    ("APCP", "surface"): "precipitation",
    ("SNOD", "surface"): "snow_depth",
    ("SNOWC", "surface"): "snow_cover",
    ("TMP", "850 mb"): "temperature_850hPa",
    ("UGRD", "850 mb"): "wind_u_850hPa",
    ("VGRD", "850 mb"): "wind_v_850hPa",
}


def station_points(lake, stations):
    metadata = pd.read_parquet(lake.root / "metadata/stations.parquet").set_index("station")
    return metadata.loc[list(stations)].reset_index()


def nwp_partitions(lake, frame, source, model):
    if frame.empty:
        return
    anchor = frame["init_at"].fillna(frame["valid_at"])
    for month, group in frame.groupby(anchor.dt.strftime("%Y-%m")):
        lake.write(
            f"normalized/nwp/source={source}/model={model}/month={month}/rows.parquet",
            group, ["station", "valid_at", "run_key", "member"], coalesce=True,
            merge_json=("units_json", "grib_steps_json", "zarr_arrays_json"),
        )


def open_meteo_frame(payload, points, source, model, api_model, fetched, run=None, *, native_minutes=60):
    payload = payload if isinstance(payload, list) else [payload]
    if len(payload) != len(points):
        raise ValueError(f"Open-Meteo returned {len(payload)} locations for {len(points)} stations")
    frames = []
    for position, response in enumerate(payload):
        idx = response.get("location_id", position)
        point = points.iloc[idx]
        variables = dict(response["hourly"])
        valid = utc(variables.pop("time"))
        if valid.isna().any():
            raise ValueError("Invalid forecast timestamps")
        units = response["hourly_units"].copy()
        units.pop("time", None)
        frame = pd.DataFrame(variables, dtype="float32")
        forecast_fields = sorted(set(variables) - {"terrestrial_radiation"})
        if forecast_fields:
            frame = frame.dropna(how="all", subset=forecast_fields)
        valid = valid[frame.index]
        frame["valid_at"] = valid
        frame["init_at"] = utc(run) if run else pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        if run:
            frame = frame.loc[frame["valid_at"].ge(frame["init_at"])].copy()
        frame["lead_minutes"] = ((frame["valid_at"] - frame["init_at"]).dt.total_seconds() / 60).astype("Int32")
        for height in ("10m", "850hPa"):
            speed, angle = f"wind_speed_{height}", f"wind_direction_{height}"
            if speed in frame and angle in frame:
                magnitude = frame[speed] / 3.6
                frame[f"wind_u_{height}"] = -magnitude * np.sin(np.deg2rad(frame[angle]))
                frame[f"wind_v_{height}"] = -magnitude * np.cos(np.deg2rad(frame[angle]))
                units.update({f"wind_u_{height}": "m s-1", f"wind_v_{height}": "m s-1"})
        if "temperature_2m" in frame:
            frame["temp_f"] = frame["temperature_2m"] * 1.8 + 32
        frame["station"] = point.station
        frame["model"] = model
        frame["provider_model"] = api_model
        frame["source"] = source
        frame["product"] = "single_run" if run else "stitched_forecast"
        frame["run_key"] = run or "stitched"
        frame["member"] = "ensemble_mean" if model.endswith("_mean") else "deterministic"
        frame["model_latitude"] = response["latitude"]
        frame["model_longitude"] = response["longitude"]
        frame["station_latitude"] = point.get("latitude", np.nan)
        frame["station_longitude"] = point.get("longitude", np.nan)
        frame["output_interval_minutes"] = 60
        frame["native_interval_minutes"] = native_minutes
        frame["native_grid_aligned"] = (frame.valid_at.dt.hour * 60 + frame.valid_at.dt.minute).mod(native_minutes).eq(0)
        frame["units_json"] = json.dumps({**units, "temp_f": "degF"}, sort_keys=True)
        frame["ingested_at"] = utc(fetched)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def ingest_open_meteo(lake, config, stations, *, start=None, end=None, refresh=False, only=None, single=False,
                      cycles=None, stride=None, fields=None):
    spec = config["nwp"]
    points = station_points(lake, stations)
    station_key = "_".join(points["station"])
    source = "open_meteo_single" if single else "open_meteo_history"
    jobs = []
    for model, settings in spec["single" if single else "models"].items():
        if (only and model not in only) or (not only and settings.get("optional")):
            continue
        if single:
            runs = settings["runs"]
            if cycles is not None:
                if not start or not end:
                    raise ValueError("Generated single runs require start and end dates")
                runs = [(day + pd.Timedelta(hours=hour)).strftime("%Y-%m-%dT%H:%M")
                        for day in pd.date_range(start, end, inclusive="left", freq=f"{stride or 1}D")
                        for hour in cycles]
            for run in runs:
                if (start is None or run[:10] >= start) and (end is None or run[:10] < end):
                    jobs.append((model, settings["api_model"], None, None, run))
            continue
        minimum = settings.get("start", spec["start"])
        first = pd.Timestamp(max(start, minimum) if start else minimum)
        last = pd.Timestamp(end or settings.get("end", spec["end"]))
        while first < last:
            stop = min(last, first + pd.DateOffset(months=spec["chunk_months"]))
            jobs.append((model, settings["api_model"], first, stop, None))
            first = stop

    def download(model, api_model, first, stop, run):
        token = run.replace(":", "") if run else f"{first:%Y%m%d}_{stop:%Y%m%d}"
        params = dict(
            latitude=",".join(points["latitude"].map(str)), longitude=",".join(points["longitude"].map(str)),
            elevation=",".join(["nan"] * len(points)), cell_selection="nearest",
            hourly=",".join(fields) if fields else spec["variables"],
            models=api_model, timezone="GMT", wind_speed_unit="kmh",
        )
        if run:
            params["run"] = run
        else:
            params["start_date"] = first.date().isoformat()
            params["end_date"] = (stop - pd.Timedelta(days=1)).date().isoformat()
        key = f"{model}_{token}_{station_key}"
        if fields:
            from hashlib import sha256
            key += "_" + sha256(params["hourly"].encode()).hexdigest()[:12]
        if not refresh and lake.done(source, key):
            return
        path, fetched = lake.fetch(source, SINGLE_RUN if run else OPEN_METEO, params, ext="json",
                                   refresh=refresh, validate=read_json)
        interval = spec["models"].get(model, {}).get("native_minutes", 60)
        frame = open_meteo_frame(read_json(path), points, source, model, api_model, fetched, run,
                                 native_minutes=interval)
        nwp_partitions(lake, frame, source, model)
        lake.checkpoint(source, key, rows=len(frame), model=model, start=first, end=stop, run=run)

    return run_jobs(lake, source, jobs, download, 1)


def indexed_ranges(lines, fields, *, hrrr_lead=None):
    items = []
    for line in lines:
        parts = line.strip().split(":")
        if len(parts) >= 6 and parts[1].isdigit():
            items.append((int(parts[1]), parts[3], parts[4], parts[5]))
    selected = {}
    for index, (first, code, level, step) in enumerate(items):
        variable = GRIB_FIELDS.get((code, level))
        if hrrr_lead is not None:
            if (code, level) == ("MSTAV", "0 m underground"):
                variable = "soil_moisture_availability"
            elif (code, level) == ("ASNOW", "surface"):
                variable = "snowfall_run_accumulation"
            elif (code, level) == ("TSOIL", "0 m underground"):
                variable = "soil_temperature_0cm"
            if variable == "precipitation" and hrrr_lead > 0:
                if step != f"{hrrr_lead - 1}-{hrrr_lead} hour acc fcst":
                    continue
            if variable == "snowfall_run_accumulation" and hrrr_lead > 0:
                duration = (f"{hrrr_lead // 24} day" if hrrr_lead % 24 == 0 else f"{hrrr_lead} hour")
                if step != f"0-{duration} acc fcst":
                    continue
        if variable and variable in fields:
            # Use an open-ended Range for the final message.
            end = items[index + 1][0] - 1 if index + 1 < len(items) else None
            selected.setdefault(variable, (first, end, step))
    return selected


def grib_url(model, day, cycle, lead, member, family="sfc"):
    date = f"{day:%Y%m%d}"
    if model == "hrrr":
        return f"{NOAA_HRRR}/hrrr.{date}/conus/hrrr.t{cycle:02}z.wrf{family}f{lead:02}.grib2"
    return (
        f"{NOAA_GEFS}/gefs.{date}/{cycle:02}/atmos/pgrb2ap5/"
        f"ge{member}.t{cycle:02}z.pgrb2a.0p50.f{lead:03}"
    )


def grib_points(path, points, grid_cache):
    global WINDOWS_DLL_DIRECTORY
    with GRIB_DECODER_LOCK:
        if WINDOWS_DLL_DIRECTORY is None and os.name == "nt" and os.environ.get("ECCODES_DIR"):
            dll_path = Path(os.environ["ECCODES_DIR"]) / "bin"
            if dll_path.is_dir():
                WINDOWS_DLL_DIRECTORY = os.add_dll_directory(str(dll_path))
        return _decode_points(path, points, grid_cache)


def _decode_points(path, points, grid_cache):
    import eccodes

    if isinstance(path, bytes):
        message = eccodes.codes_new_from_message(path)
    else:
        with path.open("rb") as stream:
            message = eccodes.codes_grib_new_from_file(stream)
    if message is None:
        raise ValueError("Missing selected GRIB message")
    try:
        grid = eccodes.codes_get(message, "md5GridSection")
        if grid not in grid_cache:
            grid_cache[grid] = [
                eccodes.codes_grib_find_nearest(message, point.latitude, point.longitude)[0]
                for point in points.itertuples(index=False)
            ]
        nearest = grid_cache[grid]
        values = eccodes.codes_get_elements(message, "values", [point["index"] for point in nearest])
        values = np.asarray(values, dtype=float)
        missing = eccodes.codes_get(message, "missingValue")
        values[values == missing] = np.nan
        return values, nearest, eccodes.codes_get(message, "units")
    finally:
        eccodes.codes_release(message)


def ingest_grib(lake, config, stations, model, *, start=None, end=None, refresh=False,
                stride=None, field_names=None, cycle_hours=None, forecast_hours=None, member_ids=None):
    spec = config["nwp"][model]
    points = station_points(lake, stations)
    fields = set(field_names or spec.get("fields", GRIB_FIELDS.values()))
    dates = pd.date_range(start or spec["start"], end or spec["end"],
                          inclusive="left", freq=f"{stride or spec['stride_days']}D", tz="UTC")
    cycles = cycle_hours or spec["cycles"]
    leads = forecast_hours or spec["leads"]
    members = member_ids or spec.get("members", ["deterministic"])
    source = f"noaa_{model}_grib"
    station_key = "_".join(points["station"])
    variable_key = "-".join(sorted(fields))
    from hashlib import sha256
    variable_key = sha256(variable_key.encode()).hexdigest()[:12]

    def download(day, cycle, lead, member):
        init = day + pd.Timedelta(hours=cycle)
        valid = init + pd.Timedelta(hours=lead)
        run = init.isoformat()
        key = f"{init:%Y%m%dT%H}_{lead}_{member}_{variable_key}_{station_key}"
        if not refresh and lake.done(source, key):
            return
        frame = pd.DataFrame({"station": points["station"]})
        units, steps, grid_cache = {}, {}, {}
        fetched = None
        families = ["sfc", "prs"] if model == "hrrr" else ["sfc"]
        for family in families:
            if family == "prs" and not (fields & {"temperature_850hPa", "wind_u_850hPa", "wind_v_850hPa"}):
                continue
            url = grib_url(model, day, cycle, lead, member, family)
            idx, downloaded = lake.fetch(source, url + ".idx", ext="idx", optional=(404,), refresh=refresh)
            if idx is None:
                continue
            selected = indexed_ranges(idx.read_text().splitlines(), fields - units.keys())
            for variable, (first, last, step) in selected.items():
                path, fetched = lake.fetch(source, url, headers={"Range": f"bytes={first}-{'' if last is None else last}"},
                                           ext="grib2", refresh=refresh)
                frame[variable], nearest, units[variable] = grib_points(path, points, grid_cache)
                frame["model_latitude"] = [coord["lat"] for coord in nearest]
                frame["model_longitude"] = [(coord["lon"] + 180) % 360 - 180 for coord in nearest]
                steps[variable] = step
        if not units:
            lake.log("empty", source=source, key=key, reason="No indexed variables or archive object")
            return
        if "temperature_2m" in frame:
            frame["temp_f"] = (frame["temperature_2m"] - 273.15) * 1.8 + 32
            units["temp_f"] = "degF"
        frame = frame.assign(
            init_at=init, valid_at=valid, lead_minutes=lead * 60, run_key=run, member=member,
            model=model, provider_model=model, source=source, product="native_forecast",
            ingested_at=utc(fetched), units_json=json.dumps(units, sort_keys=True),
            grib_steps_json=json.dumps(steps, sort_keys=True),
        )
        nwp_partitions(lake, frame, source, model)
        lake.checkpoint(source, key, rows=len(frame), model=model, init=init, valid=valid, member=member)

    failures = run_jobs(lake, source, product(dates[::-1], cycles, leads, members), download, 4)
    if model == "gefs":
        ensemble_statistics(lake)
    return failures


def ensemble_statistics(lake):
    """Summarize temperature across the members actually present at each point."""
    source = lake.root / "normalized/nwp/source=noaa_gefs_grib/model=gefs"
    keys = ["station", "init_at", "valid_at"]
    for path in sorted(source.glob("month=*/rows.parquet")):
        frame = pd.read_parquet(path)
        if "temp_f" not in frame:
            continue
        group = frame.groupby(keys)["temp_f"]
        statistics = group.agg(member_count="count", mean_f="mean", std_f="std")
        for percentile in (10, 50, 90):
            statistics[f"p{percentile}_f"] = group.quantile(percentile / 100)
        statistics = statistics.reset_index()
        statistics["lead_minutes"] = (
            (statistics["valid_at"] - statistics["init_at"]).dt.total_seconds() / 60
        ).astype("Int32")
        lake.write(f"derived/nwp_ensemble/model=gefs/{path.parent.name}/rows.parquet", statistics,
                   keys, replace=True)
