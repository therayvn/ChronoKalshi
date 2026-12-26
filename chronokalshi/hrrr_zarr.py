"""Read only the HRRR Zarr chunks intersecting the NYC station network."""

import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd
from pyproj import Proj

from .nwp import nwp_partitions, station_points
from .observations import run_jobs
from .store import read_json, utc

ROOT = "https://hrrrzarr.s3.amazonaws.com/sfc"
SOURCE = "noaa_hrrr_zarr"
FIELDS = {
    "temperature_2m": ["2m_above_ground/TMP"],
    "dew_point_2m": ["2m_above_ground/DPT"],
    "relative_humidity_2m": ["2m_above_ground/RH"],
    "wind_u_10m": ["10m_above_ground/UGRD"],
    "wind_v_10m": ["10m_above_ground/VGRD"],
    "wind_gusts_10m": ["surface/GUST"],
    "surface_pressure": ["surface/PRES"],
    "shortwave_radiation": ["surface/DSWRF", "surface/DSWRF_1hr_ave_fcst"],
    "longwave_radiation": ["surface/DLWRF", "surface/DLWRF_1hr_ave_fcst"],
    "cloud_cover": ["entire_atmosphere/TCDC", "entire_atmosphere_single_layer/TCDC"],
    "cloud_cover_low": ["low_cloud_layer/LCDC", "low_cloud_layer/TCDC"],
    "cloud_cover_mid": ["middle_cloud_layer/MCDC", "middle_cloud_layer/TCDC"],
    "cloud_cover_high": ["high_cloud_layer/HCDC", "high_cloud_layer/TCDC"],
    "boundary_layer_height": ["surface/HPBL"],
    "surface_temperature": ["surface/TMP"],
    "soil_temperature_0cm": ["0m_underground/TSOIL", "0m_underground/TMP"],
    "soil_moisture_0cm": ["0m_underground/SOILW", "0m_underground/MSTAV"],
    "precipitation": ["surface/APCP_1hr_acc_fcst", "surface/APCP"],
    "snow_depth": ["surface/SNOD"],
    "snow_cover": ["surface/SNOWC"],
    "temperature_850hPa": ["850mb/TMP"],
    "wind_u_850hPa": ["850mb/UGRD"],
    "wind_v_850hPa": ["850mb/VGRD"],
}
NATIVE_FIELDS = FIELDS | {
    "soil_moisture_availability": ["0m_underground/MSTAV"],
    "precipitation": ["surface/APCP_1hr_acc_fcst"],
    "soil_moisture_0cm": ["0m_underground/SOILW"],
}
NATIVE_UNITS = {
    "boundary_layer_height": "m",
    "precipitation": "kg m-2",
    "snow_cover": "%",
    "soil_moisture_availability": "%",
}


def grid_points(points):
    projection = Proj("+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +a=6371229 +b=6371229")
    x0, y0 = projection(-122.719528, 21.138123)
    x, y = projection(points["longitude"].to_numpy(), points["latitude"].to_numpy())
    columns = np.rint((x - x0) / 3000).astype(int)
    rows = np.rint((y - y0) / 3000).astype(int)
    longitude, latitude = projection(x0 + columns * 3000, y0 + rows * 3000, inverse=True)
    return rows, columns, latitude, longitude


def decode(data, metadata):
    from numcodecs import get_codec

    codec = metadata["compressor"]
    if codec:
        data = get_codec(codec).decode(data)
    return np.frombuffer(data, dtype=metadata["dtype"]).reshape(metadata["chunks"], order=metadata["order"])


def forecast_minutes(prefix, field, metadata, load):
    """Resolve a variable's actual lead coordinate before reading any point data."""
    key = f"{field}/forecast_period"
    spec = metadata.get(f"{key}/.zarray")
    if spec is None:
        return None
    if spec["chunks"] != spec["shape"]:
        raise ValueError(f"Unexpected forecast coordinate layout for {field}")
    data = load(f"{prefix}/{key}/0", "blosc")
    if data is None:
        return None
    units = metadata[f"{key}/.zattrs"]["units"]
    offsets = decode(data, spec)
    interval = {"hours": 60, "hour": 60, "seconds": 1 / 60, "minutes": 1}.get(units)
    if interval is None:
        raise ValueError(f"Unexpected forecast coordinate units {units!r}")
    return (offsets * interval).astype(int)


def forecast_points(init, points, grid, fields, load, *, leads=None, field_paths=FIELDS):
    """Read native positive forecast leads from Zarr for the requested stations."""
    ys, xs, latitude, longitude = grid
    prefix = f"{ROOT}/{init:%Y%m%d}/{init:%Y%m%d_%H}z_fcst.zarr"
    metadata = load(f"{prefix}/.zmetadata", "json")
    if metadata is None:
        return pd.DataFrame()
    metadata = json.loads(metadata)["metadata"]
    values, units, source_paths = {}, {}, {}
    for variable in fields:
        for field in field_paths[variable]:
            label = f"{field}/{field}"
            if label + "/.zarray" in metadata:
                break
        else:
            continue
        spec = metadata[label + "/.zarray"]
        if len(spec["shape"]) != 3:
            continue
        time_size, y_size, x_size = spec["chunks"]
        lead_count = spec["shape"][0]
        minutes = forecast_minutes(prefix, field, metadata, load)
        if minutes is None:
            continue
        if len(minutes) != lead_count or np.any(minutes <= 0) or len(np.unique(minutes)) != lead_count:
            raise ValueError(f"Invalid native lead coordinate for {field}")
        wanted = np.ones(lead_count, dtype=bool) if leads is None else np.isin(minutes, leads)
        if not wanted.any():
            continue
        time_chunks = np.unique(np.flatnonzero(wanted) // time_size)
        storage = np.full((lead_count, len(points)), np.nan, dtype=np.float32)
        for iy, ix in sorted(set(zip(ys // y_size, xs // x_size))):
            select = (ys // y_size == iy) & (xs // x_size == ix)
            for it in time_chunks:
                block = load(f"{prefix}/{label}/{it}.{iy}.{ix}", "blosc")
                if block is None:
                    continue
                data = decode(block, spec)
                count = min(time_size, lead_count - it * time_size)
                storage[it*time_size:it*time_size+count, select] = data[
                    :count, ys[select] % y_size, xs[select] % x_size
                ]
        fill = spec.get("fill_value")
        if isinstance(fill, (int, float)):
            storage[storage == fill] = np.nan
        if np.isnan(storage).all():
            continue
        values[variable] = pd.DataFrame(storage[wanted], index=minutes[wanted], columns=points["station"])
        units[variable] = metadata.get(label + "/.zattrs", {}).get("units") or NATIVE_UNITS.get(variable)
        source_paths[variable] = label
    if not values:
        return pd.DataFrame()
    frame = pd.concat({name: arr.stack().dropna() for name, arr in values.items()}, axis=1)
    frame.index.names = ["lead_minutes", "station"]
    frame = frame.reset_index()
    coords = pd.DataFrame({"station": points["station"], "model_latitude": latitude, "model_longitude": longitude})
    frame = frame.merge(coords, on="station").assign(
        init_at=init, run_key=init.isoformat(), member="deterministic", source=SOURCE,
        model="hrrr", provider_model="hrrr", product="native_forecast",
    )
    frame["valid_at"] = init + pd.to_timedelta(frame["lead_minutes"], unit="min")
    if "temperature_2m" in frame:
        frame["temp_f"] = (frame["temperature_2m"] - 273.15) * 1.8 + 32
        units["temp_f"] = "degF"
    frame["units_json"] = json.dumps(units, sort_keys=True)
    frame["zarr_arrays_json"] = json.dumps(source_paths, sort_keys=True)
    return frame


def ingest_zarr(lake, config, stations, *, start, end, stride=1, field_names=None, cycles=None, refresh=False):
    points = station_points(lake, stations)
    grid = grid_points(points)
    fields = field_names or list(FIELDS)
    dates = pd.date_range(start, end, inclusive="left", freq=f"{stride}D", tz="UTC")
    variable_key = hashlib.sha256(",".join(sorted(fields)).encode()).hexdigest()[:10]
    station_key = "_".join(points["station"])

    def download(day, cycle):
        init = day + pd.Timedelta(hours=cycle)
        key = f"{init:%Y%m%dT%H}_{variable_key}_{station_key}"
        if not refresh and lake.done(SOURCE, key):
            return
        fetched = []

        def load(url, extension):
            path, timestamp = lake.fetch(SOURCE, url, ext=extension, optional=(404,), refresh=refresh,
                                         validate=read_json if extension == "json" else None)
            if path is not None:
                fetched.append(timestamp)
                return path.read_bytes()
            return None

        frame = forecast_points(init, points, grid, fields, load)
        if frame.empty:
            lake.log("empty", source=SOURCE, key=key, reason="No point data")
            return
        frame["ingested_at"] = utc(max(fetched))
        nwp_partitions(lake, frame, SOURCE, "hrrr")
        lake.checkpoint(SOURCE, key, rows=len(frame), model="hrrr", init=init, fields=[name for name in fields if name in frame])

    return run_jobs(lake, SOURCE, product(dates[::-1], cycles or config["nwp"]["hrrr"]["cycles"]), download, 4)
