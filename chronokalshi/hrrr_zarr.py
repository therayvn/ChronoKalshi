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


def grid_points(points):
    projection = Proj("+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +a=6371229 +b=6371229")
    x0, y0 = projection(-122.719528, 21.138123)
    x, y = projection(points["longitude"].to_numpy(), points["latitude"].to_numpy())
    columns = np.rint((x - x0) / 3000).astype(int)
    rows = np.rint((y - y0) / 3000).astype(int)
    longitude, latitude = projection(x0 + columns * 3000, y0 + rows * 3000, inverse=True)
    return rows, columns, latitude, longitude


def decode(path, metadata):
    from numcodecs import get_codec

    data = path.read_bytes()
    codec = metadata["compressor"]
    if codec:
        data = get_codec(codec).decode(data)
    return np.frombuffer(data, dtype=metadata["dtype"]).reshape(metadata["chunks"], order=metadata["order"])


def ingest_zarr(lake, config, stations, *, start, end, stride=1, field_names=None, cycles=None, refresh=False):
    points = station_points(lake, stations)
    ys, xs, latitude, longitude = grid_points(points)
    fields = field_names or list(FIELDS)
    dates = pd.date_range(start, end, inclusive="left", freq=f"{stride}D", tz="UTC")
    variable_key = hashlib.sha256(",".join(sorted(fields)).encode()).hexdigest()[:10]
    station_key = "_".join(points["station"])

    def download(day, cycle):
        init = day + pd.Timedelta(hours=cycle)
        key = f"{init:%Y%m%dT%H}_{variable_key}_{station_key}"
        if not refresh and lake.done(SOURCE, key):
            return
        prefix = f"{ROOT}/{day:%Y%m%d}/{day:%Y%m%d}_{cycle:02}z_fcst.zarr"
        path, fetched = lake.fetch(SOURCE, f"{prefix}/.zmetadata", ext="json", optional=(404,),
                                   refresh=refresh, validate=read_json)
        if path is None:
            return
        metadata = read_json(path)["metadata"]
        values, units, source_paths = {}, {}, {}
        for variable in fields:
            for field in FIELDS[variable]:
                label = f"{field}/{field}"
                if label + "/.zarray" in metadata:
                    break
            else:
                continue
            spec = metadata[label + "/.zarray"]
            time_size, y_size, x_size = spec["chunks"]
            lead_count = spec["shape"][0]
            storage = np.full((lead_count, len(points)), np.nan, dtype=np.float32)
            for iy, ix in sorted(set(zip(ys // y_size, xs // x_size))):
                select = (ys // y_size == iy) & (xs // x_size == ix)
                for it in range((lead_count + time_size - 1) // time_size):
                    block, block_at = lake.fetch(SOURCE, f"{prefix}/{label}/{it}.{iy}.{ix}", ext="blosc",
                                                 optional=(404,), refresh=refresh)
                    if block is None:
                        continue
                    fetched = max(fetched, block_at)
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
            periods = metadata[f"{field}/forecast_period/.zarray"]
            if periods["chunks"] != periods["shape"]:
                raise ValueError(f"Unexpected forecast_period layout for {field}")
            attrs = metadata[f"{field}/forecast_period/.zattrs"]
            period_path, _ = lake.fetch(SOURCE, f"{prefix}/{field}/forecast_period/0", ext="blosc", refresh=refresh)
            interval = {"hours": 60, "hour": 60, "seconds": 1 / 60, "minutes": 1}.get(attrs.get("units"))
            if interval is None:
                raise ValueError(f"Unexpected forecast_period units {attrs!r}")
            minutes = (decode(period_path, periods) * interval).astype(int)
            values[variable] = pd.DataFrame(storage, index=minutes, columns=points["station"])
            units[variable] = metadata.get(label + "/.zattrs", {}).get("units")
            source_paths[variable] = label
        if not values:
            lake.log("empty", source=SOURCE, key=key, reason="No point data")
            return
        frame = pd.concat({name: arr.stack() for name, arr in values.items()}, axis=1)
        frame.index.names = ["lead_minutes", "station"]
        frame = frame.reset_index()
        coords = pd.DataFrame({"station": points["station"], "model_latitude": latitude, "model_longitude": longitude})
        frame = frame.merge(coords, on="station").assign(
            init_at=init, run_key=init.isoformat(), member="deterministic", source=SOURCE,
            model="hrrr", provider_model="hrrr", product="native_forecast", ingested_at=utc(fetched),
        )
        frame["valid_at"] = init + pd.to_timedelta(frame["lead_minutes"], unit="min")
        if "temperature_2m" in frame:
            frame["temp_f"] = (frame["temperature_2m"] - 273.15) * 1.8 + 32
            units["temp_f"] = "degF"
        frame["units_json"] = json.dumps(units, sort_keys=True)
        frame["zarr_arrays_json"] = json.dumps(source_paths, sort_keys=True)
        nwp_partitions(lake, frame, SOURCE, "hrrr")
        lake.checkpoint(SOURCE, key, rows=len(frame), model="hrrr", init=init, fields=list(values))

    return run_jobs(lake, SOURCE, product(dates[::-1], cycles or config["nwp"]["hrrr"]["cycles"]), download, 4)
