"""Indexed GRIB2 selection and point extraction for native CONUS runs."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import records, station_metadata

VARIABLES = {
    "TMP": "temperature_2m", "DPT": "dew_point_2m", "RH": "relative_humidity_2m",
    "MAXT": "maximum_temperature_2m", "TMAX": "maximum_temperature_2m",
    "MINT": "minimum_temperature_2m", "TMIN": "minimum_temperature_2m",
    "TCDC": "cloud_cover", "LCD": "cloud_cover_low", "MCDC": "cloud_cover_mid",
    "HCDC": "cloud_cover_high", "WIND": "wind_speed_10m", "WDIR": "wind_direction_10m",
    "UGRD": "wind_u_10m", "VGRD": "wind_v_10m", "GUST": "wind_gusts_10m",
    "APCP": "precipitation", "POP": "precipitation", "POZP": "precipitation",
    "DSWRF": "shortwave_radiation", "PRES": "surface_pressure", "PRMSL": "sea_level_pressure",
    "LAND": "land_mask", "HGT": "grid_elevation",
}
EXTREMES = {"maximum_temperature_2m", "minimum_temperature_2m"}
STEP = re.compile(r"(?:(\d+)-)?(\d+)\s+(hour|day|min(?:ute)?)(?:s)?\s+(.+?\s+)?fcst", re.I)
PERCENTILE = re.compile(r"(\d+(?:\.\d+)?)%\s+level")
PROBABILITY = re.compile(r"prob\s+([<>]=?)\s*(-?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class Message:
    first: int
    last: int
    field: str
    variable: str
    statistic: str
    quantile: float | None
    threshold: float | None
    comparison: str | None
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    valid_at: pd.Timestamp


def index_messages(index, size, init, lead, family, scope):
    parts = [line.split(":") for line in index.splitlines() if line.strip()]
    if not parts or any(len(item) < 6 or not item[1].isdigit() for item in parts):
        raise ValueError("Invalid NOAA GRIB index")
    offsets = [int(item[1]) for item in parts] + [size]
    if offsets[0] != 0 or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Invalid or non-increasing GRIB byte offsets")
    valid = init + pd.Timedelta(hours=lead)
    for item, (first, next_first) in zip(parts, zip(offsets, offsets[1:])):
        _, _, date, code, level, step, *extra = item
        if date != f"d={init:%Y%m%d%H}":
            raise ValueError(f"GRIB index date {date} does not match {init}")
        variable = VARIABLES.get(code)
        if not variable:
            continue
        if code in {"TMP", "DPT", "RH", "MAXT", "MINT", "TMAX", "TMIN"} and level != "2 m above ground":
            continue
        if code in {"WIND", "WDIR", "UGRD", "VGRD", "GUST"} and level not in {"10 m above ground", "surface"}:
            continue
        if code in {"PRES", "HGT"} and level != "surface":
            continue
        stat, quantile, threshold, comparison = ("mean" if family == "qmd" else "deterministic"), None, None, None
        annotations = ":".join(extra)
        if match := PERCENTILE.search(annotations):
            stat, quantile = "quantile", float(match[1]) / 100
        elif match := PROBABILITY.search(annotations):
            stat, threshold, comparison = "probability", float(match[2]), match[1]
        elif "std" in (step + annotations).lower():
            stat = "stddev"
        elif code == "POP":
            stat = "probability"
        if annotations and stat == "deterministic" and "ens mean" not in annotations.lower():
            # Keep plain deterministic guidance and an explicitly identified ensemble mean.
            continue
        if "ens mean" in annotations.lower():
            stat = "mean"
        start, end = pd.NaT, pd.NaT
        if match := STEP.search(step):
            unit = {"hour": "h", "day": "D"}.get(match[3].lower(), "min")
            message_valid = init + pd.Timedelta(int(match[2]), unit=unit)
            if message_valid != valid:
                # Some S3 files carry ancillary messages for a different valid time.
                continue
            if match[1] is not None:
                start, end = init + pd.Timedelta(int(match[1]), unit=unit), valid
                operation = (match[4] or "").lower()
                if code == "TMP":
                    if "max" in operation or ("stddev" in operation and end.hour == 6):
                        variable = "maximum_temperature_2m"
                    elif "min" in operation or ("stddev" in operation and end.hour == 18):
                        variable = "minimum_temperature_2m"
        elif step not in {"anl", "analysis"}:
            continue
        if scope == "extremes" and variable not in EXTREMES:
            continue
        if scope == "temperature" and variable not in (EXTREMES | {"temperature_2m"}):
            continue
        native = f"{code}:{level}:{step}:{annotations.rstrip(':')}"
        yield Message(first, next_first - 1, native, variable, stat, quantile, threshold, comparison, start, end, valid)


def batches(messages, limit=16 * 2**20):
    """Coalesce adjacent selected messages without fetching omitted grid fields."""
    batch = []
    for message in messages:
        if batch and (message.first != batch[-1].last + 1 or message.last - batch[0].first + 1 > limit):
            yield batch
            batch = []
        batch.append(message)
    if batch:
        yield batch


def initialize_eccodes():
    global DLL_DIRECTORY
    if os.name == "nt" and os.environ.get("ECCODES_DIR") and DLL_DIRECTORY is None:
        DLL_DIRECTORY = os.add_dll_directory(str(Path(os.environ["ECCODES_DIR"]) / "bin"))
    import eccodes

    return eccodes


DLL_DIRECTORY = None


class Decoder:
    def __init__(self, points, *, neighbors=False, land_mask=None, elevation=None, geography=None):
        self.codes = initialize_eccodes()
        self.points = list(points.itertuples(index=False))
        self.neighbors = neighbors
        self.cache = {}
        self.masks = self.constant(land_mask)
        self.elevation = self.constant(elevation)
        self.geography = geography

    def constant(self, path):
        if path is None:
            return {}
        with path.open("rb") as stream:
            handle = self.codes.codes_grib_new_from_file(stream)
            if handle is None:
                raise ValueError(f"Empty static GRIB grid {path}")
            try:
                return {self.codes.codes_get(handle, "md5GridSection"): self.codes.codes_get_values(handle)}
            finally:
                self.codes.codes_release(handle)

    def metadata(self, handle, grid):
        codes = self.codes
        if grid not in self.cache:
            size = codes.codes_get(handle, "DxInMetres") / 1000 if codes.codes_is_defined(handle, "DxInMetres") else np.nan
            mask, topo = self.masks.get(grid), self.elevation.get(grid)
            cells = []
            for point in self.points:
                nearest = codes.codes_grib_find_nearest(handle, point.latitude, point.longitude, npoints=4)
                candidates = sorted(nearest, key=lambda cell: (cell["distance"], cell["index"]))
                def is_land(cell):
                    if mask is not None:
                        return bool(mask[cell["index"]] >= .5)
                    if self.geography is not None:
                        return self.geography.land(round((cell["lon"] + 180) % 360 - 180, 7), round(cell["lat"], 7))
                    return None

                flags = {cell["index"]: is_land(cell) for cell in candidates}
                land = [cell for cell in candidates if flags[cell["index"]] is True]
                chosen = (land or candidates)[0]
                selected = [chosen, *(cell for cell in candidates if cell != chosen)] if self.neighbors else [chosen]
                method = "nearest_land_of_four" if land else (
                    "nearest_mask_no_land_candidate" if any(flag is not None for flag in flags.values())
                    else "nearest_mask_unavailable")
                for rank, cell in enumerate(selected):
                    index = cell["index"]
                    cells.append(dict(station_metadata(point), grid_id=grid, grid_rank=rank, grid_index=index,
                                      grid_latitude=cell["lat"], grid_longitude=(cell["lon"] + 180) % 360 - 180,
                                      grid_distance_km=cell["distance"], grid_resolution_km=size,
                                      grid_is_land=flags[index], grid_land_basis=(
                                          "matching_static_grid" if mask is not None else "esa_worldcover_2021"
                                          if flags[index] is not None else None),
                                      grid_elevation_m=np.nan if topo is None else topo[index],
                                      extraction=method if rank == 0 else "neighbor_of_station"))
            self.cache[grid] = cells
        return self.cache[grid]

    def decode(self, payload, batch, info):
        codes, rows = self.codes, []
        origin = batch[0].first
        for item in batch:
            raw = payload[item.first - origin:item.last - origin + 1]
            if not raw.startswith(b"GRIB") or not raw.endswith(b"7777"):
                raise ValueError(f"Invalid GRIB message at byte {item.first}")
            handle = codes.codes_new_from_message(raw)
            try:
                grid = codes.codes_get(handle, "md5GridSection")
                cells = self.metadata(handle, grid)
                values = codes.codes_get_elements(handle, "values", [cell["grid_index"] for cell in cells])
                unit = codes.codes_get(handle, "units")
                missing = codes.codes_get(handle, "missingValue")
                for cell, value in zip(cells, values):
                    if value == missing or not np.isfinite(value):
                        continue
                    converted, normalized, threshold_unit = units(item, value, unit)
                    rows.append(dict(info, **cell, variable=item.variable, valid_at=item.valid_at,
                                     window_start=item.window_start, window_end=item.window_end,
                                     lead_minutes=int((item.valid_at - info["init_at"]).total_seconds() // 60),
                                     native_field=item.field, message_offset=item.first, statistic=item.statistic, quantile=item.quantile,
                                     comparison=item.comparison, threshold=item.threshold, threshold_unit=threshold_unit,
                                     native_value=value, native_unit=unit, value=converted, unit=normalized))
            finally:
                codes.codes_release(handle)
        return rows


def units(item, value, unit):
    temperature = item.variable in (EXTREMES | {"temperature_2m", "dew_point_2m"})
    if item.statistic == "probability":
        # GRIB probability templates use values of 0–100 while ecCodes may report the parameter's unit.
        return value, "percent", "K" if temperature else unit
    if temperature and unit == "K":
        return value * 1.8 if item.statistic == "stddev" else (value - 273.15) * 1.8 + 32, "degF", None
    return value, "percent" if unit == "%" else unit, None


def extract(client, obj, info, decoder, scope, *, download, budget):
    index = client.index(obj)
    selected = list(index_messages(index, obj.size, obj.init, obj.lead, obj.product, scope))
    size = sum(item.last - item.first + 1 for item in selected)
    if not download or not budget.reserve(size):
        return None, size
    rows = []
    for batch in batches(selected):
        payload = client.range(obj, batch[0].first, batch[-1].last)
        rows.extend(decoder.decode(payload, batch, info))
    return records(rows), size
