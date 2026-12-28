"""Indexed GRIB2 selection and point extraction for native CONUS runs."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd
from pyproj import Proj
from requests import HTTPError

from .schema import field_selected, records, station_metadata

VARIABLES = {
    "TMP": "temperature_2m", "DPT": "dew_point_2m", "RH": "relative_humidity_2m",
    "MAXT": "maximum_temperature_2m", "TMAX": "maximum_temperature_2m",
    "MINT": "minimum_temperature_2m", "TMIN": "minimum_temperature_2m",
    "TCDC": "cloud_cover", "LCD": "cloud_cover_low", "LCDC": "cloud_cover_low", "MCDC": "cloud_cover_mid",
    "HCDC": "cloud_cover_high", "WIND": "wind_speed_10m", "WDIR": "wind_direction_10m",
    "UGRD": "wind_u_10m", "VGRD": "wind_v_10m", "GUST": "wind_gusts_10m",
    "APCP": "precipitation", "POP": "precipitation",
    "DSWRF": "shortwave_radiation", "PRES": "surface_pressure", "PRMSL": "sea_level_pressure",
    "VIS": "visibility", "CEIL": "ceiling_height", "SNOC": "snow_cover", "SNOD": "snow_depth",
    "APTMP": "apparent_temperature_2m",
    "LAND": "land_mask", "HGT": "grid_elevation",
}
EXTREMES = {"maximum_temperature_2m", "minimum_temperature_2m"}
STEP = re.compile(r"(?:(\d+)-)?(\d+)\s+(hour|day|min(?:ute)?)(?:s)?\s+(.+?\s+)?fcst", re.I)
PERCENTILE = re.compile(r"(\d+(?:\.\d+)?)%\s+level")
PROBABILITY = re.compile(r"prob\s+([<>]=?)\s*(-?\d+(?:\.\d+)?)")
MAX_MESSAGE = 32 * 2**20
CODES_LOCK = RLock()


class RangeUnavailable(ValueError):
    pass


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


def index_messages(index, size, init, lead, family, scope, selection=None):
    parts = [line.split(":") for line in index.splitlines() if line.strip()]
    if not parts or any(len(item) < 6 or not item[1].isdigit() for item in parts):
        raise ValueError("Invalid NOAA GRIB index")
    offsets = [int(item[1]) for item in parts] + [size]
    if offsets[0] != 0 or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Invalid or non-increasing GRIB byte offsets")
    for item, (first, next_first) in zip(parts, zip(offsets, offsets[1:])):
        _, _, date, code, level, step, *extra = item
        if date != f"d={init:%Y%m%d%H}":
            raise ValueError(f"GRIB index date {date} does not match {init}")
        message = select_message(first, next_first - 1, code, level, step, ":".join(extra).rstrip(":"),
                                 init, lead, family, scope, selection)
        if message is not None:
            yield message


def select_message(first, last, code, level, step, annotations, init, lead, family, scope, selection):
    valid = init + pd.Timedelta(hours=lead)
    variable = VARIABLES.get(code)
    if not variable:
        return
    if code in {"TMP", "DPT", "RH", "MAXT", "MINT", "TMAX", "TMIN", "APTMP"} and level != "2 m above ground":
        return
    if code in {"WIND", "WDIR", "UGRD", "VGRD", "GUST"} and level not in {"10 m above ground", "surface"}:
        return
    if code in {"PRES", "HGT"} and level != "surface":
        return
    if code == "CEIL" and level != "cloud ceiling":
        return
    if code == "TCDC":
        variable = {"low cloud layer": "cloud_cover_low", "middle cloud layer": "cloud_cover_mid",
                    "high cloud layer": "cloud_cover_high", "surface": "cloud_cover",
                    "entire atmosphere": "cloud_cover",
                    "entire atmosphere (considered as a single layer)": "cloud_cover"}.get(level)
        if variable is None:
            return
    stat, quantile, threshold, comparison = ("mean" if family == "qmd" else "deterministic"), None, None, None
    if match := PERCENTILE.search(annotations):
        stat, quantile = "quantile", float(match[1]) / 100
    elif match := PROBABILITY.search(annotations):
        stat, threshold, comparison = "probability", float(match[2]), match[1]
    elif "std" in (step + annotations).lower():
        stat = "stddev"
    elif code == "POP":
        stat = "probability"
    if annotations and stat == "deterministic" and "ens mean" not in annotations.lower():
        return
    if "ens mean" in annotations.lower():
        stat = "mean"
    start, end = pd.NaT, pd.NaT
    if match := STEP.search(step):
        unit = {"hour": "h", "day": "D"}.get(match[3].lower(), "min")
        message_valid = init + pd.Timedelta(int(match[2]), unit=unit)
        if message_valid != valid:
            return
        if match[1] is not None:
            start, end = init + pd.Timedelta(int(match[1]), unit=unit), valid
            operation = (match[4] or "").lower()
            if code == "TMP":
                if "max" in operation or ("stddev" in operation and end.hour == 6):
                    variable = "maximum_temperature_2m"
                elif "min" in operation or ("stddev" in operation and end.hour == 18):
                    variable = "minimum_temperature_2m"
    elif step not in {"anl", "analysis"} or lead:
        return
    if scope == "extremes" and variable not in EXTREMES:
        return
    if scope == "temperature" and variable not in (EXTREMES | {"temperature_2m"}):
        return
    if not field_selected(selection, variable, stat, quantile):
        return
    native = f"{code}:{level}:{step}:{annotations}"
    return Message(first, last, native, variable, stat, quantile, threshold, comparison, start, end, valid)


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
    def __init__(self, points, *, neighbors=False, land_mask=None, elevation=None, geography=None,
                 interpolation="nearest"):
        self.codes = initialize_eccodes()
        self.points = list(points.itertuples(index=False))
        self.neighbors = neighbors
        self.cache = {}
        self.lock = RLock()
        self.masks = self.constant(land_mask)
        self.elevation = self.constant(elevation)
        self.geography = geography
        self.interpolation = interpolation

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
        with self.lock:
            if grid not in self.cache:
                self.cache[grid] = self.build_mapping(handle, grid)
            return self.cache[grid]

    def build_mapping(self, handle, grid):
        codes = self.codes
        size = codes.codes_get(handle, "DxInMetres") / 1000 if codes.codes_is_defined(handle, "DxInMetres") else np.nan
        mask, topo = self.masks.get(grid), self.elevation.get(grid)
        cells = []
        project = None
        if self.interpolation == "bilinear" and codes.codes_get(handle, "gridType") == "lambert":
            project = Proj(proj="lcc", lon_0=codes.codes_get(handle, "LoVInDegrees"),
                           lat_1=codes.codes_get(handle, "Latin1InDegrees"),
                           lat_2=codes.codes_get(handle, "Latin2InDegrees"), R=6371229)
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
            weights = (bilinear(point, candidates, project) if project is not None
                       and not (land and any(flag is False for flag in flags.values())) else None)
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
                                  extraction=method if rank == 0 else "neighbor_of_station",
                                  weights=weights if rank == 0 else None))
        return cells

    def point_rows(self, handle, item, info):
        codes = self.codes
        init = info["init_at"]
        if (codes.codes_get(handle, "dataDate") != int(init.strftime("%Y%m%d"))
                or codes.codes_get(handle, "dataTime") != init.hour * 100 + init.minute):
            raise ValueError("GRIB reference time differs from the archive object")
        grid = codes.codes_get(handle, "md5GridSection")
        cells = self.metadata(handle, grid)
        indices = list(dict.fromkeys(index for cell in cells
                                     for index in [cell["grid_index"], *(cell["weights"] or {})]))
        values = codes.codes_get_elements(handle, "values", indices)
        missing = codes.codes_get(handle, "missingValue")
        values = {i: float(v) for i, v in zip(indices, values) if v != missing and np.isfinite(v)}
        unit = codes.codes_get(handle, "units")
        for cell in cells:
            meta = {key: value for key, value in cell.items() if key != "weights"}
            value = values.get(cell["grid_index"])
            weights = cell["weights"]
            if weights and item.statistic == "deterministic" and item.variable not in {
                    "ceiling_height", "snow_cover", "land_mask"} and weights.keys() <= values.keys():
                sample = np.array([values[i] for i in weights])
                if item.variable == "wind_direction_10m":
                    direction = np.dot(list(weights.values()), np.exp(1j * np.deg2rad(sample)))
                    if abs(direction) > 1e-8:
                        value = float(np.rad2deg(np.angle(direction)) % 360)
                        meta["extraction"] = "bilinear_circular"
                else:
                    value = float(np.dot(list(weights.values()), sample))
                    meta["extraction"] = "bilinear"
            if value is None:
                continue
            converted, normalized, threshold_unit = units(item, value, unit)
            yield dict(info, **meta, variable=item.variable, valid_at=item.valid_at,
                       window_start=item.window_start, window_end=item.window_end,
                       lead_minutes=int((item.valid_at - init).total_seconds() // 60),
                       native_field=item.field, message_offset=item.first, statistic=item.statistic, quantile=item.quantile,
                       comparison=item.comparison, threshold=item.threshold, threshold_unit=threshold_unit,
                       native_value=value, native_unit=unit, value=converted, unit=normalized)

    def decode(self, payload, batch, info):
        codes, rows = self.codes, []
        origin = batch[0].first
        for item in batch:
            raw = payload[item.first - origin:item.last - origin + 1]
            if not raw.startswith(b"GRIB") or not raw.endswith(b"7777"):
                raise ValueError(f"Invalid GRIB message at byte {item.first}")
            with CODES_LOCK:
                handle = codes.codes_new_from_message(raw)
                try:
                    rows.extend(self.point_rows(handle, item, info))
                finally:
                    codes.codes_release(handle)
        return rows


def bilinear(point, neighbors, project):
    """Find an enclosing rectangular stencil in the native projected grid."""
    x, y = project(point.longitude, point.latitude)
    corners = [(cell["index"], *project(cell["lon"], cell["lat"])) for cell in neighbors]
    xs = sorted(corner[1] for corner in corners)
    ys = sorted(corner[2] for corner in corners)
    left, right = np.mean(xs[:2]), np.mean(xs[2:])
    bottom, top = np.mean(ys[:2]), np.mean(ys[2:])
    if right - left < 1 or top - bottom < 1 or not (left <= x <= right and bottom <= y <= top):
        return None
    fx, fy = (x - left) / (right - left), (y - bottom) / (top - bottom)
    weights = {}
    quadrants = set()
    for index, cx, cy in corners:
        east, north = cx > (left + right) / 2, cy > (bottom + top) / 2
        quadrants.add((east, north))
        weights[index] = (fx if east else 1 - fx) * (fy if north else 1 - fy)
    return weights if len(quadrants) == 4 else None


def units(item, value, unit):
    temperature = item.variable in (EXTREMES | {"temperature_2m", "dew_point_2m", "apparent_temperature_2m"})
    if item.statistic == "probability":
        # GRIB probability templates use values of 0–100 while ecCodes may report the parameter's unit.
        threshold_unit = "K" if temperature else unit
        if item.variable == "precipitation" and unit in {"kg m**-2", "kg m-2", "mm"}:
            threshold_unit = "mm"
        return value, "percent", threshold_unit
    if temperature and unit == "K":
        return value * 1.8 if item.statistic == "stddev" else (value - 273.15) * 1.8 + 32, "degF", None
    if item.variable in {"precipitation", "snow_depth"}:
        if unit == "m":
            return (value * 1000, "mm", None) if item.variable == "precipitation" else (value, "m", None)
        if unit in {"kg m**-2", "kg m-2", "mm"} and item.variable == "precipitation":
            return value, "mm", None
    if item.variable in {"surface_pressure", "sea_level_pressure"} and unit == "Pa":
        return value / 100, "hPa", None
    if item.variable in {"wind_speed_10m", "wind_gusts_10m"} and unit in {"m s**-1", "m s-1", "m/s"}:
        return value * 3.6, "km/h", None
    if item.variable == "shortwave_radiation" and unit in {"W m**-2", "W m-2"}:
        return value, "W/m²", None
    if item.variable == "wind_direction_10m" and unit.lower() in {"degree true", "degrees true", "degree"}:
        return value % 360, "°", None
    return value, "percent" if unit == "%" else unit, None


GRIB_CODES = {
    (0, 0, 0): "TMP", (0, 0, 4): "MAXT", (0, 0, 5): "MINT", (0, 0, 6): "DPT",
    (0, 0, 21): "APTMP", (0, 1, 1): "RH", (0, 1, 8): "APCP", (0, 1, 11): "SNOD",
    (0, 1, 42): "SNOC", (0, 2, 0): "WDIR", (0, 2, 1): "WIND", (0, 2, 2): "UGRD",
    (0, 2, 3): "VGRD", (0, 2, 22): "GUST", (0, 3, 0): "PRES", (0, 3, 1): "PRMSL", (0, 3, 5): "CEIL",
    (0, 4, 7): "DSWRF", (0, 4, 192): "DSWRF", (0, 6, 1): "TCDC",
    (0, 6, 3): "LCD", (0, 6, 4): "MCDC", (0, 6, 5): "HCDC",
    (0, 19, 0): "VIS",
}


def unindexed_message(codes, handle, first, length, obj, scope, selection):
    def get(key, default=None):
        return codes.codes_get(handle, key) if codes.codes_is_defined(handle, key) else default

    code = GRIB_CODES.get(tuple(get(k) for k in ("discipline", "parameterCategory", "parameterNumber")))
    if code is None:
        return
    surface = get("typeOfFirstFixedSurface", "")
    level = {"sfc": "surface", "clc": "cloud ceiling", "msl": "mean sea level"}.get(surface, str(surface))
    if codes.codes_get_long(handle, "typeOfFirstFixedSurface") == 215:
        level = "cloud ceiling"
    level_kind = get("typeOfLevel", "")
    if level_kind == "heightAboveGround":
        level = f"{get('level')} m above ground"
    elif level_kind in {"surface", "cloudCeiling"}:
        level = {"surface": "surface", "cloudCeiling": "cloud ceiling"}[level_kind]
    elif level_kind in {"lowCloudLayer", "middleCloudLayer", "highCloudLayer", "atmosphereSingleLayer"}:
        level = {"lowCloudLayer": "low cloud layer", "middleCloudLayer": "middle cloud layer",
                 "highCloudLayer": "high cloud layer", "atmosphereSingleLayer": "entire atmosphere"}[level_kind]

    lead_unit = {0: "minute", 1: "hour", 2: "day"}.get(get("stepUnits", 1))
    if lead_unit is None:
        return
    step_type = get("stepType", "instant")
    end, start = get("endStep"), get("startStep")
    if start is None or end is None:
        return
    step = f"{end} {lead_unit} fcst"
    if start != end:
        kind = {"accum": "acc", "avg": "ave"}.get(step_type, step_type)
        step = f"{start}-{end} {lead_unit} {kind} fcst"
    annotation = ""
    if get("percentileValue") is not None:
        annotation = f"{get('percentileValue')}% level"
    elif get("probabilityType") is not None:
        kind = get("probabilityType")
        if kind not in (0, 1, 3, 4):
            return
        bound = "Lower" if kind in (0, 3) else "Upper"
        threshold = get(f"scaledValueOf{bound}Limit") * 10.0 ** -get(f"scaleFactorOf{bound}Limit")
        comparison = "<" if kind in (0, 4) else ">"
        annotation = f"prob {comparison}{threshold:.12f}".rstrip("0").rstrip(".")
    elif get("derivedForecast") == 2:
        annotation = "ens std dev"
    elif get("derivedForecast") == 0 and obj.product == "qmd":
        annotation = "ens mean"
    elif get("perturbationNumber") is not None or get("derivedForecast") not in (None, 0):
        return
    return select_message(first, first + length - 1, code, level, step, annotation, obj.init,
                          obj.lead, obj.product, scope, selection)


def stream_object(client, obj, info, decoder, scope, selection, budget, telemetry):
    telemetry.update(transfer="full_stream", selected_bytes=obj.size)
    if not budget.reserve(obj.size):
        return None
    rows, fields = [], set()
    with client.stream(obj) as body:
        offset = 0
        while offset < obj.size:
            header = body.read(16)
            length = int.from_bytes(header[8:16], "big")
            if not header.startswith(b"GRIB") or len(header) != 16 or header[7] != 2 or not (
                    20 <= length <= min(MAX_MESSAGE, obj.size - offset)):
                raise ValueError(f"Invalid GRIB2 header at {offset} for {obj.url}")
            message = header + body.read(length - 16)
            if len(message) != length or not message.endswith(b"7777"):
                raise ValueError(f"Incomplete GRIB2 message at {offset} for {obj.url}")
            telemetry["payload_bytes"] += length
            with CODES_LOCK:
                handle = decoder.codes.codes_new_from_message(message)
                try:
                    item = unindexed_message(decoder.codes, handle, offset, length, obj, scope, selection)
                    if item is not None:
                        fields.add(f"{item.variable}/{item.statistic}")
                        rows.extend(decoder.point_rows(handle, item, info))
                finally:
                    decoder.codes.codes_release(handle)
            offset += length
        if body.read(1):
            raise ValueError(f"GRIB response exceeded its listed length for {obj.url}")
    telemetry["fields"] = ",".join(sorted(fields))
    return records(rows)


def extract(client, obj, info, decoder, scope, *, download, budget, selection=None, telemetry=None):
    telemetry = {} if telemetry is None else telemetry
    telemetry.update(payload_bytes=0, selected_bytes=0, fields="", transfer="ranges")
    try:
        index = client.index(obj) if not getattr(obj, "unindexed", False) else None
    except HTTPError as exc:
        if exc.response is None or exc.response.status_code not in (403, 404, 410):
            raise
        index = None
    if index is not None:
        selected = list(index_messages(index, obj.size, obj.init, obj.lead, obj.product, scope, selection))
        size = sum(item.last - item.first + 1 for item in selected)
        telemetry.update(fields=",".join(sorted({f"{item.variable}/{item.statistic}" for item in selected})),
                         selected_bytes=size)
        if not download or not budget.reserve(size):
            return None, size
        rows = []
        try:
            for batch in batches(selected):
                first, last = batch[0].first, batch[-1].last
                if last - first + 1 > MAX_MESSAGE:
                    raise ValueError(f"GRIB range exceeds the configured message bound for {obj.url}")
                payload = client.range(obj, first, last)
                telemetry["payload_bytes"] += len(payload)
                rows.extend(decoder.decode(payload, batch, info))
            return records(rows), size
        except RangeUnavailable:
            pass
    telemetry.update(transfer="full_stream", selected_bytes=obj.size)
    frame = stream_object(client, obj, info, decoder, scope, selection, budget, telemetry) if download else None
    return frame, obj.size
