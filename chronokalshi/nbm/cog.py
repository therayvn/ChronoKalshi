"""Bounded range reads of NOAA's lower-precision cloud-optimized GeoTIFF mirror."""

import io
import re

import numpy as np
import pandas as pd

from .schema import COG, provenance, records, station_metadata, version

BASE_FIELDS = {
    "temp": ("temperature_2m", "degF"), "dewpoint": ("dew_point_2m", "degF"),
    "maxt": ("maximum_temperature_2m", "degF"), "mint": ("minimum_temperature_2m", "degF"),
    "rh": ("relative_humidity_2m", "percent"), "sky": ("cloud_cover", "percent"),
    "winddir": ("wind_direction_10m", "degree"), "windspd": ("wind_speed_10m", "kn"),
    "windgust": ("wind_gusts_10m", "kn"),
    "dswrf": ("shortwave_radiation", "W m-2"),
}
EXTREMES = {"maxt", "mint"}
TEMPERATURE = {"temp", *EXTREMES}
PROB = re.compile(r"prob(maxt18|mint18|temp|dewpoint|windspd|windgust)(gte|lte|gt|lt)(m?\d+)")
STAT = re.compile(r"(maxt18|mint18|temp|dewpoint|windspd|windgust|sky|rh)(p?stddev|pmean|p\d+)")


def fields(name, product, scope):
    comparison, threshold, quantile = None, None, None
    stat = "deterministic"
    hours = 18 if name.startswith(("maxt", "mint")) else None
    if name in {"maxtempstddev", "mintempstddev"}:
        base, stat, hours = name[:4], "stddev", 18
    elif match := PROB.fullmatch(name):
        base = match[1].removesuffix("18")
        hours = 18 if base in EXTREMES else None
        stat, comparison = "probability", {"gt": ">", "lt": "<", "gte": ">=", "lte": "<="}[match[2]]
        threshold = float(match[3].replace("m", "-"))
    elif match := STAT.fullmatch(name):
        base = match[1].removesuffix("18")
        stat = "stddev" if match[2].endswith("stddev") else "mean" if match[2] == "pmean" else "quantile"
        if stat == "quantile":
            quantile = int(match[2][1:]) / 100
    else:
        base = name
    if base not in BASE_FIELDS or (scope == "extremes" and base not in EXTREMES
                                  or scope == "temperature" and base not in TEMPERATURE):
        return None
    is_qmd = name.startswith(("maxt18", "mint18", "prob")) or (stat in {"mean", "quantile"} or "pstddev" in name)
    if (product == "cog_qmd") != is_qmd:
        return None
    variable, unit = BASE_FIELDS[base]
    return dict(variable=variable, unit="percent" if stat == "probability" else unit,
                statistic=stat, comparison=comparison, threshold=threshold,
                threshold_unit=unit if threshold is not None else None, quantile=quantile), hours


def prefix(init):
    scheduled, _ = version(init)
    bucket_version = "5.0" if scheduled.startswith("5.0.") else scheduled
    return f"blendv{bucket_version}/conus/{init:%Y/%m/%d/%H00}/"


def search_prefixes(init, product, scope):
    root = prefix(init)
    if product == "cog_qmd" and scope == "extremes":
        return [root + field for field in ("maxt18", "mint18", "probmaxt18", "probmint18")]
    if scope in {"extremes", "temperature"}:
        fields_to_find = ["maxt", "mint", "temp"] if scope == "temperature" else ["maxt", "mint"]
        return [root + field for field in fields_to_find + (
            ["probmaxt18", "probmint18", "probtemp"] if product == "cog_qmd" else [])]
    return [root]


def forecast_window(name, valid, hours):
    if hours is None:
        return pd.NaT, pd.NaT
    # Deterministic NDFD-style extrema use the 00/12 UTC representative time.
    # The QMD extrema filenames carry their true 06/18 UTC window end.
    if name in {"maxt", "mint", "maxtempstddev", "mintempstddev"} and valid.hour in (0, 12):
        valid += pd.Timedelta(hours=6)
    return valid - pd.Timedelta(hours=hours), valid


class RangeCache:
    PAGE = 16 * 1024

    def __init__(self, client, obj, budget):
        self.client, self.obj, self.budget = client, obj, budget
        self.transferred, self.deferred = 0, False
        self.pages = {}

    def get(self, page):
        if page not in self.pages:
            first = page * self.PAGE
            last = min(first + self.PAGE, self.obj.size) - 1
            size = last - first + 1
            if not self.budget.reserve(size):
                self.deferred = True
                raise OSError("NBM COG byte budget reached")
            self.transferred += size
            self.pages[page] = self.client.range(self.obj, first, last)
        return self.pages[page]


class RangeFile(io.RawIOBase):
    def __init__(self, cache):
        self.cache = cache
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.cache.obj.size}[whence] + offset
        if self.position < 0:
            raise ValueError("Negative COG read offset")
        return self.position

    def read(self, amount=-1):
        available = max(self.cache.obj.size - self.position, 0)
        left = available if amount is None or amount < 0 else min(amount, available)
        blocks = []
        while left:
            page, offset = divmod(self.position, self.cache.PAGE)
            block = self.cache.get(page)[offset:offset + left]
            blocks.append(block)
            self.position += len(block)
            left -= len(block)
        return b"".join(blocks)


def extract(client, obj, points, scope, budget, *, neighbors=False, land_mask=None, elevation=None, geography=None):
    import rasterio
    from pyproj import Geod
    from rasterio.warp import transform
    from rasterio.windows import Window

    name = obj.url.split("/")[-2]
    field, hours = fields(name, obj.product, scope)
    valid = obj.init + pd.Timedelta(hours=obj.lead)
    start, end = forecast_window(name, valid, hours)
    availability = provenance(obj.init, obj.product, obj.url, obj.modified, obj.etag)
    availability["version_basis"] = "cog_archive_prefix"
    cache = RangeCache(client, obj, budget)
    filename = obj.url.rsplit("/", 1)[-1]

    def opener(path, mode="rb"):
        if str(path).replace("\\", "/").rsplit("/", 1)[-1] != filename:
            raise FileNotFoundError(path)
        return RangeFile(cache)

    rows = []
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(
                filename, opener=opener) as raster:
            grid = f"{raster.crs}:{raster.width}x{raster.height}:{tuple(raster.transform)[:6]}"
            resolution = abs(raster.transform.a) / 1000 if raster.crs.is_projected else np.nan
            x, y = transform("EPSG:4326", raster.crs, list(points.longitude), list(points.latitude))
            geod = Geod(ellps="WGS84")
            from contextlib import ExitStack

            with ExitStack() as stack:
                mask = stack.enter_context(rasterio.open(land_mask)) if land_mask else None
                topo = stack.enter_context(rasterio.open(elevation)) if elevation else None
                for static in (mask, topo):
                    if static is not None and (static.crs, static.shape, static.transform) != (
                            raster.crs, raster.shape, raster.transform):
                        raise ValueError("Static COG ancillary raster does not share the exact NOAA grid")
                for point, east, north in zip(points.itertuples(index=False), x, y):
                    col, row = (~raster.transform) * (east, north)
                    i, j = np.floor(row - .5).astype(int), np.floor(col - .5).astype(int)
                    window = Window(j, i, 2, 2)
                    values = raster.read(1, window=window, masked=True)
                    if values.shape != (2, 2):
                        continue
                    land = mask.read(1, window=window, masked=True) if mask else None
                    heights = topo.read(1, window=window, masked=True) if topo else None
                    candidates = []
                    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        yy, xx = i + dy, j + dx
                        px, py = raster.xy(yy, xx)
                        lon, lat = transform(raster.crs, "EPSG:4326", [px], [py])
                        _, _, distance = geod.inv(point.longitude, point.latitude, lon[0], lat[0])
                        is_land = None if land is None or np.ma.is_masked(land[dy, dx]) else bool(land[dy, dx] >= .5)
                        if land is None and geography is not None:
                            is_land = geography.land(round(lon[0], 7), round(lat[0], 7))
                        candidates.append((is_land is not True, distance, yy, xx, lon[0], lat[0], is_land, dy, dx))
                    candidates.sort()
                    for rank, (_, distance, yy, xx, lon, lat, is_land, dy, dx) in enumerate(
                            candidates if neighbors else candidates[:1]):
                        native = values[dy, dx]
                        if np.ma.is_masked(native):
                            continue
                        height = heights[dy, dx] if heights is not None else np.nan
                        method = ("nearest_land_of_four" if is_land else "nearest_mask_no_land_candidate") if (
                            is_land is not None) else "nearest_mask_unavailable"
                        rows.append(dict(availability, **station_metadata(point), **field, grid_id=grid,
                                         grid_rank=rank, grid_index=yy * raster.width + xx, grid_latitude=lat,
                                         grid_longitude=lon, grid_distance_km=distance / 1000,
                                         grid_resolution_km=resolution, grid_is_land=is_land,
                                         grid_land_basis=("matching_static_grid" if mask is not None else
                                                          "esa_worldcover_2021") if is_land is not None else None,
                                         grid_elevation_m=np.nan if np.ma.is_masked(height) else height,
                                         extraction="neighbor_of_station" if rank else method,
                                         lead_minutes=obj.lead * 60, window_start=start, window_end=end, valid_at=valid,
                                         native_field=name, native_value=native, native_unit=raster.units[0] or field["unit"],
                                         value=native * raster.scales[0] + raster.offsets[0]))
    except (OSError, RuntimeError):
        if cache.deferred:
            return None, cache.transferred
        raise
    return records(rows), cache.transferred
