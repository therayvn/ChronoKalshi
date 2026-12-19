"""Station inventory and directed geodesic edges."""

import itertools

import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
from shapely import LineString, Point, box
from shapely.ops import transform, unary_union

from .observations import IEM, NCEI, run_jobs
from .store import read_json

GEOD = Geod(ellps="WGS84")
IMPERVIOUS_LAYER = "Fractional-Impervious-Surface-Native_conus_year_data"
IMPERVIOUS_WMS = f"https://www.mrlc.gov/geoserver/mrlc_{IMPERVIOUS_LAYER}/wms"


def build_geography(lake, config, *, refresh=False, environmental=False):
    stations = config["stations"]
    inventory = {}
    for network in sorted({item["network"] for item in stations.values()}):
        raw, _ = lake.fetch("iem_metadata", f"{IEM}/geojson/network/{network}.geojson",
                            ext="geojson", refresh=refresh, validate=read_json)
        inventory.update({entry["id"]: entry for entry in read_json(raw)["features"]})
    records = []
    for station, settings in stations.items():
        entry = inventory[station[1:]]
        p = entry["properties"]
        lon, lat = entry["geometry"]["coordinates"]
        attributes = p["attributes"]
        if p["network"] != settings["network"] or p["sid"] != station[1:]:
            raise ValueError(f"Station identifier verification failed for {station}")
        if attributes.get("HAS1MIN") != "1":
            raise ValueError(f"IEM does not list minute observations for {station}")
        records.append(dict(
            station=station, iem_id=p["sid"], name=p["sname"], network=p["network"],
            latitude=lat, longitude=lon, elevation_m=p["elevation"],
            archive_begin=p["archive_begin"], archive_end=p["archive_end"],
            station_type="AWOS" if attributes.get("IS_AWOS") == "1" else "ASOS",
            has_one_minute=True, has_hourly_precip=attributes.get("HAS_PHOUR") == "1",
            metar_reset_minute=attributes.get("METAR_RESET_MINUTE"), ghcn_id=attributes.get("GHCNH_ID"),
            is_target=station == "KNYC", setting=settings["setting"], urbanization_group=settings["group"],
            exposure_group=settings["exposure"], source="iem_network_inventory",
            site_note=("Belvedere Castle enclosure for temperature; wind equipment sits separately"
                       if station == "KNYC" else None),
        ))
    station_frame = pd.DataFrame.from_records(records)
    if environmental:
        station_frame = compare_noaa_metadata(lake, station_frame, refresh)
        station_frame = annotate_coast(lake, station_frame, refresh)
        station_frame = annotate_landcover(lake, station_frame, refresh)
        station_frame = annotate_terrain(lake, station_frame, refresh)
        previous = lake.root / "metadata/stations.parquet"
        if previous.exists():
            saved = pd.read_parquet(previous)
            samples = [column for column in saved if column.startswith("impervious_")]
            station_frame = station_frame.merge(saved[["station", "latitude", "longitude", *samples]],
                                                on=["station", "latitude", "longitude"], how="left")
    else:
        previous = lake.root / "metadata/stations.parquet"
        if previous.exists():
            saved = pd.read_parquet(previous)
            extra = [c for c in saved if c not in station_frame]
            station_frame = station_frame.merge(saved[["station", *extra]], on="station", how="left")
    lake.write("metadata/stations.parquet", station_frame, ["station"], replace=True)

    edges = []
    for origin, destination in itertools.permutations(station_frame.itertuples(index=False), 2):
        bearing, _, meters = GEOD.inv(origin.longitude, origin.latitude, destination.longitude, destination.latitude)
        angle = np.deg2rad(bearing)
        edges.append(dict(
            origin=origin.station, destination=destination.station, distance_km=meters / 1000,
            bearing_deg=bearing % 360, east_km=meters * np.sin(angle) / 1000,
            north_km=meters * np.cos(angle) / 1000,
            elevation_delta_m=destination.elevation_m - origin.elevation_m,
        ))
    lake.write("metadata/edges.parquet", pd.DataFrame(edges), ["origin", "destination"], replace=True)
    return station_frame


def ingest_impervious(lake, *, year=2021, refresh=False):
    """Sample native NLCD percent imperviousness within 2 km of each station."""
    location = "metadata/stations.parquet"
    sites = pd.read_parquet(lake.root / location)
    project = Transformer.from_crs(4326, 5070, always_xy=True)
    samples = {}
    size = 12

    def collect(station, point, bounds, row_index, col_index):
        params = dict(service="WMS", version="1.1.1", request="GetFeatureInfo", layers=IMPERVIOUS_LAYER,
            query_layers=IMPERVIOUS_LAYER, styles="", srs="EPSG:5070", bbox=bounds, width=137, height=137,
            x=col_index, y=row_index, format="image/png", info_format="application/json", time=f"{year}-01-01")
        path, _ = lake.fetch("usgs_nlcd_impervious", IMPERVIOUS_WMS, params, ext="json", refresh=refresh, validate=read_json)
        row = read_json(path).get("features", [])
        value = row[0]["properties"].get("PALETTE_INDEX") if row else None
        samples[station, point] = value / 100 if value is not None and 0 <= value <= 100 else np.nan

    jobs = []
    for station in sites.itertuples(index=False):
        x, y = project.transform(station.longitude, station.latitude)
        bounds = ",".join(f"{v:.3f}" for v in (x - 2055, y - 2055, x + 2055, y + 2055))
        jobs.append((station.station, -1, bounds, 68, 68))
        for point in range(size):
            radius = 2000 * np.sqrt((point + .5) / size)
            angle = point * np.pi * (3 - np.sqrt(5))
            row = 68 - round(radius * np.sin(angle) / 30)
            column = 68 + round(radius * np.cos(angle) / 30)
            jobs.append((station.station, point, bounds, row, column))
    failures = run_jobs(lake, "usgs_nlcd_impervious", jobs, collect, 4)
    for index, station in sites.station.items():
        values = np.array([samples.get((station, point), np.nan) for point in range(size)])
        valid = values[np.isfinite(values)]
        if len(valid) >= 9:
            sites.loc[index, "impervious_fraction"] = valid.mean()
            sites.loc[index, "impervious_fraction_center"] = samples.get((station, -1), np.nan)
            sites.loc[index, "impervious_fraction_valid_points"] = len(valid)
            sites.loc[index, "impervious_year"] = year
            sites.loc[index, "impervious_source"] = "USGS Annual NLCD WMS, 12 candidate equal-area sample points within a 2 km radius"
    lake.write(location, sites, ["station"], replace=True)
    return failures


def compare_noaa_metadata(lake, stations, refresh):
    url = f"{NCEI}/pub/data/ghcn/daily/ghcnd-stations.txt"
    path, _ = lake.fetch("noaa_ghcn_metadata", url, ext="txt", refresh=refresh)
    ids = set(stations["ghcn_id"])
    records = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            sid = line[:11]
            if sid not in ids:
                continue
            records.append({
                "ghcn_id": sid, "ghcn_latitude": float(line[12:20]), "ghcn_longitude": float(line[21:30]),
                "ghcn_elevation_m": float(line[31:37]), "ghcn_station_name": line[41:71].strip(),
            })
    if not records:
        raise ValueError("NOAA station inventory contains none of the verified GHCN identifiers")
    result = stations.merge(pd.DataFrame(records), on="ghcn_id", how="left", validate="one_to_one")
    _, _, meters = GEOD.inv(
        result["longitude"].to_numpy(), result["latitude"].to_numpy(),
        result["ghcn_longitude"].to_numpy(), result["ghcn_latitude"].to_numpy(),
    )
    result["iem_ghcn_location_delta_m"] = meters
    return result


def annotate_coast(lake, stations, refresh):
    url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_coastline.geojson"
    path, _ = lake.fetch("natural_earth", url, refresh=refresh, ext="geojson", validate=read_json)
    region = box(-76, 38, -71, 43)
    pieces = []
    for item in read_json(path)["features"]:
        geometry = item["geometry"]
        if not geometry:
            continue
        lines = [geometry["coordinates"]] if geometry["type"] == "LineString" else geometry["coordinates"]
        for coordinates in lines:
            line = LineString(coordinates)
            if line.intersects(region):
                pieces.append(line.intersection(region))
    proj = Transformer.from_crs(4326, 32618, always_xy=True).transform
    coast = transform(proj, unary_union(pieces))
    values = []
    for row in stations.itertuples(index=False):
        location = transform(proj, Point(row.longitude, row.latitude))
        nearest = coast.interpolate(coast.project(location))
        bearing = np.degrees(np.arctan2(nearest.x - location.x, nearest.y - location.y)) % 360
        values.append((location.distance(nearest) / 1000, bearing))
    stations[["coastline_km", "coast_bearing_deg"]] = values
    stations["coast_source"] = "Natural Earth 1:10m coastline"
    return stations


def annotate_landcover(lake, stations, refresh):
    import rasterio

    area_km = 2.0
    records = []
    for row in stations.itertuples(index=False):
        tile_lat = 3 * int(np.floor(row.latitude / 3))
        tile_lon = 3 * int(np.floor(row.longitude / 3))
        lat_tag = f"{'N' if tile_lat >= 0 else 'S'}{abs(tile_lat):02}"
        lon_tag = f"{'E' if tile_lon >= 0 else 'W'}{abs(tile_lon):03}"
        url = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
               f"ESA_WorldCover_10m_2021_v200_{lat_tag}{lon_tag}_Map.tif")
        path, _ = lake.fetch("esa_worldcover", url, ext="tif", refresh=refresh and not records)
        lat_scale = 111.2
        lon_scale = lat_scale * np.cos(np.deg2rad(row.latitude))
        bounds = (row.longitude - area_km / lon_scale, row.latitude - area_km / lat_scale,
                  row.longitude + area_km / lon_scale, row.latitude + area_km / lat_scale)
        with rasterio.open(path) as raster:
            window = rasterio.windows.from_bounds(*bounds, transform=raster.transform).round_offsets().round_lengths()
            landcover = raster.read(1, window=window, boundless=True, fill_value=0)
            affine = raster.window_transform(window)
        y, x = np.indices(landcover.shape)
        lon, lat = affine * (x + 0.5, y + 0.5)
        east = (lon - row.longitude) * lon_scale
        north = (lat - row.latitude) * lat_scale
        valid = (east**2 + north**2 <= area_km**2) & (landcover != 0)
        if not valid.any():
            raise ValueError(f"WorldCover window is empty for {row.station}")
        is_water = landcover == 80
        directions = ((np.rad2deg(np.arctan2(east, north)) + 45) % 360 // 90).astype(int)
        values = {
            "station": row.station, "landcover_radius_km": area_km, "landcover_year": 2021,
            "built_up_fraction": float((landcover[valid] == 50).mean()),
            "vegetation_fraction": float(np.isin(landcover[valid], [10, 20, 30, 40, 90, 95, 100]).mean()),
            "water_fraction": float(is_water[valid].mean()),
            "landcover_source": "ESA WorldCover 2021 v200",
        }
        for direction, label in enumerate(("north", "east", "south", "west")):
            use = valid & (directions == direction)
            values[f"water_fraction_{label}"] = float(is_water[use].mean()) if use.any() else None
        records.append(values)
    return stations.merge(pd.DataFrame(records), on="station")


def annotate_terrain(lake, stations, refresh):
    deltas = np.array([-1000, 0, 1000])
    records = []
    for row in stations.itertuples(index=False):
        lat_offsets = deltas / 111200
        lon_offsets = deltas / (111200 * np.cos(np.deg2rad(row.latitude)))
        latitude, longitude = np.meshgrid(row.latitude + lat_offsets, row.longitude + lon_offsets)
        params = {
            "latitude": ",".join(f"{value:.5f}" for value in latitude.ravel()),
            "longitude": ",".join(f"{value:.5f}" for value in longitude.ravel()),
        }
        path, _ = lake.fetch("open_meteo_dem", "https://api.open-meteo.com/v1/elevation", params,
                             ext="json", refresh=refresh, validate=read_json)
        elevation = np.array(read_json(path)["elevation"], dtype=float)
        records.append({
            "station": row.station, "terrain_mean_m": np.nanmean(elevation),
            "terrain_relief_m": np.nanmax(elevation) - np.nanmin(elevation),
            "terrain_center_m": elevation[4], "terrain_source": "Copernicus DEM GLO-90 via Open-Meteo",
        })
    return stations.merge(pd.DataFrame(records), on="station")
