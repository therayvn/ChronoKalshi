"""Station inventory and directed geodesic edges."""

import itertools

import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
from shapely import LineString, Point, box
from shapely.ops import transform, unary_union

from .observations import IEM, NCEI
from .store import read_json

GEOD = Geod(ellps="WGS84")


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
