"""Read the lake's existing geography for a documented coastal grid fallback."""

from functools import lru_cache
from datetime import date


class WorldCover:
    def __init__(self, root):
        self.tiles = tuple(sorted((root / "raw/esa_worldcover").glob("*/*.tif")))

    def available(self, init):
        # ESA released the 2021 map on October 28, 2022. Use the first subsequent UTC day.
        return bool(self.tiles) and init.date() >= date(2022, 10, 29)

    @lru_cache(maxsize=4096)
    def land(self, longitude, latitude):
        if not self.tiles:
            return None
        import numpy as np
        import rasterio

        for tile in self.tiles:
            with rasterio.open(tile) as raster:
                if not (raster.bounds.left <= longitude < raster.bounds.right
                        and raster.bounds.bottom < latitude <= raster.bounds.top):
                    continue
                land_cover = next(raster.sample([(longitude, latitude)], masked=True))
                if not np.ma.is_masked(land_cover[0]) and land_cover[0] > 0:
                    return bool(land_cover[0] != 80)
        return None
