"""Regression checks for the GeoTIFF and Landlab coordinate conventions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import rasterio
from rasterio.transform import from_origin

from turb2d import (
    create_init_flow_region,
    create_topography_from_geotiff,
    crop_raster_model_grid,
)


class GeoTiffTest(TestCase):
    def test_dem_and_flow_align_with_pixel_centres_after_crop(self):
        transform = from_origin(400000, 4100000, 10, 10)
        dem = np.arange(16, dtype="float32").reshape(4, 4)
        concentration = dem / 1000
        concentration[1, 1] = -9999
        depth = np.full_like(dem, 2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=4,
                height=4,
                count=3,
                dtype="float32",
                crs="EPSG:32654",
                transform=transform,
                nodata=-9999,
            ) as dataset:
                dataset.write(np.stack([dem, depth, concentration]))

            grid = create_topography_from_geotiff(path, xlim=(400010, 400040), bounds_in_pixels=False)
            pixel_crop = create_topography_from_geotiff(
                path, xlim=(1, 4)
            )
            np.testing.assert_array_equal(
                grid.at_node["topographic__elevation"],
                pixel_crop.at_node["topographic__elevation"],
            )
            grid = crop_raster_model_grid(grid, ymin=4099975)
            create_init_flow_region(
                grid, geotiff_init=path, band_map={"depth": 2, "concentration": [3]}
            )

        self.assertEqual(grid.shape, (3, 3))
        self.assertEqual(grid.xy_of_lower_left, (400015, 4099975))
        np.testing.assert_array_equal(
            grid.at_node["topographic__elevation"], dem[2::-1, 1:].ravel()
        )
        expected = np.maximum(concentration[2::-1, 1:].ravel(), 0)
        np.testing.assert_allclose(grid.at_node["flow__sediment_concentration_total"], expected)
        np.testing.assert_array_equal(grid.at_node["flow__depth"], np.where(expected > 0, 2, 0))
