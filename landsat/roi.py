"""
roi.py
------
Region-of-interest handling: turn a lat/lon bounding box into a concrete
raster grid, and read any Landsat band onto that grid.

The ROI grid is derived from the *day* scene's Band 10 raster and snapped
outward to its native 30 m pixel boundaries, so no resampling is applied to
the reference scene -- the day-scene bands are plain windowed reads. Rasters
that live on a different grid (the night scene, which is a separate WRS
path/row with a shifted extent) are reprojected onto the ROI grid instead.

Needs `rasterio`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject, transform, transform_bounds
from rasterio.windows import Window

# Number of intermediate points used when reprojecting a bounding box, so the
# curvature of the lat/lon box in UTM is captured rather than just its corners.
DENSIFY_PTS = 21

# Collection 2 QA_PIXEL bit 0 ("designated fill"), used to pad outside coverage.
QA_FILL = 1


@dataclass
class RoiGrid:
    """The target raster grid every ATI layer is computed on."""

    crs: rasterio.crs.CRS
    transform: Affine
    width: int
    height: int
    bbox_lonlat: tuple  # (min_lon, min_lat, max_lon, max_lat) as requested

    @property
    def shape(self) -> tuple:
        return (self.height, self.width)

    @property
    def bounds(self) -> tuple:
        """(left, bottom, right, top) in the grid's own CRS."""
        left = self.transform.c
        top = self.transform.f
        right = left + self.width * self.transform.a
        bottom = top + self.height * self.transform.e
        return (left, bottom, right, top)

    @property
    def pixel_size(self) -> tuple:
        return (abs(self.transform.a), abs(self.transform.e))

    def profile(self, dtype: str = "float32", nodata: float = np.nan) -> dict:
        """A rasterio creation profile for single-band output on this grid."""
        return {
            "driver": "GTiff",
            "height": self.height,
            "width": self.width,
            "count": 1,
            "dtype": dtype,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": nodata,
            "compress": "deflate",
            "predictor": 3 if dtype.startswith("float") else 2,
            "tiled": True,
        }

    def pixel_centers_lonlat(self) -> tuple:
        """Longitude and latitude arrays (degrees) for every pixel center."""
        rows, cols = np.mgrid[0 : self.height, 0 : self.width]
        xs, ys = rasterio.transform.xy(
            self.transform, rows.ravel(), cols.ravel(), offset="center"
        )
        lons, lats = transform(self.crs, "EPSG:4326", xs, ys)
        return (
            np.asarray(lons).reshape(self.shape),
            np.asarray(lats).reshape(self.shape),
        )


def roi_grid_from_bbox(reference_raster, bbox_lonlat: tuple) -> RoiGrid:
    """
    Build the ROI grid by projecting `bbox_lonlat` into the reference
    raster's CRS and snapping outward to its pixel boundaries.

    Raises ValueError if the ROI does not intersect the reference raster.
    """
    min_lon, min_lat, max_lon, max_lat = bbox_lonlat
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(
            f"bbox must be (min_lon, min_lat, max_lon, max_lat) with min < max, got {bbox_lonlat}"
        )

    with rasterio.open(reference_raster) as src:
        src_crs, src_transform = src.crs, src.transform
        src_width, src_height = src.width, src.height

    minx, miny, maxx, maxy = transform_bounds(
        "EPSG:4326", src_crs, min_lon, min_lat, max_lon, max_lat, densify_pts=DENSIFY_PTS
    )

    # Snap outward to whole reference pixels (transform.e is negative: north up).
    col_min = math.floor((minx - src_transform.c) / src_transform.a)
    col_max = math.ceil((maxx - src_transform.c) / src_transform.a)
    row_min = math.floor((maxy - src_transform.f) / src_transform.e)
    row_max = math.ceil((miny - src_transform.f) / src_transform.e)

    if col_max <= 0 or row_max <= 0 or col_min >= src_width or row_min >= src_height:
        raise ValueError(
            f"ROI {bbox_lonlat} does not overlap the reference raster {reference_raster}"
        )

    return RoiGrid(
        crs=src_crs,
        transform=src_transform * Affine.translation(col_min, row_min),
        width=int(col_max - col_min),
        height=int(row_max - row_min),
        bbox_lonlat=tuple(bbox_lonlat),
    )


def _aligned_window(src, grid: RoiGrid) -> Window | None:
    """
    If `src` sits on the same CRS and pixel grid as `grid`, return the window
    covering the ROI (so it can be read without resampling). Otherwise None.
    """
    if src.crs != grid.crs:
        return None
    st, gt = src.transform, grid.transform
    if not (math.isclose(st.a, gt.a) and math.isclose(st.e, gt.e)):
        return None
    if not (math.isclose(st.b, 0.0) and math.isclose(st.d, 0.0)):
        return None

    col_off = (gt.c - st.c) / st.a
    row_off = (gt.f - st.f) / st.e
    if abs(col_off - round(col_off)) > 1e-6 or abs(row_off - round(row_off)) > 1e-6:
        return None

    return Window(round(col_off), round(row_off), grid.width, grid.height)


def read_on_grid(path, grid: RoiGrid, resampling: str = "bilinear") -> np.ndarray:
    """
    Read band 1 of `path` onto the ROI grid as float64, with the source
    nodata value (and any area outside the source footprint) set to NaN.

    Rasters already on the ROI grid are read through a window; everything
    else is reprojected with `resampling`.
    """
    with rasterio.open(path) as src:
        nodata = src.nodata
        window = _aligned_window(src, grid)

        if window is not None:
            fill = nodata if nodata is not None else 0
            arr = src.read(
                1, window=window, boundless=True, fill_value=fill
            ).astype("float64")
        else:
            arr = np.full(grid.shape, np.nan, dtype="float64")
            reproject(
                source=rasterio.band(src, 1),
                destination=arr,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=nodata,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=np.nan,
                resampling=getattr(Resampling, resampling),
            )

    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def read_bitmask_on_grid(path, grid: RoiGrid) -> np.ndarray:
    """
    Read an integer bit-flag band (QA_PIXEL) onto the ROI grid with
    nearest-neighbour resampling, so flag bits are never blended.

    Returns uint16. Anything outside the source footprint is filled with
    QA_FILL (bit 0), which is how Collection 2 marks no-data pixels anyway.
    """
    with rasterio.open(path) as src:
        window = _aligned_window(src, grid)
        if window is not None:
            return src.read(
                1, window=window, boundless=True, fill_value=QA_FILL
            ).astype("uint16")

        arr = np.full(grid.shape, QA_FILL, dtype="uint16")
        reproject(
            source=rasterio.band(src, 1),
            destination=arr,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=grid.transform,
            dst_crs=grid.crs,
            dst_nodata=QA_FILL,
            resampling=Resampling.nearest,
        )
    return arr
