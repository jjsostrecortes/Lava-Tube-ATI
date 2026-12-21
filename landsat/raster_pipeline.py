"""
raster_pipeline.py
-------------------
Ties mtl_utils + roi + sc_lst + water_vapor together and operates on the
actual Landsat GeoTIFFs to produce day/night LST and Apparent Thermal
Inertia (ATI) over a region of interest.

Everything here works on an `roi.RoiGrid`: the day scene's Band 10 pixel
grid clipped to the requested lat/lon box. The night scene is a different
WRS path/row, so its rasters are reprojected onto that same grid before any
pixel-wise arithmetic.

Needs `rasterio`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio

import roi as roi_mod
import sc_lst
from mtl_utils import SceneInfo

# Landsat Collection 2 Level-2 Surface Temperature scale/offset (Kelvin):
#   ST = DN * ST_SCALE + ST_OFFSET
ST_B10_SCALE = 0.00341802
ST_B10_OFFSET = 149.0

# Collection 2 QA_PIXEL bit positions.
QA_BITS = {
    "fill": 0,
    "dilated_cloud": 1,
    "cirrus": 2,
    "cloud": 3,
    "cloud_shadow": 4,
    "snow": 5,
    "clear": 6,
    "water": 7,
}

# Conditions that make a thermal pixel unusable for LST/ATI.
QA_REJECT = ("fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow")


@dataclass
class LSTResult:
    scene: SceneInfo
    radiance: np.ndarray
    brightness_temp: np.ndarray
    lst_kelvin: np.ndarray
    water_vapor_gcm2: np.ndarray
    water_vapor_meta: dict = field(default_factory=dict)


def quality_mask(qa_pixel: np.ndarray, reject=QA_REJECT) -> np.ndarray:
    """
    Boolean mask of *usable* pixels from a Collection 2 QA_PIXEL band:
    True where none of the `reject` condition bits are set.
    """
    bad = np.zeros(qa_pixel.shape, dtype=bool)
    for name in reject:
        bad |= (qa_pixel >> QA_BITS[name]) & 1 == 1
    return ~bad


def compute_scene_lst(
    scene: SceneInfo,
    band10_path: str | Path,
    grid: roi_mod.RoiGrid,
    tcwv_kgm2: np.ndarray,
    emissivity: np.ndarray,
    water_vapor_meta: dict | None = None,
) -> LSTResult:
    """
    Per-scene thermal chain on the ROI grid:
    DN -> TOA radiance -> brightness temperature -> single-channel LST.

    `tcwv_kgm2` and `emissivity` must already be on the ROI grid.
    """
    dn = roi_mod.read_on_grid(band10_path, grid, resampling="bilinear")

    radiance = sc_lst.dn_to_radiance(dn, scene.band10.radiance_mult, scene.band10.radiance_add)
    brightness_temp = sc_lst.radiance_to_brightness_temp(
        radiance, scene.band10.k1, scene.band10.k2
    )
    w_gcm2 = np.asarray(sc_lst.tcwv_kgm2_to_gcm2(tcwv_kgm2), dtype="float64")
    lst = sc_lst.single_channel_lst(radiance, brightness_temp, w_gcm2, emissivity)

    return LSTResult(
        scene=scene,
        radiance=radiance,
        brightness_temp=brightness_temp,
        lst_kelvin=lst,
        water_vapor_gcm2=w_gcm2,
        water_vapor_meta=water_vapor_meta or {},
    )


def compute_ati(lst_day_k: np.ndarray, lst_night_k: np.ndarray, albedo: np.ndarray | None = None):
    """
    Apparent Thermal Inertia.

    With albedo (classic Price 1977 / Xue & Cracknell 1995 form):
        ATI = (1 - albedo) / (T_day - T_night)

    Without albedo, the simplified inverse-amplitude proxy:
        ATI_proxy = 1 / (T_day - T_night)

    A non-positive diurnal amplitude is unphysical for ATI (it means the
    night retrieval came out warmer than the day one, typically cloud or a
    co-registration artifact), so those pixels are returned as NaN.
    """
    delta_t = lst_day_k - lst_night_k
    with np.errstate(divide="ignore", invalid="ignore"):
        numerator = 1.0 if albedo is None else (1.0 - albedo)
        ati = numerator / delta_t
    return np.where(delta_t > 0, ati, np.nan)


def write_geotiff(path: str | Path, array: np.ndarray, grid: roi_mod.RoiGrid) -> Path:
    """Write a single-band float32 GeoTIFF on the ROI grid, NaN as nodata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **grid.profile(dtype="float32")) as dst:
        dst.write(array.astype("float32"), 1)
    return path


def validate_against_st_b10(
    lst_day_k: np.ndarray, st_b10_path: str | Path, grid: roi_mod.RoiGrid
) -> dict:
    """
    Compare the custom daytime LST against the official USGS Level-2 ST_B10
    product, if one has been downloaded for the day scene.

    Reports bias, RMSE, and Pearson correlation over valid pixels.
    """
    st_dn = roi_mod.read_on_grid(st_b10_path, grid, resampling="bilinear")
    st_official_k = st_dn * ST_B10_SCALE + ST_B10_OFFSET

    valid = np.isfinite(lst_day_k) & np.isfinite(st_official_k) & (st_official_k > 0)
    a, b = lst_day_k[valid], st_official_k[valid]
    if a.size == 0:
        return {"n_pixels": 0, "bias_K": float("nan"), "rmse_K": float("nan"),
                "correlation": float("nan")}

    return {
        "n_pixels": int(a.size),
        "bias_K": float(np.mean(a - b)),
        "rmse_K": float(np.sqrt(np.mean((a - b) ** 2))),
        "correlation": float(np.corrcoef(a, b)[0, 1]) if a.size > 1 else float("nan"),
    }
