"""
reflectance.py
--------------
Everything derived from the *reflective* (OLI) bands of the daytime scene:
TOA reflectance, NDVI, broadband albedo, and land-surface emissivity.

Two of these feed the ATI calculation:

  * **Albedo** is the numerator term of classic Apparent Thermal Inertia,
    ATI = (1 - albedo) / (T_day - T_night). It is converted from the narrow
    OLI bands to a shortwave broadband value with the Liang (2001)
    narrow-to-broadband coefficients.

  * **Emissivity** is required by the single-channel LST retrieval in
    `sc_lst`. USGS's operational Level-2 product takes it from ASTER GED;
    no Level-2 product (and therefore no ST_EMIS raster) exists for the
    night scenes in this project, so emissivity is instead derived from
    NDVI with the threshold method of Sobrino et al. (2008), using
    emissivity endmembers for TIRS Band 10. The day scene's emissivity map
    is reused for the night scene, since surface emissivity is effectively
    constant over a 11-hour interval.

References
----------
  * Liang, S. (2001). "Narrowband to broadband conversions of land surface
    albedo: I. Algorithms." Remote Sensing of Environment, 76(2), 213-238.
  * Sobrino, J.A., Jimenez-Munoz, J.C., Soria, G., et al. (2008). "Land
    surface emissivity retrieval from different VNIR and TIR sensors."
    IEEE TGRS, 46(2), 316-327.
"""

from __future__ import annotations

import numpy as np

# Collection 2 solar/view angle bands are stored as hundredths of a degree.
ANGLE_SCALE_DEG = 0.01

# Liang (2001) shortwave broadband albedo, OLI band equivalents of the
# ETM+ bands the coefficients were derived for:
#   B2 blue, B4 red, B5 NIR, B6 SWIR1, B7 SWIR2.
LIANG_WEIGHTS = {2: 0.356, 4: 0.130, 5: 0.373, 6: 0.085, 7: 0.072}
LIANG_OFFSET = -0.0018
LIANG_NORMALIZER = sum(LIANG_WEIGHTS.values())  # 1.016

# NDVI threshold method endmembers for TIRS Band 10.
NDVI_SOIL = 0.2
NDVI_VEG = 0.5
EMIS_VEGETATION = 0.9863
EMIS_SOIL = 0.9668
EMIS_WATER = 0.991
# Cavity term for the roughness of mixed soil/vegetation pixels.
EMIS_CAVITY = 0.005

# Water is near-black in SWIR2, so a dark, spectrally flat surface only counts
# as water if band 7 is this dark as well. Fresh basalt reaches slightly
# negative NDVI (NIR ~= red) while staying an order of magnitude brighter than
# water in SWIR2, and must not be given the water emissivity.
WATER_SWIR2_MAX = 0.03


def solar_zenith_degrees(sza_dn: np.ndarray) -> np.ndarray:
    """Collection 2 SZA band DN -> solar zenith angle in degrees."""
    return sza_dn * ANGLE_SCALE_DEG


def toa_reflectance(
    dn: np.ndarray, mult: float, add: float, solar_zenith_deg: np.ndarray
) -> np.ndarray:
    """
    Collection 2 Level-1 DN -> TOA reflectance, corrected for solar geometry:

        rho' = mult * DN + add
        rho  = rho' / cos(solar_zenith)

    Uses the per-pixel solar zenith raster rather than the single scene-center
    SUN_ELEVATION, which matters across a full Landsat swath.
    """
    raw = mult * dn.astype("float64") + add
    cos_sza = np.cos(np.deg2rad(solar_zenith_deg))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = raw / cos_sza
    rho[~np.isfinite(rho)] = np.nan
    # Physically bounded; TOA reflectance slightly outside [0, 1] is a
    # calibration/geometry artifact rather than signal.
    return np.clip(rho, 0.0, 1.0)


def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index from red (B4) and NIR (B5)."""
    denominator = nir + red
    with np.errstate(invalid="ignore", divide="ignore"):
        value = (nir - red) / denominator
    value[denominator == 0] = np.nan
    return value


def broadband_albedo(reflectances: dict) -> np.ndarray:
    """
    Liang (2001) narrow-to-broadband shortwave albedo from a dict mapping
    OLI band number -> TOA reflectance array (bands 2, 4, 5, 6, 7).
    """
    missing = set(LIANG_WEIGHTS) - set(reflectances)
    if missing:
        raise KeyError(f"Missing reflectance bands for albedo: {sorted(missing)}")

    total = sum(weight * reflectances[band] for band, weight in LIANG_WEIGHTS.items())
    albedo = (total + LIANG_OFFSET) / LIANG_NORMALIZER
    return np.clip(albedo, 0.0, 1.0)


def emissivity_from_ndvi(
    ndvi_values: np.ndarray,
    red_reflectance: np.ndarray,
    swir2_reflectance: np.ndarray,
) -> np.ndarray:
    """
    NDVI threshold method (Sobrino et al., 2008) for TIRS Band 10 emissivity.

        NDVI < 0, SWIR2 dark  water            eps = 0.991
        NDVI < 0.2            bare soil/rock   eps = 0.979 - 0.046 * rho_red
        0.2 <= NDVI <= 0.5    soil/veg mix     eps = eps_v*FVC + eps_s*(1-FVC) + C
        NDVI > 0.5            full vegetation  eps = eps_v + C

    where FVC = ((NDVI - 0.2) / (0.5 - 0.2))^2 is the fractional vegetation
    cover and C is the cavity term for surface roughness.

    Negative NDVI on its own does not make a pixel water: dark basalt is
    spectrally flat enough (NIR ~= red) to go slightly negative, so the water
    endmember also requires SWIR2 below `WATER_SWIR2_MAX`. Non-water negative
    NDVI falls through to the bare-soil formula, which is continuous across
    NDVI = 0, rather than jumping ~0.016 to the water value.
    """
    fvc = np.clip((ndvi_values - NDVI_SOIL) / (NDVI_VEG - NDVI_SOIL), 0.0, 1.0) ** 2
    mixed = EMIS_VEGETATION * fvc + EMIS_SOIL * (1.0 - fvc) + EMIS_CAVITY
    is_water = (ndvi_values < 0.0) & (swir2_reflectance < WATER_SWIR2_MAX)

    emissivity = np.where(
        is_water,
        EMIS_WATER,
        np.where(
            ndvi_values < NDVI_SOIL,
            0.979 - 0.046 * red_reflectance,
            np.where(ndvi_values <= NDVI_VEG, mixed, EMIS_VEGETATION + EMIS_CAVITY),
        ),
    )

    emissivity = np.asarray(emissivity, dtype="float64")
    emissivity[~np.isfinite(ndvi_values)] = np.nan
    return emissivity
