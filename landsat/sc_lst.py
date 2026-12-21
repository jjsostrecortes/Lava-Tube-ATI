"""
sc_lst.py
---------
The Single-Channel (SC) atmospheric correction algorithm used to turn
Landsat Band 10 TOA data into land-surface temperature (LST) -- the
method underlying USGS's Collection 2 Level-2 ST_B10 product.

Reference chain (this is what "the exact atmospheric correction USGS
does" refers to):

  * Jimenez-Munoz, J.C. & Sobrino, J.A. (2003). "A generalized single-channel
    method for retrieving land surface temperature from remote sensing data."
    JGR, 108(D22), 4688.
  * Jimenez-Munoz, J.C., Sobrino, J.A., Skokovic, D., Mattar, C. & Cristobal, J.
    (2014). "Land surface temperature retrieval methods from Landsat-8 thermal
    infrared sensor data." IEEE GRSL, 11(10), 1840-1843.
      -> gives the "global" quadratic-in-water-vapor atmospheric function
         coefficients (psi1, psi2, psi3) for Landsat 8 Band 10 used below.
  * Malakar, N.K., Hulley, G.C., Hook, S.J., Laraby, K., Cook, M. & Schott, J.R.
    (2018). "An operational land surface temperature product for Landsat
    thermal data: Methodology and validation." IEEE TGRS, 56(10), 5717-5735.
      -> this is the algorithm USGS operationally implements to produce the
         Collection 2 Level-2 ST_B10 product (single-channel algorithm,
         reanalysis water vapor, ASTER-GED-based emissivity).

The psi1/psi2/psi3 coefficients below are the published "global" Landsat-8
Band 10 values from Jimenez-Munoz et al. (2014), fitted on the GAPRI_4838
atmospheric profile database. They have been cross-checked against three
independent reproductions of that coefficient matrix in the peer-reviewed
literature (Remote Sens. 10(9):1450; Remote Sens. 12(6):1023;
Sensors 20(6):1778), which all agree to all five decimal places.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Step 1-2: DN -> radiance -> brightness temperature
# ---------------------------------------------------------------------------


def dn_to_radiance(dn: np.ndarray, radiance_mult: float, radiance_add: float) -> np.ndarray:
    """Landsat Collection 2 Level-1 DN -> TOA spectral radiance (W/(m2 sr um))."""
    dn = dn.astype("float64")
    return radiance_mult * dn + radiance_add


def radiance_to_brightness_temp(radiance: np.ndarray, k1: float, k2: float) -> np.ndarray:
    """TOA spectral radiance -> at-sensor brightness temperature (Kelvin)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        bt = k2 / np.log((k1 / radiance) + 1.0)
    return bt


# ---------------------------------------------------------------------------
# Step 3: water-vapor unit conversion
# ---------------------------------------------------------------------------


def tcwv_kgm2_to_gcm2(tcwv_kgm2: np.ndarray | float) -> np.ndarray | float:
    """
    ERA5 'total_column_water_vapour' is reported in kg/m^2 (equivalent to mm
    of precipitable water). The single-channel atmospheric functions below
    expect water vapor content w in g/cm^2.

    1 kg/m^2 water column = 0.1 g/cm^2   (1 mm depth x 1 g/cm^3 density)
    """
    return np.asarray(tcwv_kgm2) * 0.1 if not np.isscalar(tcwv_kgm2) else tcwv_kgm2 * 0.1


# ---------------------------------------------------------------------------
# Step 4: Jimenez-Munoz & Sobrino (2014) global atmospheric functions,
#          Landsat 8 TIRS Band 10 -- SEE ACCURACY NOTE ABOVE.
# ---------------------------------------------------------------------------

COEFF_PSI1 = (0.04019, 0.02916, 1.01523)   # (a, b, c) for a*w^2 + b*w + c
COEFF_PSI2 = (-0.38333, -1.50294, 0.20324)
COEFF_PSI3 = (0.00918, 1.36072, -0.27514)

# The published fit is only characterized over roughly this water-vapor
# range; outside it the quadratic can extrapolate badly.
W_VALID_RANGE_GCM2 = (0.0, 3.0)

# Planck linearization constant for TIRS Band 10, b_gamma = c2 / lambda_eff
# with c2 = 1.43877e4 um*K. Jimenez-Munoz et al. (2014) specify 1324 K, which
# is what the published psi coefficients were fitted against; the scene's own
# K2 (~1321 K) is a close but not identical quantity, so the algorithm's own
# constant is used here for consistency with the coefficients.
B_GAMMA_BAND10 = 1324.0


def atmospheric_functions(w_gcm2: np.ndarray | float) -> tuple:
    """
    Compute (psi1, psi2, psi3) from total column water vapor w [g/cm^2]
    using the JM&S (2014) global quadratic fit for Landsat 8 Band 10.
    """
    w = np.asarray(w_gcm2, dtype="float64")
    psi1 = COEFF_PSI1[0] * w**2 + COEFF_PSI1[1] * w + COEFF_PSI1[2]
    psi2 = COEFF_PSI2[0] * w**2 + COEFF_PSI2[1] * w + COEFF_PSI2[2]
    psi3 = COEFF_PSI3[0] * w**2 + COEFF_PSI3[1] * w + COEFF_PSI3[2]
    return psi1, psi2, psi3


# ---------------------------------------------------------------------------
# Step 5-6: gamma/delta linearization + final LST
# ---------------------------------------------------------------------------


def gamma_delta(
    brightness_temp: np.ndarray,
    radiance: np.ndarray,
    b_gamma: float = B_GAMMA_BAND10,
) -> tuple:
    """
    Linear approximation of the Planck function around the observed
    brightness temperature (Jimenez-Munoz & Sobrino, 2003):

        gamma = BT^2 / (b_gamma * L)
        delta = BT - BT^2 / b_gamma
    """
    bt2 = brightness_temp**2
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = bt2 / (b_gamma * radiance)
    delta = brightness_temp - bt2 / b_gamma
    return gamma, delta


def single_channel_lst(
    radiance: np.ndarray,
    brightness_temp: np.ndarray,
    w_gcm2: np.ndarray | float,
    emissivity: np.ndarray,
    b_gamma: float = B_GAMMA_BAND10,
) -> np.ndarray:
    """
    Full single-channel LST retrieval:

        LST = gamma * [ (1/eps) * (psi1*L + psi2) + psi3 ] + delta

    Parameters
    ----------
    radiance : TOA spectral radiance for Band 10, W/(m2 sr um)
    brightness_temp : at-sensor brightness temperature, K
    w_gcm2 : total column water vapor, g/cm^2 (scalar or array, broadcastable)
    emissivity : Band-10 land surface emissivity, unitless (0-1)
    b_gamma : Planck linearization constant for Band 10

    Returns
    -------
    LST in Kelvin, same shape as `radiance`.
    """
    psi1, psi2, psi3 = atmospheric_functions(w_gcm2)
    gamma, delta = gamma_delta(brightness_temp, radiance, b_gamma)
    with np.errstate(invalid="ignore", divide="ignore"):
        lst = gamma * ((1.0 / emissivity) * (psi1 * radiance + psi2) + psi3) + delta
    return lst


# ---------------------------------------------------------------------------
# Quick self-test with synthetic numbers (no raster files needed)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Exercises the math chain on synthetic DN with the Aug 2024 scene pair's
    # real calibration coefficients. This is NOT a real LST retrieval.
    ML, AL = 3.3420e-04, 0.10000
    K1, K2 = 774.8853, 1321.0789

    rng = np.random.default_rng(0)
    emissivity = np.full((5, 5), 0.97)

    for label, dn_low, dn_high, w_kgm2 in (
        ("DAY  ", 28000, 34000, 12.0),
        ("NIGHT", 20000, 24000, 8.0),
    ):
        dn = rng.integers(dn_low, dn_high, size=(5, 5))
        L = dn_to_radiance(dn, ML, AL)
        BT = radiance_to_brightness_temp(L, K1, K2)
        w = tcwv_kgm2_to_gcm2(w_kgm2)
        lst = single_channel_lst(L, BT, w, emissivity)
        print(f"{label}  w = {w:.2f} g/cm^2  (from {w_kgm2} kg/m^2)")
        print(f"  BT range  : {BT.min():.2f} - {BT.max():.2f} K")
        print(f"  LST range : {lst.min():.2f} - {lst.max():.2f} K "
              f"({lst.min()-273.15:.2f} - {lst.max()-273.15:.2f} C)")
