# Landsat 8/9 Apparent Thermal Inertia (ATI) Pipeline

Computes Apparent Thermal Inertia over a lat/lon region of interest from a
Landsat 8/9 day/night pair, applying the USGS Collection 2 Level-2 surface
temperature calibration chain to **Level-1** data.

```
ATI = (1 - albedo) / (LST_day - LST_night)
```

Level-1 is the starting point because USGS publishes no Level-2 Surface
Temperature product for the night-time (ascending-node, thermal-only)
scenes, so the day and night LSTs have to be retrieved the same way for
their difference to mean anything.

## Usage

```
python run_ati.py --bbox MIN_LON MIN_LAT MAX_LON MAX_LAT \
    --day-dir DAY_L1_FOLDER --night-dir NIGHT_L1_FOLDER --era5 ERA5_TCWV.nc
```

The exact commands for the paper's Pisgah Crater and Tabernacle Hill runs are
in the repository README.

| Option | Default |
|---|---|
| `--bbox` | required, WGS84 lon/lat |
| `--day-dir` | required; unpacked Level-1 folder of the day scene |
| `--night-dir` | required; unpacked Level-1 folder of the night scene (may be TIRS-only) |
| `--era5` | required; ERA5 `tcwv` NetCDF covering both acquisition dates |
| `--out` | `outputs/<day-date>_<night-date>` |
| `--force` | off; an output folder that already holds results is never overwritten without it |
| `--validate-st-b10` | none; give it a day-scene L2 `ST_B10.TIF` to get bias/RMSE/correlation |

## Scene pairs used in the paper

| Site | | Product ID | Acquired (UTC) |
|---|---|---|---|
| Pisgah Crater | Day   | `LC08_L1TP_040036_20240824_20240831_02_T1` | 2024-08-24 18:21:54 |
| Pisgah Crater | Night | `LT09_L1GT_137208_20240824_20240824_02_T2` | 2024-08-24 05:30:04 |
| Tabernacle Hill | Day   | `LC08_L1TP_038033_20240826_20240831_02_T1` | 2024-08-26 18:08:20 |
| Tabernacle Hill | Night | `LC08_L1GT_134211_20240827_20240831_02_T2` | 2024-08-27 05:12:40 |

The night scenes are ascending-node, thermal-only collects. Their WRS rows
(208, 211) are USGS's encoding for those collects, not a different place on
Earth, so each pair covers the same ground about 11-13 hours apart. The
Pisgah night scene is a Landsat 9 TIRS-2 product.

## Processing chain

| Step | Module / function |
|---|---|
| Parse MTL, Band 10 + reflectance calibration | `mtl_utils.load_scene_info` |
| Locate rasters in a scene folder | `mtl_utils.scene_files` |
| lat/lon bbox -> snapped 30 m ROI grid | `roi.roi_grid_from_bbox` |
| Read any band onto the ROI grid | `roi.read_on_grid` |
| DN -> TOA radiance -> brightness temp | `sc_lst.dn_to_radiance`, `sc_lst.radiance_to_brightness_temp` |
| ERA5 TCWV interpolated onto ROI pixels | `water_vapor.tcwv_on_grid` |
| kg/m^2 -> g/cm^2 | `sc_lst.tcwv_kgm2_to_gcm2` |
| Atmospheric functions psi1/psi2/psi3 | `sc_lst.atmospheric_functions` |
| TOA reflectance (per-pixel solar zenith) | `reflectance.toa_reflectance` |
| Emissivity from NDVI | `reflectance.emissivity_from_ndvi` |
| Broadband albedo | `reflectance.broadband_albedo` |
| Corrected LST (day and night) | `raster_pipeline.compute_scene_lst` |
| Cloud / shadow / fill masking | `raster_pipeline.quality_mask` |
| Apparent Thermal Inertia | `raster_pipeline.compute_ati` |
| Validate vs official `ST_B10` | `raster_pipeline.validate_against_st_b10` |

### Region of interest

The ROI grid is the **day scene's own Band 10 pixel grid**, clipped to the
requested bounding box and snapped outward to whole 30 m pixels. The day
scene therefore never gets resampled -- its bands are plain windowed reads.
The night scene sits on a shifted extent (different WRS footprint), so its
Band 10 and QA are reprojected onto the ROI grid, bilinear for the thermal
data and nearest-neighbour for the QA bit flags.

### Atmospheric correction

The single-channel algorithm (Jimenez-Munoz & Sobrino 2003, 2014),
operationalized for Landsat by Malakar et al. (2018), is what underlies the
USGS Level-2 `ST_B10` product. It replaces a per-pixel MODTRAN run with a
quadratic fit of three atmospheric functions against total column water
vapor `w`:

```
psi1(w) = 0.04019 w^2 + 0.02916 w + 1.01523
psi2(w) = -0.38333 w^2 - 1.50294 w + 0.20324
psi3(w) = 0.00918 w^2 + 1.36072 w - 0.27514      (w in g/cm^2)

gamma = BT^2 / (b_gamma * L)
delta = BT - BT^2 / b_gamma                      (b_gamma = 1324 K)

LST = gamma * [ (1/emissivity) * (psi1*L + psi2) + psi3 ] + delta
```

The nine psi coefficients are the published Landsat 8 Band 10 values fitted
on the GAPRI_4838 profile database, cross-checked against three independent
reproductions in the literature. `b_gamma = c2/lambda_eff = 1324 K` is the
constant those coefficients were fitted against; it is close to but not the
same as the scene's own `K2` (1321.08 K), and using the algorithm's own
constant keeps it consistent with the fit.

Over this ROI the correction adds about **+3.8 K by day and +1.8 K at
night** relative to raw brightness temperature -- day is larger because the
surface is hotter, so the atmosphere absorbs more of the upwelling signal.

### Water vapor

`w` comes from ERA5 `tcwv`, interpolated bilinearly onto every ROI pixel and
converted from kg/m^2 to g/cm^2. USGS's operational product uses NCEP/MERRA-2
reanalysis instead; that changes the water-vapor *source*, not the algorithm.

**Caveat:** the ERA5 files used in the paper hold *daily means*, not
instantaneous hourly fields, so each scene is matched to the daily field
whose UTC date equals its acquisition date. Both Pisgah scenes fall on
2024-08-24 and share one field (about 9.3 kg/m^2); the Tabernacle scenes use
the 2024-08-26 and 2024-08-27 fields (about 8.0 and 8.2 kg/m^2).
`water_vapor.fetch_era5_tcwv_day` downloads hourly ERA5 through the CDS API
if you want the value interpolated to the exact overpass minute.

### Emissivity

USGS takes Level-2 emissivity from ASTER GED. No Level-2 product exists for
these scenes, so emissivity is derived from NDVI with the threshold method
of Sobrino et al. (2008) using TIRS Band 10 endmembers:

```
NDVI < 0, SWIR2 < 0.03  water            eps = 0.991
NDVI < 0.2              bare soil/rock   eps = 0.979 - 0.046 * rho_red
0.2 <= NDVI <= 0.5      soil/veg mix     eps = 0.9863*FVC + 0.9668*(1-FVC) + 0.005
NDVI > 0.5              full vegetation  eps = 0.9913
```

Fresh basalt is spectrally flat enough to reach slightly negative NDVI, so
negative NDVI alone does not make a pixel water: the water endmember also
requires band 7 (SWIR2) reflectance below 0.03.

This is the one place the pipeline departs from the USGS Level-2 recipe. The
day scene's emissivity map is reused for the night scene, since surface
emissivity does not change over 11 hours.

### Albedo

The day scene's OLI bands are converted to TOA reflectance using the MTL
rescaling coefficients divided by the cosine of the **per-pixel** solar
zenith angle (from the scene's `SZA.TIF`, in hundredths of a degree), then
to shortwave broadband albedo with the Liang (2001) coefficients:

```
albedo = (0.356*B2 + 0.130*B4 + 0.373*B5 + 0.085*B6 + 0.072*B7 - 0.0018) / 1.016
```

This is TOA albedo, not a surface albedo -- there is no atmospheric
correction on the reflective bands.

### Masking

Pixels are dropped where the Collection 2 `QA_PIXEL` band of *either* scene
flags fill, cloud, dilated cloud, cirrus, or cloud shadow, and where the
diurnal amplitude comes out non-positive (a night retrieval warmer than the
day one is either cloud or a co-registration artifact, not thermal inertia).

## Outputs

Written to `outputs/<day-date>_<night-date>/`:

- `ati.tif`, `delta_t_K.tif`
- `lst_day_K.tif`, `lst_night_K.tif`, `bt_day_K.tif`, `bt_night_K.tif`
- `albedo.tif`, `emissivity.tif`, `ndvi.tif`
- `tcwv_day_gcm2.tif`, `tcwv_night_gcm2.tif`
- `summary.json` -- provenance, calibration constants, masking stats, and
  per-layer statistics
- `quicklook.png` -- six-panel overview

All GeoTIFFs are float32, deflate-compressed, NaN nodata, on the ROI grid.

## Dependencies

```
pip install numpy rasterio xarray netCDF4 scipy matplotlib
```

`cdsapi` is only needed if you call `water_vapor.fetch_era5_tcwv_day` to
download fresh ERA5 data.

## References

- Jimenez-Munoz, J.C. & Sobrino, J.A. (2003). JGR, 108(D22), 4688.
- Jimenez-Munoz, J.C., Sobrino, J.A., Skokovic, D., Mattar, C. & Cristobal, J.
  (2014). IEEE GRSL, 11(10), 1840-1843.
- Malakar, N.K., Hulley, G.C., Hook, S.J., et al. (2018). IEEE TGRS, 56(10),
  5717-5735.
- Sobrino, J.A., Jimenez-Munoz, J.C., Soria, G., et al. (2008). IEEE TGRS,
  46(2), 316-327.
- Liang, S. (2001). Remote Sensing of Environment, 76(2), 213-238.
- Price, J.C. (1977). JGR, 82(18), 2582-2588.
- Xue, Y. & Cracknell, A.P. (1995). Int. J. Remote Sensing, 16(3), 431-446.
