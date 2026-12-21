# Lava Tube Apparent Thermal Inertia (ATI)

Code used to make the Landsat and UAV apparent thermal inertia (ATI) maps of lava tubes at Pisgah Crater, California, and Tabernacle Hill, Utah, in Sostre-Cortés et al. (in review, *Earth and Space Science*).

```
ATI = (1 - albedo) / (T_day - T_night)
```

| Folder | What it does |
|---|---|
| `landsat/` | Landsat 8/9 Level-1 day/night pair to land surface temperature, ΔT, albedo and ATI. See [`landsat/README.md`](landsat/README.md) for the algorithm. |
| `uav/` | UAV thermal (DJI Mavic 3T) and multispectral (DJI Mavic 3M) mosaics to co-registered ΔT, albedo and ATI. |
| `normalize/` | Expresses an ATI raster relative to a background median: (ATI − median) / median. |

## Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Data

| Input | Source |
|---|---|
| Landsat Level-1 scenes | [USGS EarthExplorer](https://earthexplorer.usgs.gov/). Scene IDs are listed below. |
| ERA5 total column water vapour (`tcwv`), daily mean | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) |
| UAV ATI maps (GeoTIFF) and the background normalization polygons | Zenodo data record (https://doi.org/10.5281/zenodo.25504070) |
| UAV thermal, multispectral and visible orthomosaics; GCP surveys | Not public. The UAV commands below need them. |

UAV flights: Pisgah Crater on 29 October 2024 (Glove Cave and SB Cave); Tabernacle Hill on 9 May 2025 (Loc 1 and Loc 2). The code site names for those flights are Loc1A and Loc1B. Flight times are listed in Table S1 of the paper.

## Reproducing the paper

### Landsat ATI (Figure 4)

Run from `landsat/`. Each command writes `outputs/<name>/` with `ati.tif`, `delta_t_K.tif`, `albedo.tif`, the LST layers, `summary.json` and `quicklook.png`.

```bash
# Pisgah Crater: day LC08_L1TP_040036_20240824_20240831_02_T1, night LT09_L1GT_137208_20240824_20240824_02_T2
python run_ati.py --bbox -116.378246 34.744131 -116.36458 34.752722 \
    --day-dir DATA/LC08_L1TP_040036_20240824_20240831_02_T1 \
    --night-dir DATA/LT09_L1GT_137208_20240824_20240824_02_T2 \
    --era5 DATA/era5_tcwv_2024-08-24.nc --out outputs/pisgah

# Tabernacle Hill: day LC08_L1TP_038033_20240826_20240831_02_T1, night LC08_L1GT_134211_20240827_20240831_02_T2
python run_ati.py --bbox -112.560137 38.898151 -112.513262 38.919701 \
    --day-dir DATA/LC08_L1TP_038033_20240826_20240831_02_T1 \
    --night-dir DATA/LC08_L1GT_134211_20240827_20240831_02_T2 \
    --era5 DATA/era5_tcwv_2024-08-26_27.nc --out outputs/tabernacle
```

The Landsat background medians used for normalized ATI were 0.03803 K⁻¹ (Pisgah, over `--bbox -116.373663 34.746026 -116.368457 34.752389`) and 0.02792 K⁻¹ (Tabernacle, over `--bbox -112.544774 38.910002 -112.527874 38.91411`).

### UAV ATI (Figures 5 and 6)

Copy `config.example.yaml` to `config.yaml` and point it at the UAV mosaics. Run from `uav/`.

**Pisgah Crater.** The visible mosaic is tied to the surveyed GCP targets, then the multispectral, day and night thermal mosaics are registered to it.

```bash
python registration.py --preset SB
python run_drone_ati.py --preset SB
python registration.py --preset GC
python run_drone_ati.py --preset GC
```

**Tabernacle Hill.** No GCPs were surveyed, so the day thermal mosaic is the reference. `prepare_inputs.py` masks the 1.0 °C fill around the thermal mosaics.

```bash
python prepare_inputs.py
python run_tabernacle_ati.py
```

Each site writes `outputs/<site>/` with `delta_t_K.tif`, `albedo.tif`, `ati.tif`, `day_C.tif`, `night_C.tif`, `registration.json`, `summary.json` and quicklook images.

### Normalized ATI maps

Run from `normalize/`, with the background median of each Landsat scene or UAV flight:

```bash
python normalize_drone_ati.py --ati-tif ../landsat/outputs/pisgah/ati.tif     --background-median 0.0380320493131876
python normalize_drone_ati.py --ati-tif ../landsat/outputs/tabernacle/ati.tif --background-median 0.027923328801989555
python normalize_drone_ati.py --ati-tif ../uav/outputs/SB/ati.tif    --nodata -9999 --background-median 0.02835765667259693
python normalize_drone_ati.py --ati-tif ../uav/outputs/GC/ati.tif    --nodata -9999 --background-median 0.026512430049479008
python normalize_drone_ati.py --ati-tif ../uav/outputs/Loc1A/ati.tif --nodata -9999 --background-median 0.0245527103543282
python normalize_drone_ati.py --ati-tif ../uav/outputs/Loc1B/ati.tif --nodata -9999 --background-median 0.0249553900212049
```

In the paper, `Loc1A` is Loc 1 and `Loc1B` is Loc 2.

### Roof and background medians (Table 1)

This step was done in ArcGIS Pro, not in Python. On each UAV `ati.tif`:

1. Draw the background polygons over terrain without mapped lava tubes or collapse features in the same flight.
2. Draw one polygon per roof over the intact tube section next to the skylight, leaving out the skylight opening and collapse rubble.
3. Run **Zonal Statistics as Table** with the **MEDIAN** statistic over the roof polygons and over the background polygons.
4. Compute normalized ATI for each roof: N = (roof median − background median) / background median (Equation 4).

In QGIS, the **Zonal statistics** tool (Processing Toolbox, Raster analysis) does the same with **Median** selected. The UAV ATI maps and background polygons are in the Zenodo data record; the roof polygons are not.

## Citation

See [`CITATION.cff`](CITATION.cff), or use **Cite this repository** on GitHub.

## References

- Jiménez-Muñoz, J. C., & Sobrino, J. A. (2003). *JGR: Atmospheres*, 108(D22), 4688.
- Jiménez-Muñoz, J. C., Sobrino, J. A., Skoković, D., Mattar, C., & Cristóbal, J. (2014). *IEEE GRSL*, 11(10), 1840–1843.
- Liang, S. (2001). *Remote Sensing of Environment*, 76(2), 213–238.
- Malakar, N. K., Hulley, G. C., Hook, S. J., et al. (2018). *IEEE TGRS*, 56(10), 5717–5735.
- Sobrino, J. A., Jiménez-Muñoz, J. C., Sòria, G., et al. (2008). *IEEE TGRS*, 46(2), 316–327.
